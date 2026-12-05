# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The final recipe's paths against the float64 reference (``reference.py``), on the Triton and the CuTe kernels:
the key mean (the store packs ``k - mu``), block 0 and the current block from the bf16 side buffer (dense and sparse
decode), and the FP8 dual prefill (chunked, with a cached prefix)."""
import types

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs a Blackwell GPU (cvt.rn.f16x2.e2m1x2)")

from jet_qsparse import quant as Q  # noqa: E402
from jet_qsparse import reference as R  # noqa: E402
from jet_qsparse.bf16_blocks import kept_blocks, reference_overlay, side_buffer_shape  # noqa: E402
from jet_qsparse.cute_decode import cute_decode_available  # noqa: E402
from jet_qsparse.kernels import jqs_decode_attention, jqs_store_kv  # noqa: E402
from jet_qsparse.transform import JQSLayerTransform  # noqa: E402

DEV = "cuda"
GEOMS = [(24, 4, 256), (16, 2, 256), (32, 2, 128)]  # Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3
FAMILIES = ["triton"] + (["cute"] if cute_decode_available() else [])
LENS = [1, 127, 128, 129, 1000, 4097, 20000]


def _rel(a, b):
    return ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30)).item()


def _setup(h, kv, d, family, lens=LENS, mean=False, seed=11):
    """Sequences stored as a prompt of length n - 1 plus one decode-step store (positions n - 1), with the bf16 side
    store, optionally the key mean: what the engine writes for a request of length n."""
    torch.manual_seed(seed)
    maxb = max((n + 127) // 128 for n in lens) + 1
    slots = len(lens) * maxb + 8
    pool = R.build_paged_pool(slots, kv, d, DEV, kernels=family)
    pool.bf16 = torch.zeros(side_buffer_shape(len(lens) + 1, kv, d), dtype=torch.bfloat16, device=DEV)
    bt = torch.randperm(slots, device=DEV)[:len(lens) * maxb].view(len(lens), maxb).to(torch.int32)
    side = torch.arange(1, len(lens) + 1, dtype=torch.int32, device=DEV)
    mu = (torch.randn(kv, d, device=DEV) * 1.5).float()
    mu[0] = 0
    xf = JQSLayerTransform(head_dim=d, num_kv_heads=kv, device=DEV, mu=mu) if mean else None
    ks, vs = [], []
    for b, n in enumerate(lens):
        k = (torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16)
        k[:, :, :8] += (4.0 * torch.randn(1, kv, 8, device=DEV)).to(torch.bfloat16)
        v = torch.randn(n, kv, d, device=DEV).to(torch.bfloat16)
        ks.append(k)
        vs.append(v)
        for a, z, ln in ((0, n - 1, n - 1), (n - 1, n, n)):  # the prompt, then the decode step's row
            if z <= a:
                continue
            kw = {"xform": xf} if xf is not None else {}
            jqs_store_kv(k[a:z], v[a:z], pool, bt, torch.full((z - a,), b, dtype=torch.int32, device=DEV),
                         torch.arange(a, z, device=DEV), side=(side, torch.full((z - a,), ln, dtype=torch.int32,
                                                                                device=DEV)), **kw)
    return pool, bt, side, ks, vs, mu


def _hat(pool, bt_row, n):
    kc, ksc, kgs = R.read_sequence(pool, bt_row, n, 0)
    vc, vsc, vgs = R.read_sequence(pool, bt_row, n, 1)
    return R.dequant(kc, ksc, kgs), R.dequant(vc, vsc, vgs)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_key_mean_store_packs_k_minus_mu(h, kv, d, family):
    pool, bt, side, ks, vs, mu = _setup(h, kv, d, family, lens=[300, 129, 1], mean=True)
    for b, (k, v) in enumerate(zip(ks, vs)):
        n = k.shape[0]
        kc, ksc, kgs = R.read_sequence(pool, bt[b], n, 0)
        rc, rs, rg = Q.nvfp4_pack_reference((k.float() - mu).transpose(0, 1))
        assert torch.equal(kc, rc) and torch.equal(ksc.view(torch.uint8), rs.view(torch.uint8))
        assert torch.equal(kgs, rg.squeeze(-1))
        assert torch.equal(R.read_sequence(pool, bt[b], n, 1)[0], Q.nvfp4_pack_reference(v.transpose(0, 1))[0])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_side_buffer_holds_block0_and_current_block(h, kv, d, family):
    pool, bt, side, ks, vs, mu = _setup(h, kv, d, family, mean=True)
    for b, (k, v) in enumerate(zip(ks, vs)):
        n = k.shape[0]
        for blk, e in kept_blocks(n):
            a, z = blk * 128, min(n, blk * 128 + 128)
            want_k = (k[a:z].float() - mu).to(torch.bfloat16)  # the same centred key the pool packs
            assert torch.equal(pool.bf16[b + 1, e, 0, :, :z - a], want_k.transpose(0, 1)), (n, blk)
            assert torch.equal(pool.bf16[b + 1, e, 1, :, :z - a], v[a:z].transpose(0, 1)), (n, blk)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("budget", ["dense", "n64"])
@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_decode_with_bf16_blocks_vs_reference(h, kv, d, family, budget):
    pool, bt, side, ks, vs, _ = _setup(h, kv, d, family, mean=True)
    t = len(LENS)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    out = torch.empty_like(q)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(LENS, device=DEV, dtype=torch.int32)
    kw = dict(sparse=False) if budget == "dense" else dict(sparse=True, union_blocks=64)
    _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d ** -0.5, output=out, bf16_slot=side,
                                  return_selection=True, **kw)
    qh = R.pack_dequant(q)
    for b, n in enumerate(LENS):
        kh, vh = reference_overlay(pool.bf16, b + 1, *_hat(pool, bt[b], n), n)
        if budget == "dense":
            ref = R.decode_dense(qh[b], kh, vh, d ** -0.5)
        else:
            nb = (n + 127) // 128
            own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
            for c in range(kv):
                own[c, sel["idx"][b, c, :int(sel["cnt"][b, c])].long()] = True
            assert own[:, nb - 1].all(), "the current block is always kept"
            assert (sel["cnt"][b] == min(64, nb)).all(), ("every KV head keeps min(N, blocks)", sel["cnt"][b])
            ref = R.decode_blocks(qh[b], kh, vh, d ** -0.5, own)
        assert _rel(out[b], ref) < 1.5e-2, (family, budget, n, _rel(out[b], ref))


def _fp8_round(x, s):
    return (x.float() / s).clamp(-448, 448).to(torch.float8_e4m3fn).double() * s


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_fp8_dual_prefill_vs_reference(h, kv, d, family):
    P = pytest.importorskip("jet_qsparse.prefill_fp8")
    pytest.importorskip("flashinfer")
    lens = [6000, 1500]
    steps = [[(0, 0, 4096), (1, 0, 1500)], [(0, 4096, 1904)]]
    scales = (2.0, 1.0, 2.0)
    torch.manual_seed(5)
    maxb = max((n + 127) // 128 for n in lens) + 1
    slots = len(lens) * maxb + 8
    pool = R.build_paged_pool(slots, kv, d, DEV, kernels=family)
    pool.bf16 = torch.zeros(side_buffer_shape(len(lens) + 1, kv, d), dtype=torch.bfloat16, device=DEV)
    bt = torch.randperm(slots, device=DEV)[:len(lens) * maxb].view(len(lens), maxb).to(torch.int32)
    side = torch.arange(1, len(lens) + 1, dtype=torch.int32, device=DEV)
    # unit-variance q and k: logits of std ~1, a realistic softmax temperature (with larger magnitudes the softmax
    # turns one-hot and the FP8 rounding of q / k alone moves the output by tens of percent)
    K = [torch.randn(n, kv, d, device=DEV).to(torch.bfloat16) for n in lens]
    V = [torch.randn(n, kv, d, device=DEV).to(torch.bfloat16) for n in lens]
    Qr = [torch.randn(n, h, d, device=DEV).to(torch.bfloat16) for n in lens]
    arena = P.JQSPrefillArena({0: (kv, d)}, 2 * sum((n + 127) // 128 for n in lens), DEV, {0: scales}, mode="dual",
                              report_every=0)
    reqs = [types.SimpleNamespace(py_request_id=i, context_current_position=0, context_remaining_length=n)
            for i, n in enumerate(lens)]
    for step in steps:
        ids = [i for i, _, _ in step]
        k = torch.cat([K[i][c:c + n] for i, c, n in step])
        v = torch.cat([V[i][c:c + n] for i, c, n in step])
        q = torch.cat([Qr[i][c:c + n] for i, c, n in step])
        req = torch.cat([torch.full((n,), j, dtype=torch.int32) for j, (_, _, n) in enumerate(step)]).to(DEV)
        pos = torch.cat([torch.arange(c, c + n) for _, c, n in step]).to(DEV)
        klen = torch.cat([torch.full((n,), c + n, dtype=torch.int32) for _, c, n in step]).to(DEV)
        jqs_store_kv(k, v, pool, bt[ids], req, pos, side=(side[ids], klen))
        for i, _, n in step:
            arena.on_context_chunk(reqs[i], n)
        plan = P.JQSFp8Plan.build(arena, ids, [n for _, _, n in step], [c for _, c, _ in step],
                                  num_tokens=k.shape[0], device=DEV)
        assert plan is not None and plan.n_fp8 == len(step) and plan.fb_plan is None
        _, s_k, s_v = arena.scales(0)
        P.jqs_fp8_store(k, v, arena.layer(0), plan.fbt, plan.fon, req, pos, k.shape[0], s_k=s_k, s_v=s_v,
                        counters=arena.counter_row(0))
        out = torch.empty_like(q)
        P.jqs_prefill_attention_fp8(q, arena.layer(0), plan, sm_scale=d ** -0.5, scales=arena.scales(0), output=out,
                                    counters=arena.counter_row(0))
        for i, _, n in step:
            reqs[i].context_current_position += n
            reqs[i].context_remaining_length -= n
            arena.after_step(reqs[i])
        o = 0
        for i, c, n in step:
            p = torch.arange(c, c + n, device=DEV)
            kk, vv, qq = K[i][:c + n].transpose(0, 1), V[i][:c + n].transpose(0, 1), Qr[i][c:c + n]
            exact = R.prefill(qq, kk, vv, p, d ** -0.5)
            fp8 = R.prefill(_fp8_round(qq, scales[0]), _fp8_round(kk, scales[1]), _fp8_round(vv, scales[2]), p,
                            d ** -0.5)
            e_fp8, e_exact = _rel(out[o:o + n], fp8), _rel(out[o:o + n], exact)
            # the kernel against the reference on the same FP8 inputs (only its own rounding of P and the accumulation
            # order differ), and the end-to-end FP8 error: e4m3 keeps 3 mantissa bits (2^-4 relative rounding of every
            # q / k / v element), a sanity bound on what FP8 inputs can do to the output
            assert e_fp8 < 3e-2, (family, i, c, e_fp8)
            assert e_exact < 0.15, (family, i, c, e_exact)
            o += n
