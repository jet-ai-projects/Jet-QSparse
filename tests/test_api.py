# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The documented API gives the same bytes as the kernel calls it wraps (the calls the TensorRT-LLM integration makes):
pool layout, store with key mean and side buffer, decode for every budget kind (fused store included), the FP8 dual
prefill (also given the step's full tensors), warm-up + CUDA-graph capture with no eager step in between, empty
batches, padded batches, pool memory alignment and a pool on a second GPU. The host-side checks, the calibration-file
loaders and the FP8 prefill's step bookkeeping run on the CPU: ``test_api_validation.py``, ``test_loaders.py``,
``test_api_fp8_schedule.py``."""
import importlib.util
import json
import types

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs a Blackwell GPU (cvt.rn.f16x2.e2m1x2)")

import jet_qsparse as jq  # noqa: E402
from jet_qsparse import api  # noqa: E402
from jet_qsparse import kernels as K  # noqa: E402
from jet_qsparse import prefill_fp8 as P  # noqa: E402
from jet_qsparse import quant as Q  # noqa: E402
from jet_qsparse import reference as R  # noqa: E402
from jet_qsparse.cute_decode import cute_decode_available  # noqa: E402
from jet_qsparse.transform import JQSLayerTransform  # noqa: E402

DEV = "cuda"
FAMILIES = ["triton"] + (["cute"] if cute_decode_available() else [])
LENS = [1, 129, 4097, 20000]


def _world(h, kv, d, family, seed=21):
    torch.manual_seed(seed)
    nbs = [(n + 127) // 128 for n in LENS]
    maxb = max(nbs) + 1
    slots = sum(nbs) + 8
    bt = torch.zeros(len(LENS), maxb, dtype=torch.int32, device=DEV)
    perm = torch.randperm(slots, device=DEV).to(torch.int32)
    o = 0
    for i, nb in enumerate(nbs):
        bt[i, :nb] = perm[o:o + nb]
        o += nb
    ks = [(torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16) for n in LENS]
    vs = [torch.randn(n, kv, d, device=DEV).to(torch.bfloat16) for n in LENS]
    q = (torch.randn(len(LENS), h, d, device=DEV) * 3).to(torch.bfloat16)
    mu = torch.randn(kv, d, device=DEV).float()
    return types.SimpleNamespace(slots=slots, bt=bt, ks=ks, vs=vs, q=q, mu=mu, maxb=maxb)


def _pools(W, kv, d, family):
    """Two identical pools: one built through the API, one by hand as the TensorRT-LLM glue builds it."""
    a = jq.new_pool(W.slots, kv, d, kernels=family)
    a.u8.copy_(torch.randint(0, 256, a.u8.shape, dtype=torch.uint8, device=DEV, generator=None))
    u8 = a.u8.clone()
    b = K.JQSPool(u8, u8.view(torch.float32), a.slot_bytes, kv, d, kernels=family)
    jq.attach_side_buffer(a, len(LENS) + 1)
    b.bf16 = torch.zeros_like(a.bf16)
    return a, b


def _fill(W, pool, api: bool, mean):
    side = torch.arange(1, len(LENS) + 1, dtype=torch.int32, device=DEV)
    for i, n in enumerate(LENS):
        if n <= 1:
            continue
        k, v = W.ks[i][:n - 1], W.vs[i][:n - 1]
        req = torch.full((n - 1,), i, dtype=torch.int32, device=DEV)
        pos = torch.arange(n - 1, device=DEV)
        lens = torch.full((n - 1,), n - 1, dtype=torch.int32, device=DEV)
        if api:
            jq.store_kv(pool, k, v, W.bt, req, pos, key_mean=mean, side=(side, lens))
        else:
            K.jqs_store_kv(k, v, pool, W.bt, req, pos, xform=mean, side=(side, lens))
    return side


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("h,kv,d", [(24, 4, 256), (32, 2, 128)])
def test_pool_layout(h, kv, d, family):
    p = jq.new_pool(10, kv, d, kernels=family)
    ref = R.build_paged_pool(10, kv, d, DEV, kernels=family)
    assert (p.slot_bytes, p.page_bytes, p.head_bytes, p.sfk_chunked) == (ref.slot_bytes, ref.page_bytes,
                                                                         ref.head_bytes, ref.sfk_chunked)
    assert jq.slot_bytes(kv, d) == p.slot_bytes and jq.page_bytes(kv, d) == p.page_bytes


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("budget", ["dense", "fixed", "fraction", "table"])
@pytest.mark.parametrize("h,kv,d", [(24, 4, 256), (32, 2, 128)])
def test_store_and_decode_match_the_kernel_calls(h, kv, d, family, budget, tmp_path):
    W = _world(h, kv, d, family)
    pa, pb = _pools(W, kv, d, family)
    mean_api = jq.key_mean(W.mu)
    mean_raw = JQSLayerTransform(head_dim=d, num_kv_heads=kv, device=DEV, mu=W.mu)
    side = _fill(W, pa, True, mean_api)
    _fill(W, pb, False, mean_raw)
    assert torch.equal(pa.u8, pb.u8) and torch.equal(pa.bf16, pb.bf16)
    # the step: the current tokens, stored in the query-pack launch
    t = len(LENS)
    req = torch.arange(t, dtype=torch.int32, device=DEV)
    kvl = torch.tensor(LENS, dtype=torch.int32, device=DEV)
    pos = (kvl - 1).long()
    k1 = torch.stack([W.ks[i][n - 1] for i, n in enumerate(LENS)])
    v1 = torch.stack([W.vs[i][n - 1] for i, n in enumerate(LENS)])
    if budget == "dense":
        b, raw = jq.Budget.dense(), dict(sparse=False)
    elif budget == "fixed":
        b, raw = jq.Budget.fixed(64), dict(sparse=True, union_blocks=64)
    elif budget == "fraction":
        b, raw = jq.Budget.fraction(0.05, 8), dict(sparse=True, union_frac=0.05, union_min=8)
    else:
        tau0 = torch.rand(3, h) * 0.15 + 0.05
        cap = torch.rand(3, h) * 0.5 + 0.05
        f = tmp_path / "budget.json"
        f.write_text(json.dumps({"tau": tau0.tolist(), "cap_tok": cap.tolist(), "meta": {}}))
        b = jq.load_budget(str(f), 0.4, layer_ordinal=1)
        t0, c0, _ = Q.load_budget_table(str(f))
        raw = dict(sparse=True, tau=Q.budget_from_table(t0, 0.4)[0][1].to(DEV).contiguous(),
                   cap_tok=c0[1].to(DEV).contiguous())
    if "tau" not in raw:  # the TensorRT-LLM glue passes these for the static budgets and the dense decode
        raw.update(tau=torch.zeros(h, device=DEV), cap_tok=torch.ones(h, device=DEV))
    oa, ob = torch.empty_like(W.q), torch.empty_like(W.q)
    jq.decode(W.q, pa, W.bt, req, kvl, budget=b, sm_scale=d ** -0.5, output=oa, side_slots=side, key_mean=mean_api,
              fused_store=dict(k=k1, v=v1, positions=pos))
    K.jqs_decode_attention(W.q, pb, W.bt, req, kvl, sm_scale=d ** -0.5, output=ob, bf16_slot=side,
                           kv_store=dict(k=k1, v=v1, block_table=W.bt, req_idx=req, positions=pos,
                                         side=(side, kvl), xform=mean_raw), **raw)
    torch.cuda.synchronize()
    assert torch.equal(oa, ob) and torch.equal(pa.u8, pb.u8) and torch.equal(pa.bf16, pb.bf16)


@pytest.mark.parametrize("family", FAMILIES)
def test_fp8_prefill_matches_the_kernel_calls(family):
    pytest.importorskip("flashinfer")
    h, kv, d = 16, 2, 256
    lens = [6000, 1500]
    steps = [[(0, 4096), (1, 1500)], [(0, 1904)]]
    torch.manual_seed(3)
    maxb = max((n + 127) // 128 for n in lens) + 1
    slots = len(lens) * maxb + 4
    bt = torch.randperm(slots, device=DEV)[:len(lens) * maxb].view(len(lens), maxb).to(torch.int32)
    Kx = [torch.randn(n, kv, d, device=DEV).to(torch.bfloat16) for n in lens]
    Vx = [torch.randn(n, kv, d, device=DEV).to(torch.bfloat16) for n in lens]
    Qx = [torch.randn(n, h, d, device=DEV).to(torch.bfloat16) for n in lens]
    outs = {}
    for mode in ("api", "raw"):
        pool = jq.new_pool(slots, kv, d, kernels=family)
        jq.attach_side_buffer(pool, 3)
        side = torch.tensor([1, 2], dtype=torch.int32, device=DEV)
        if mode == "api":
            fp8 = jq.FP8Prefill({0: (kv, d)}, 128, {0: (2.0, 1.0, 2.0)})
            for i, n in enumerate(lens):
                fp8.add_request(i, n)
        else:
            arena = P.JQSPrefillArena({0: (kv, d)}, 128, DEV, {0: (2.0, 1.0, 2.0)}, mode="dual", report_every=0)
            reqs = [types.SimpleNamespace(py_request_id=i, context_current_position=0, context_remaining_length=n)
                    for i, n in enumerate(lens)]
        pos0 = [0, 0]
        res = []
        for step in steps:
            ids = [i for i, _ in step]
            k = torch.cat([Kx[i][pos0[i]:pos0[i] + n] for i, n in step])
            v = torch.cat([Vx[i][pos0[i]:pos0[i] + n] for i, n in step])
            q = torch.cat([Qx[i][pos0[i]:pos0[i] + n] for i, n in step])
            req = torch.cat([torch.full((n,), j, dtype=torch.int32) for j, (_, n) in enumerate(step)]).to(DEV)
            pos = torch.cat([torch.arange(pos0[i], pos0[i] + n) for i, n in step]).to(DEV)
            klen = torch.cat([torch.full((n,), pos0[i] + n, dtype=torch.int32) for i, n in step]).to(DEV)
            out = torch.empty_like(q)
            if mode == "api":
                plan = fp8.begin_step(step)
                jq.store_kv(pool, k, v, bt[ids], req, pos, side=(side[ids], klen))
                fp8.store(0, plan, k, v, req, pos)
                fp8.attention(0, plan, q, sm_scale=d ** -0.5, output=out, pool=pool, block_table=bt[ids],
                              side_slots=side[ids])
                fp8.end_step(plan)
            else:
                for i, n in step:
                    arena.on_context_chunk(reqs[i], n)
                plan = P.JQSFp8Plan.build(arena, ids, [n for _, n in step], [pos0[i] for i, _ in step],
                                          num_tokens=k.shape[0], device=DEV)
                K.jqs_store_kv(k, v, pool, bt[ids], req, pos, side=(side[ids], klen))
                _, s_k, s_v = arena.scales(0)
                P.jqs_fp8_store(k, v, arena.layer(0), plan.fbt, plan.fon, req, pos, k.shape[0], s_k=s_k, s_v=s_v,
                                counters=arena.counter_row(0))
                P.jqs_prefill_attention_fp8(q, arena.layer(0), plan, sm_scale=d ** -0.5, scales=arena.scales(0),
                                            output=out, counters=arena.counter_row(0))
                for i, n in step:
                    reqs[i].context_current_position += n
                    reqs[i].context_remaining_length -= n
                    arena.after_step(reqs[i])
            torch.cuda.synchronize()
            res.append(out.clone())
            for i, n in step:
                pos0[i] += n
        outs[mode] = (res, pool.u8.clone(), pool.bf16.clone())
    a, b = outs["api"], outs["raw"]
    assert all(torch.equal(x, y) for x, y in zip(a[0], b[0])) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])


def _cute_compiled() -> dict:
    from jet_qsparse import cute_decode

    return cute_decode._state().compiled


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("budget", ["fixed", "dense"])
@pytest.mark.parametrize("layout", ["contiguous", "padded", "sliced"])
def test_warmup_then_cuda_graph(family, budget, layout):
    """``warmup`` compiles every kernel the captured decode runs: the capture follows it with no eager step in between
    (a first CuTe call inside a capture raises), for the engine's padded block table and a column slice of a wider
    one as well as a contiguous one, and for the dense budget with side slots (its own CuTe kernel); the replay equals
    the eager step."""
    h, kv, d = 24, 4, 256
    W = _world(h, kv, d, family)
    pool, _ = _pools(W, kv, d, family)
    mean = jq.key_mean(W.mu)
    side = _fill(W, pool, True, mean)
    t = len(LENS)
    b = jq.Budget.fixed(64) if budget == "fixed" else jq.Budget.dense()
    if layout == "contiguous":
        bt = W.bt
    else:  # the engine pads its table's width past max_live_blocks; a slice keeps the wide row stride
        wide = torch.zeros(t, W.maxb + 4, dtype=torch.int32, device=DEV)
        wide[:, :W.maxb] = W.bt
        bt = wide if layout == "padded" else wide[:, :W.maxb]
    req = torch.arange(t, dtype=torch.int32, device=DEV)
    kvl = torch.tensor(LENS, dtype=torch.int32, device=DEV)
    out = torch.empty_like(W.q)

    def step():
        jq.decode(W.q, pool, bt, req, kvl, budget=b, sm_scale=d ** -0.5, output=out, side_slots=side,
                  key_mean=mean, max_live_blocks=W.maxb)

    jq.warmup(pool, t, h, budget=b, block_table=bt, side_slots=side, max_live_blocks=W.maxb)
    compiled = len(_cute_compiled()) if family == "cute" else 0
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    if family == "cute":
        assert len(_cute_compiled()) == compiled, "a CuTe kernel was compiled after the warm-up"
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    replay = out.clone()
    out.zero_()
    step()
    torch.cuda.synchronize()
    assert torch.equal(replay, out)


@pytest.mark.parametrize("family", FAMILIES)
def test_fp8_store_reads_only_the_context_rows(family):
    """``fp8.store`` / ``fp8.attention`` given the step's full tensors -- the context rows, then generation rows whose
    batch rows lie past the chunks -- write exactly what the context-only calls write: the same arena, counters, pool
    and context outputs, the trailing output rows untouched."""
    pytest.importorskip("flashinfer")
    h, kv, d = 16, 2, 256
    lens = [6000, 1500]
    step = [(0, 4096), (1, 1500)]
    nctx, ngen = 4096 + 1500, 12
    torch.manual_seed(5)
    maxb = max((n + 127) // 128 for n in lens) + 1
    slots = len(lens) * maxb + 4
    bt = torch.randperm(slots, device=DEV)[:len(lens) * maxb].view(len(lens), maxb).to(torch.int32)
    k = torch.randn(nctx + ngen, kv, d, device=DEV).to(torch.bfloat16)
    v = torch.randn(nctx + ngen, kv, d, device=DEV).to(torch.bfloat16)
    q = torch.randn(nctx + ngen, h, d, device=DEV).to(torch.bfloat16)
    req = torch.cat([torch.zeros(4096, dtype=torch.int32), torch.ones(1500, dtype=torch.int32),
                     torch.arange(2, 2 + ngen, dtype=torch.int32)]).to(DEV)  # generation rows: batch rows 2 ..
    pos = torch.cat([torch.arange(4096), torch.arange(1500), torch.randint(0, 6000, (ngen,))]).to(DEV)
    klen = torch.cat([torch.full((4096,), 4096), torch.full((1500,), 1500)]).to(torch.int32).to(DEV)
    side = torch.tensor([1, 2], dtype=torch.int32, device=DEV)
    res = {}
    for full in (False, True):
        rows = nctx + ngen if full else nctx
        pool = jq.new_pool(slots, kv, d, kernels=family)
        jq.attach_side_buffer(pool, 3)
        fp8 = jq.FP8Prefill({0: (kv, d)}, 128, {0: (2.0, 1.0, 2.0)})
        for i, n in enumerate(lens):
            fp8.add_request(i, n)
        plan = fp8.begin_step(step, num_tokens=rows)
        jq.store_kv(pool, k[:nctx], v[:nctx], bt, req[:nctx], pos[:nctx], side=(side, klen))
        fp8.store(0, plan, k[:rows], v[:rows], req[:rows], pos[:rows])
        out = torch.full((rows, h, d), 7.0, dtype=torch.bfloat16, device=DEV)
        fp8.attention(0, plan, q[:rows], sm_scale=d ** -0.5, output=out, pool=pool, block_table=bt, side_slots=side)
        torch.cuda.synchronize()
        res[full] = (out.clone(), fp8.arena.layer(0).view(torch.uint8).clone(), fp8.arena.counters.clone(),
                     pool.u8.clone(), pool.bf16.clone())
        fp8.end_step(plan)
    a, b = res[False], res[True]
    assert torch.equal(a[0], b[0][:nctx]) and bool((b[0][nctx:] == 7.0).all())
    assert all(torch.equal(x, y) for x, y in zip(a[1:], b[1:]))


@pytest.mark.parametrize("family", FAMILIES)
def test_an_empty_batch_is_a_no_op(family):
    """No rows: the store, the decode for every budget kind (fused store and side slots included), both prefills and
    the FP8 prefill do nothing (no compile, no launch); a warm-up needs at least one row."""
    h, kv, d = 16, 2, 256
    pool = jq.new_pool(8, kv, d, kernels=family)
    jq.attach_side_buffer(pool, 2)
    pool.u8.copy_(torch.randint(0, 256, pool.u8.shape, dtype=torch.uint8, device=DEV))
    snap = (pool.u8.clone(), pool.bf16.clone())
    bt = torch.zeros(1, 4, dtype=torch.int32, device=DEV)
    slots = torch.ones(1, dtype=torch.int32, device=DEV)
    i32, i64 = torch.zeros(0, dtype=torch.int32, device=DEV), torch.zeros(0, dtype=torch.int64, device=DEV)
    k = torch.zeros(0, kv, d, dtype=torch.bfloat16, device=DEV)
    q = torch.zeros(0, h, d, dtype=torch.bfloat16, device=DEV)
    out = torch.empty_like(q)
    jq.store_kv(pool, k, k, bt, i32, i64, side=(slots, i32))
    table = jq.Budget.table(torch.full((h,), 0.2, device=DEV), torch.full((h,), 0.5, device=DEV))
    for b in (jq.Budget.dense(), jq.Budget.fixed(64), jq.Budget.fraction(0.05, 8), table):
        assert jq.decode(q, pool, bt, i32, i32, budget=b, sm_scale=d ** -0.5, output=out, side_slots=slots,
                         fused_store=dict(k=k, v=k, positions=i64), max_live_blocks=4) is out
        got, sel = jq.decode(q, pool, bt, i32, i32, budget=b, sm_scale=d ** -0.5, output=out, return_selection=True)
        assert got is out and sel == {}
        with pytest.raises(ValueError, match="num_rows"):
            jq.warmup(pool, 0, h, budget=b, block_table=bt)
    jq.prefill_native(q, pool, bt, i32, [], [], sm_scale=d ** -0.5, output=out, side_slots=slots)
    if importlib.util.find_spec("flashinfer") is not None:
        jq.prefill_fmha(q, pool, bt, i32, [], [], sm_scale=d ** -0.5, output=out, side_slots=slots)
        fp8 = jq.FP8Prefill({0: (kv, d)}, 4, {0: (1.0, 1.0, 1.0)})
        plan = fp8.begin_step([])
        assert plan is None
        fp8.store(0, plan, k, k, i32, i64)
        fp8.attention(0, plan, q, sm_scale=d ** -0.5, output=out, pool=pool, block_table=bt, side_slots=slots)
        fp8.end_step(plan)
    torch.cuda.synchronize()
    assert torch.equal(pool.u8, snap[0]) and torch.equal(pool.bf16, snap[1])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("budget", ["dense", "fixed", "fraction", "table"])
def test_padding_rows_leave_the_live_rows_unchanged(family, budget):
    """A batch padded with live dummy rows -- ``kv_lens`` 1 on a reserved slot and side slot, the documented way to pad
    a captured batch -- gives the live rows the bytes of the unpadded decode."""
    from jet_qsparse.bf16_blocks import bf16_subtiles

    h, kv, d = 32, 2, 128
    W = _world(h, kv, d, family)
    pool, _ = _pools(W, kv, d, family)
    mean = jq.key_mean(W.mu)
    side = _fill(W, pool, True, mean)  # request slots 1 .. 4; slot 0 stays the dummies' (zeros)
    t, pad = len(LENS), 4
    if (K._splits(t * kv, 16, 64), bf16_subtiles(t, kv)) != (K._splits((t + pad) * kv, 16, 64),
                                                             bf16_subtiles(t + pad, kv)):
        pytest.skip("on this GPU the padded batch has other split counts (the same values in another order)")
    nbs = [(n + 127) // 128 for n in LENS]
    used = set(torch.cat([W.bt[i, :nb] for i, nb in enumerate(nbs)]).tolist())
    spare = min(set(range(W.slots)) - used)
    pool.u8[spare].zero_()  # the reserved slot of the dummy rows
    if budget == "dense":
        b = jq.Budget.dense()
    elif budget == "fixed":
        b = jq.Budget.fixed(64)
    elif budget == "fraction":
        b = jq.Budget.fraction(0.05, 8)
    else:
        b = jq.Budget.table(torch.rand(h, device=DEV) * 0.15 + 0.05, torch.rand(h, device=DEV) * 0.5 + 0.05)
    bt = torch.zeros(t + pad, W.maxb, dtype=torch.int32, device=DEV)
    bt[:t] = W.bt
    bt[t:, 0] = spare
    q = torch.cat([W.q, torch.randn(pad, h, d, device=DEV).to(torch.bfloat16)])
    kvl = torch.tensor(LENS + [1] * pad, dtype=torch.int32, device=DEV)
    slots = torch.cat([side, torch.zeros(pad, dtype=torch.int32, device=DEV)])
    req = torch.arange(t + pad, dtype=torch.int32, device=DEV)
    outs = []
    for rows in (t, t + pad):
        out = torch.empty_like(q[:rows])
        jq.decode(q[:rows], pool, bt[:rows], req[:rows], kvl[:rows], budget=b, sm_scale=d ** -0.5, output=out,
                  side_slots=slots[:rows], key_mean=mean, max_live_blocks=W.maxb)
        torch.cuda.synchronize()
        outs.append(out)
    assert torch.equal(outs[0], outs[1][:t]) and bool(torch.isfinite(outs[1][t:]).all())


def test_new_pool_takes_only_aligned_memory():
    """External pool memory must start at a 16-byte aligned address (the CuTe kernels' TMA descriptors)."""
    kv, d = 2, 128
    sb = jq.slot_bytes(kv, d)
    raw = torch.zeros(4 * sb + 16, dtype=torch.uint8, device=DEV)
    with pytest.raises(ValueError, match="16-byte"):
        jq.new_pool(4, kv, d, memory=raw[4:4 + 4 * sb].view(4, sb))
    pool = jq.new_pool(4, kv, d, memory=raw[16:16 + 4 * sb].view(4, sb))
    assert pool.u8.data_ptr() == raw.data_ptr() + 16


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_a_pool_on_another_device(monkeypatch):
    """A Triton-served pool on a GPU that is not the current one runs there (each call makes the pool's device current;
    the scratch is per device) and gives the bytes of the same pool on the current GPU; a CuTe-served pool on a second
    GPU raises (the CuTe kernels serve one device per process)."""
    h, kv, d, n = 32, 2, 128, 1000
    torch.manual_seed(0)
    k = (torch.randn(n, kv, d) * 2).to(torch.bfloat16)
    v = torch.randn(n, kv, d).to(torch.bfloat16)
    q = (torch.randn(1, h, d) * 3).to(torch.bfloat16)
    torch.cuda.set_device(0)
    res = []
    for dev in ("cuda:0", "cuda:1"):
        pool = jq.new_pool(16, kv, d, kernels="triton", device=dev)
        bt = torch.arange(8, dtype=torch.int32, device=dev).view(1, 8)
        jq.store_kv(pool, k.to(dev), v.to(dev), bt, torch.zeros(n, dtype=torch.int32, device=dev),
                    torch.arange(n, device=dev))
        out = torch.empty(1, h, d, dtype=torch.bfloat16, device=dev)
        jq.decode(q.to(dev), pool, bt, torch.zeros(1, dtype=torch.int32, device=dev),
                  torch.full((1,), n, dtype=torch.int32, device=dev), budget=jq.Budget.fixed(4), sm_scale=d ** -0.5,
                  output=out)
        torch.cuda.synchronize(dev)
        res.append((out.cpu(), pool.u8.cpu()))
    assert torch.cuda.current_device() == 0
    assert torch.equal(res[0][0], res[1][0]) and torch.equal(res[0][1], res[1][1])
    if "cute" in FAMILIES:
        monkeypatch.setattr(api, "_CUTE_DEVICE", torch.device("cuda", 0))
        pool = jq.new_pool(16, kv, d, kernels="cute", device="cuda:1")
        bt = torch.arange(8, dtype=torch.int32, device="cuda:1").view(1, 8)
        one = torch.ones(1, dtype=torch.int32, device="cuda:1")
        q1 = q.to("cuda:1")
        with pytest.raises(RuntimeError, match="one CUDA device per process"):
            jq.decode(q1, pool, bt, one - 1, one, budget=jq.Budget.dense(), sm_scale=d ** -0.5,
                      output=torch.empty_like(q1))
