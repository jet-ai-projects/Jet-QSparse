# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The API's host-side checks (runs on the CPU: a pool over CPU memory, the kernel entry points replaced by
recorders): a valid call reaches the kernel call the TensorRT-LLM integration makes, with the same arguments; a call
whose shapes, dtypes, strides or host lists do not fit raises before any launch; an empty batch is a no-op; the warm-up
table has the decode table's width and row stride; head dims, pool memory and kernel families are checked."""
import importlib.util
import types

import pytest
import torch

pytest.importorskip("triton")

import jet_qsparse as jq  # noqa: E402
from jet_qsparse import api  # noqa: E402
from jet_qsparse import kernels as K  # noqa: E402

KV, D, H = 2, 128, 16
BF16 = torch.bfloat16
I32 = torch.int32


def _pool(side: bool = True):
    sb = jq.slot_bytes(KV, D)
    u8 = torch.zeros((8, sb), dtype=torch.uint8)
    pool = K.JQSPool(u8, u8.view(torch.float32), sb, KV, D)
    if side:
        jq.attach_side_buffer(pool, 3)
    return pool


@pytest.fixture
def calls(monkeypatch):
    """The kernel entry points the API calls, recorded instead of launched."""
    got = []
    for name in ("jqs_store_kv", "jqs_decode_attention", "jqs_prefill_attention", "jqs_prefill_attention_fmha"):
        monkeypatch.setattr(K, name, lambda *a, _n=name, **k: got.append((_n, a, k)))
    monkeypatch.setattr(api, "_require_flashinfer", lambda what: None)
    return got


# ------------------------------------------------------------------------------------------------------ store --
def _store_args(n=5):
    qkv = torch.randn(n, (H + 2 * KV) * D).to(BF16)  # k / v as views of a fused qkv projection, as an engine has them
    return dict(k=qkv[:, H * D:(H + KV) * D].unflatten(-1, (KV, D)), v=qkv[:, (H + KV) * D:].unflatten(-1, (KV, D)),
                block_table=torch.zeros(2, 4, dtype=I32), req_idx=torch.zeros(n, dtype=I32), positions=torch.arange(n),
                side=(torch.tensor([1, 2], dtype=I32), torch.full((n,), n, dtype=I32)))


def _store(pool, a, **kw):
    jq.store_kv(pool, a.pop("k"), a.pop("v"), a.pop("block_table"), a.pop("req_idx"), a.pop("positions"), **a, **kw)


def test_store_kv_makes_the_kernel_call(calls):
    a = _store_args()
    mean = jq.key_mean(torch.randn(KV, D), device="cpu")
    pool, want = _pool(), dict(a)
    _store(pool, a, key_mean=mean)
    (name, args, kw), = calls
    assert name == "jqs_store_kv" and args[2] is pool
    assert all(x is want[k] for x, k in zip(args[:2] + args[3:], ("k", "v", "block_table", "req_idx", "positions")))
    assert kw == {"xform": mean, "side": want["side"]}


STORE_BAD = {
    "an extra KV head": lambda a: a.update(k=torch.randn(5, KV + 1, D).to(BF16), v=torch.randn(5, KV + 1, D).to(BF16)),
    "another head dim": lambda a: a.update(k=torch.randn(5, KV, 2 * D).to(BF16), v=torch.randn(5, KV, 2 * D).to(BF16)),
    "v unlike k": lambda a: a.update(v=a["v"][:4]),
    "a strided head dim": lambda a: a.update(k=torch.randn(5, KV, 2 * D).to(BF16)[:, :, ::2]),
    "integer k": lambda a: a.update(k=torch.zeros(5, KV, D, dtype=I32)),
    "a short req_idx": lambda a: a.update(req_idx=a["req_idx"][:4]),
    "an int64 req_idx": lambda a: a.update(req_idx=a["req_idx"].long()),
    "float positions": lambda a: a.update(positions=a["positions"].float()),
    "strided positions": lambda a: a.update(positions=torch.arange(10)[::2]),
    "an int64 block table": lambda a: a.update(block_table=a["block_table"].long()),
    "a column-major block table": lambda a: a.update(block_table=torch.zeros(4, 2, dtype=I32).t()),
    "a 1-D block table": lambda a: a.update(block_table=torch.zeros(4, dtype=I32)),
    "too few side slots": lambda a: a.update(side=(a["side"][0][:1], a["side"][1])),
    "int64 side slots": lambda a: a.update(side=(a["side"][0].long(), a["side"][1])),
    "short side lengths": lambda a: a.update(side=(a["side"][0], a["side"][1][:4])),
    "a key mean of other heads": lambda a: a.update(key_mean=jq.key_mean(torch.randn(KV + 1, D), device="cpu")),
}


@pytest.mark.parametrize("case", list(STORE_BAD))
def test_store_kv_refuses(case, calls):
    a = _store_args()
    STORE_BAD[case](a)
    with pytest.raises(ValueError):
        _store(_pool(), a)
    assert not calls


def test_store_kv_side_needs_the_side_buffer(calls):
    with pytest.raises(ValueError, match="attach_side_buffer"):
        _store(_pool(side=False), _store_args())
    _store(_pool(side=False), {**_store_args(), "side": None})
    assert len(calls) == 1


# ----------------------------------------------------------------------------------------------------- decode --
def _decode_args(t=3, f=None):
    a = dict(q=torch.randn(t, H, D).to(BF16), block_table=torch.zeros(2, 4, dtype=I32),
             req_idx=torch.zeros(t, dtype=I32), kv_lens=torch.ones(t, dtype=I32),
             output=torch.empty(t, H, D, dtype=BF16), side_slots=torch.tensor([1, 2], dtype=I32), max_live_blocks=4,
             fused_store=dict(k=torch.randn(t, KV, D).to(BF16), v=torch.randn(t, KV, D).to(BF16),
                              positions=torch.zeros(t, dtype=torch.int64)))
    if f is not None:
        f(a)
    return a


def _decode(pool, a, budget=None):
    return jq.decode(a.pop("q"), pool, a.pop("block_table"), a.pop("req_idx"), a.pop("kv_lens"),
                     budget=budget or jq.Budget.fixed(8), sm_scale=0.1, **a)


def test_decode_makes_the_kernel_call(calls):
    a = _decode_args()
    want = dict(a, fused_store=dict(a["fused_store"]))
    mean = jq.key_mean(torch.randn(KV, D), device="cpu")
    pool = _pool()
    _decode(pool, dict(a, key_mean=mean))
    (name, args, kw), = calls
    assert name == "jqs_decode_attention" and args[1] is pool
    assert all(x is want[k] for x, k in zip(args[:1] + args[2:], ("q", "block_table", "req_idx", "kv_lens")))
    fs = want["fused_store"]
    assert kw.pop("kv_store") == dict(k=fs["k"], v=fs["v"], block_table=want["block_table"], req_idx=want["req_idx"],
                                      positions=fs["positions"], side=(want["side_slots"], want["kv_lens"]), xform=mean)
    tau, cap = kw.pop("tau"), kw.pop("cap_tok")
    assert torch.equal(tau, torch.zeros(H)) and torch.equal(cap, torch.ones(H))
    assert kw == dict(sm_scale=0.1, output=want["output"], max_live_blocks=4, return_selection=False, sparse=True,
                      select_iters=16, union_blocks=8, bf16_slot=want["side_slots"])


DECODE_BAD = {
    "an output with too few rows": lambda a: a.update(output=a["output"][:2]),
    "a strided output": lambda a: a.update(output=torch.empty(3, H, 2 * D, dtype=BF16)[:, :, ::2]),
    "an integer output": lambda a: a.update(output=torch.empty(3, H, D, dtype=I32)),
    "q of another head dim": lambda a: a.update(q=torch.randn(3, H, 2 * D).to(BF16),
                                                output=torch.empty(3, H, 2 * D, dtype=BF16)),
    "q heads not a multiple of KV": lambda a: a.update(q=torch.randn(3, H + 1, D).to(BF16),
                                                       output=torch.empty(3, H + 1, D, dtype=BF16)),
    "a 2-D q": lambda a: a.update(q=torch.randn(3, H * D).to(BF16), output=torch.empty(3, H * D, dtype=BF16)),
    "a short req_idx": lambda a: a.update(req_idx=a["req_idx"][:2]),
    "int64 kv_lens": lambda a: a.update(kv_lens=a["kv_lens"].long()),
    "a strided block table": lambda a: a.update(block_table=torch.zeros(4, 2, dtype=I32).t()),
    "too few side slots": lambda a: a.update(side_slots=a["side_slots"][:1]),
    "fused rows unlike the decode rows": lambda a: a["fused_store"].update(k=a["fused_store"]["k"][:2],
                                                                           v=a["fused_store"]["v"][:2]),
    "fused v unlike k": lambda a: a["fused_store"].update(v=torch.randn(3, KV, 2 * D).to(BF16)),
    "short fused positions": lambda a: a["fused_store"].update(positions=a["fused_store"]["positions"][:2]),
    "a fused store without positions": lambda a: a["fused_store"].pop("positions"),
    "max_live_blocks 0": lambda a: a.update(max_live_blocks=0),
    "max_live_blocks -1": lambda a: a.update(max_live_blocks=-1),
    "a float max_live_blocks": lambda a: a.update(max_live_blocks=2.5),
    "a bool max_live_blocks": lambda a: a.update(max_live_blocks=True),
    "a key mean of another head dim": lambda a: a.update(key_mean=jq.key_mean(torch.randn(KV, 2 * D), device="cpu")),
}


@pytest.mark.parametrize("case", list(DECODE_BAD))
def test_decode_refuses(case, calls):
    with pytest.raises(ValueError):
        _decode(_pool(), _decode_args(f=DECODE_BAD[case]))
    assert not calls


def test_decode_checks_the_budget(calls):
    with pytest.raises(ValueError, match="Budget"):
        _decode(_pool(), _decode_args(), budget="fixed")
    with pytest.raises(ValueError, match="query heads"):
        _decode(_pool(), _decode_args(), budget=jq.Budget.table(torch.full((H // 2,), 0.1), torch.full((H // 2,), 0.5)))
    with pytest.raises(ValueError, match="side buffer"):
        _decode(_pool(side=False), _decode_args())
    assert not calls


def test_an_empty_decode_is_a_no_op(calls):
    a = _decode_args(t=0)
    out = a["output"]
    assert _decode(_pool(), a) is out
    got, sel = _decode(_pool(), dict(_decode_args(t=0), return_selection=True))
    assert got.shape == (0, H, D) and sel == {}
    with pytest.raises(ValueError, match="fused_store"):  # store rows, but no decode rows
        _decode(_pool(), _decode_args(t=0, f=lambda a: a.update(fused_store=_decode_args(t=2)["fused_store"])))
    assert not calls


# ----------------------------------------------------------------------------------------------------- warmup --
def test_warmup_builds_the_decode_table(monkeypatch):
    got = []
    monkeypatch.setattr(api, "decode", lambda q, pool, bt, req, kvl, **kw: got.append((q, bt, req, kvl, kw)))
    pool, wide = _pool(), torch.zeros(4, 12, dtype=I32)
    slots = torch.tensor([1, 2, 0, 0], dtype=I32)
    for table, want in ((wide, (12, 12)), (wide[:, :8], (8, 12)), (None, (8, 8))):
        jq.warmup(pool, 3, H, budget=jq.Budget.dense(), block_table=table, side_slots=slots, max_live_blocks=8)
        q, bt, req, kvl, kw = got[-1]
        assert (bt.shape[0], bt.shape[1], bt.stride(0), bt.stride(1), bt.dtype) == (3, *want, 1, I32)
        assert kw["max_live_blocks"] == 8 and torch.equal(kw["side_slots"], slots[:3])
        assert torch.equal(kvl, torch.ones(3, dtype=I32)) and torch.equal(req, torch.arange(3, dtype=I32))
        assert q.shape == (3, H, D) and q.dtype == BF16 and kw["budget"].kind == "dense"


def test_warmup_refuses(monkeypatch):
    monkeypatch.setattr(api, "decode", lambda *a, **k: pytest.fail("decoded"))
    pool, b = _pool(), jq.Budget.fixed(8)
    with pytest.raises(ValueError, match="num_rows"):
        jq.warmup(pool, 0, H, budget=b, max_live_blocks=8)
    with pytest.raises(ValueError, match="block_table"):  # a width-1 table can never match the decode's
        jq.warmup(pool, 3, H, budget=b)
    for bad in (torch.zeros(8, 4, dtype=I32).t(), torch.zeros(4, 8, dtype=torch.int64)):
        with pytest.raises(ValueError, match="block_table"):
            jq.warmup(pool, 3, H, budget=b, block_table=bad)
    for bad in (-1, 0, True, 2.0):
        with pytest.raises(ValueError, match="max_live_blocks"):
            jq.warmup(pool, 3, H, budget=b, max_live_blocks=bad)


# ---------------------------------------------------------------------------------------------------- prefill --
def _ctx_args(lens=(3, 2), cached=(0, 5)):
    n = sum(lens)
    return dict(q=torch.randn(n, H, D).to(BF16), block_table=torch.zeros(2, 4, dtype=I32),
                ctx_req=torch.arange(len(lens), dtype=I32), ctx_lens=list(lens), ctx_cached=list(cached),
                output=torch.empty(n, H, D, dtype=BF16), side_slots=torch.tensor([1, 2], dtype=I32))


def _prefill(fn, pool, a):
    getattr(jq, fn)(a.pop("q"), pool, a.pop("block_table"), a.pop("ctx_req"), a.pop("ctx_lens"), a.pop("ctx_cached"),
                    sm_scale=0.1, **a)


def test_prefill_native_makes_the_kernel_call(calls):
    a = _ctx_args()
    want = dict(a)
    _prefill("prefill_native", _pool(), a)
    (name, args, kw), = calls
    assert name == "jqs_prefill_attention" and args[0] is want["q"] and args[3] is want["ctx_req"]
    assert [t.tolist() for t in args[4:7]] == [[0, 3], [3, 2], [0, 5]] and args[7] == 3
    assert all(t.dtype == I32 for t in args[4:7])
    assert kw == dict(sm_scale=0.1, output=want["output"], bf16_slot=want["side_slots"])


def _plan_key(plan):
    """Everything a JQSFmhaPlan hands the kernels: per group its pages, per query window the ragged-batch arguments."""
    return [(g["r0"], g["r1"], g["pages"], g["preq"].tolist(), g["pidx"].tolist(), g["plen"].tolist(),
             [(w["q0"], w["q1"], w["batch"], w["max_q"], w["max_kv"], w["seq_lens"].tolist(), w["cu_q"].tolist(),
               w["cu_k"].tolist(), w["sbt"].tolist()) for w in g["windows"]]) for g in plan.groups]


def test_prefill_fmha_makes_the_kernel_call(calls):
    a = _ctx_args(lens=(3, 2), cached=(130, 7))  # unequal lists: a swap of lens and cached changes the plan
    want = dict(a)
    _prefill("prefill_fmha", _pool(), a)
    (name, args, kw), = calls
    assert name == "jqs_prefill_attention_fmha" and args[0] is want["q"] and isinstance(args[4], K.JQSFmhaPlan)
    assert _plan_key(args[4]) == _plan_key(K.JQSFmhaPlan([3, 2], [130, 7], "cpu"))
    assert _plan_key(args[4]) != _plan_key(K.JQSFmhaPlan([130, 7], [3, 2], "cpu"))
    assert kw == dict(sm_scale=0.1, output=want["output"], bf16_slot=want["side_slots"])


PREFILL_BAD = {
    "lists of unequal length": lambda a: a.update(ctx_cached=[0]),
    "rows unlike the chunks": lambda a: a.update(ctx_lens=[3, 3]),
    "a short ctx_req": lambda a: a.update(ctx_req=a["ctx_req"][:1]),
    "an int64 ctx_req": lambda a: a.update(ctx_req=a["ctx_req"].long()),
    "a negative cached count": lambda a: a.update(ctx_cached=[0, -1]),
    "an output with too few rows": lambda a: a.update(output=a["output"][:4]),
    "too few side slots": lambda a: a.update(side_slots=a["side_slots"][:1]),
}


@pytest.mark.parametrize("fn", ["prefill_native", "prefill_fmha"])
@pytest.mark.parametrize("case", list(PREFILL_BAD))
def test_prefill_refuses(fn, case, calls):
    a = _ctx_args()
    PREFILL_BAD[case](a)
    with pytest.raises(ValueError):
        _prefill(fn, _pool(), a)
    assert not calls


@pytest.mark.parametrize("fn", ["prefill_native", "prefill_fmha"])
def test_an_empty_prefill_is_a_no_op(fn, calls):
    _prefill(fn, _pool(), _ctx_args(lens=(), cached=()))
    _prefill(fn, _pool(), _ctx_args(lens=(0,), cached=(7,)))
    assert not calls


def test_the_flashinfer_paths_name_the_extra(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name == "flashinfer" else real(name, *a, **k))
    with pytest.raises(ImportError, match=r"jet-qsparse\[fp8-prefill\]"):
        _prefill("prefill_fmha", _pool(), _ctx_args())
    with pytest.raises(ImportError, match=r"jet-qsparse\[fp8-prefill\]"):
        jq.FP8Prefill({0: (KV, D)}, 4, {}, device="cpu")


# ------------------------------------------------------------------------------------------- pools and kernels --
@pytest.mark.parametrize("args,kw,match", [
    ((8, KV, 192), {}, "head_dim"), ((8, KV, 384), {}, "head_dim"), ((8, KV, 32), {}, "head_dim"),
    ((8, KV, 512), {"kernels": "cute"}, "head_dim"), ((8, KV, 64), {"kernels": "cute"}, "head_dim"),
    ((0, KV, D), {}, "num_slots"), ((8, 0, D), {}, "num_kv_heads"), ((8, KV, D), {"kernels": "bogus"}, "kernels"),
    ((8, KV, D), {"device": "cpu"}, "CUDA device"),
])
def test_new_pool_refuses(args, kw, match):
    with pytest.raises(ValueError, match=match):
        jq.new_pool(*args, **kw)


def test_new_pool_checks_its_memory():
    sb = jq.slot_bytes(KV, D)
    raw = torch.zeros(4 * sb + 64, dtype=torch.uint8)
    o = -raw.data_ptr() % 16
    mem = raw[o:o + 4 * sb].view(4, sb)
    with pytest.raises(ValueError, match="16-byte"):
        jq.new_pool(4, KV, D, memory=raw[o + 4:o + 4 + 4 * sb].view(4, sb))
    for bad in (mem.view(torch.int8), mem[:3], mem.t()):
        with pytest.raises(ValueError, match="contiguous uint8"):
            jq.new_pool(4, KV, D, memory=bad)
    with pytest.raises(ValueError, match="CUDA device"):  # aligned, but not on a GPU
        jq.new_pool(4, KV, D, memory=mem)


def test_resolve_kernels():
    assert jq.resolve_kernels("triton", D) == jq.resolve_kernels("triton", 64) == "triton"
    assert jq.resolve_kernels("auto", 512) == "triton"  # the CuTe kernels take 128 or 256
    assert jq.resolve_kernels("auto", D, "cpu") == "triton"
    for kernels, d in (("triton", 192), ("auto", 384), ("cute", 512), ("cute", 64)):
        with pytest.raises(ValueError, match="head_dim"):
            jq.resolve_kernels(kernels, d)
    with pytest.raises(ValueError, match="kernels must be"):
        jq.resolve_kernels("bogus", D)
    with pytest.raises(RuntimeError, match="SM100"):
        jq.resolve_kernels("cute", D, "cpu")


def test_cute_pools_stay_on_one_device(monkeypatch):
    monkeypatch.setattr(api, "_CUTE_DEVICE", None)

    def pool(kernels, device):
        return types.SimpleNamespace(kernels=kernels, u8=torch.empty(1, device=device))

    api._check_cute_device(pool("cute", "cpu"))
    api._check_cute_device(pool("cute", "cpu"))
    api._check_cute_device(pool("triton", "meta"))
    with pytest.raises(RuntimeError, match="one CUDA device per process"):
        api._check_cute_device(pool("cute", "meta"))
