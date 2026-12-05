# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic kernel cases for the golden-file bit-identity test.

``tools/make_golden.py`` runs every case on the ORIGINAL kernels (the TensorRT-LLM backend,
``tensorrt_llm._torch.attention.backends.sparse.jqsparse``) and stores the SHA-256 of every output;
``tests/test_golden.py`` runs the same cases on this package and compares. Inputs come from numpy's PCG64 on the
host (stable across library versions), so both sides see the same bytes. Entries an output holds as don't-care are
zeroed before hashing: selection slots past a row's count, and scan statistics past its live blocks or past the
query group (the selector's scratch, which a previous call may have left anything in).

Covered, on the Triton and the CuTe kernels and four geometries:

* the K / V store: plain, with the bf16 side store of block 0 and the current block, with the key mean, into a pool
  whose unwritten bytes are NaN;
* the decode at lengths 1 .. 256K for every budget rule -- dense; union_blocks 32 / 64 / 128; union_frac; tau / cap
  from a synthetic budget table at rho 0.40 / 0.60 -- on each of those pools, and with the query pack and the store
  fused into one launch;
* batches of 1 .. 64 requests (bf16 blocks, key mean, fused store);
* the prefills (native, FMHA, FP8 dual with its arena, and the FP8 path's FMHA fallback), chunked, with a cached
  prefix;
* the fused store + decode captured in a CUDA graph and replayed at other lengths (must equal the eager step).
"""
import hashlib
import importlib
import types
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

BLOCK = 128
ORIGINAL = "tensorrt_llm._torch.attention.backends.sparse.jqsparse"
PACKAGE = "jet_qsparse"
GEOMS = {"g24x4d256": (24, 4, 256), "g16x2d256": (16, 2, 256), "g32x2d128": (32, 2, 128), "g64x4d256": (64, 4, 256)}
LEN_SWEEP = [1, 127, 128, 129, 4096, 32768, 131072, 262144]
BATCHES = [1, 2, 7, 16, 33, 64]
BUDGETS = {
    "dense": dict(sparse=False),
    "n32": dict(sparse=True, union_blocks=32),
    "n64": dict(sparse=True, union_blocks=64),
    "n128": dict(sparse=True, union_blocks=128),
    "frac": dict(sparse=True, union_frac=0.05, union_min=8),
    "rho40": dict(sparse=True, rho=0.40),
    "rho60": dict(sparse=True, rho=0.60),
}
STORE_VARIANTS = ("plain", "bf16", "mean_bf16", "nanfill")
FAMILIES = ("triton", "cute")
DEV = "cuda"


def load(prefix: str) -> types.SimpleNamespace:
    names = ["kernels", "select", "reference", "quant", "transform", "bf16_blocks", "prefill_fp8", "params"]
    return types.SimpleNamespace(**{n: importlib.import_module(f"{prefix}.{n}") for n in names})


def digest(t: torch.Tensor) -> dict:
    x = t.detach()
    if x.dtype == torch.bool:
        x = x.to(torch.uint8)
    raw = x.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
    return {"sha": hashlib.sha256(raw).hexdigest(), "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}


class Rng:
    """Host-side PCG64 draws, moved to the GPU."""

    def __init__(self, seed: int):
        self.g = np.random.Generator(np.random.PCG64(seed))

    def normal(self, shape, scale=1.0, dtype=torch.bfloat16) -> torch.Tensor:
        x = self.g.standard_normal(shape, dtype=np.float32)
        if scale != 1.0:
            x *= np.float32(scale)
        return torch.from_numpy(x).to(dtype).to(DEV)

    def bytes(self, n: int) -> torch.Tensor:
        return torch.from_numpy(self.g.integers(0, 256, n, dtype=np.uint8)).to(DEV)

    def perm(self, n: int) -> np.ndarray:
        return self.g.permutation(n)

    def uniform(self, lo, hi, n) -> torch.Tensor:
        return torch.from_numpy(self.g.uniform(lo, hi, n).astype(np.float32)).to(DEV)

    def integers(self, lo, hi, n) -> List[int]:
        return [int(x) for x in self.g.integers(lo, hi, n)]


def blocks(n: int) -> int:
    return (n + BLOCK - 1) // BLOCK


class Scene:
    """A batch of sequences on a paged pool: K / V drawn once (host PCG64); each sequence's live blocks on shuffled
    slots, the block table's other columns on slot 0."""

    def __init__(self, M, geom: Tuple[int, int, int], lens, seed: int):
        self.M, (self.h, self.kv, self.d) = M, geom
        self.lens = [int(n) for n in lens]
        r = Rng(seed)
        nbs = [blocks(n) for n in self.lens]
        self.maxb = max(nbs) + 1
        self.slots = sum(nbs) + 4
        perm = r.perm(self.slots)
        bt = np.zeros((len(self.lens), self.maxb), dtype=np.int32)
        o = 0
        for i, nb in enumerate(nbs):
            bt[i, :nb] = perm[o:o + nb]
            o += nb
        self.bt = torch.from_numpy(bt).to(DEV)
        tot = sum(self.lens)
        self.k = r.normal((tot, self.kv, self.d), 2.0)
        self.k[:, :, :8] += r.normal((1, self.kv, 8), 4.0)  # peaked attention, as the unit tests draw it
        self.v = r.normal((tot, self.kv, self.d))
        self.cu = np.concatenate([[0], np.cumsum(self.lens)]).tolist()
        self.fill = r.bytes(self.slots * self.slot_bytes())
        self.q = r.normal((len(self.lens), self.h, self.d), 3.0)
        self.mu = r.normal((self.kv, self.d), 1.5, torch.float32)
        self.mu[0] = 0  # the shipped key means zero some heads
        self.tau0 = r.uniform(0.05, 0.2, self.h)
        self.cap = r.uniform(0.05, 0.6, self.h)

    def slot_bytes(self) -> int:
        return 2 * self.kv * BLOCK * self.M.params.jqs_row_bytes(self.d)

    def pool(self, family: str, nanfill: bool = False, side: bool = False):
        u8 = (torch.full_like(self.fill, 0xFF) if nanfill else self.fill.clone()).view(self.slots, -1)
        pool = self.M.kernels.JQSPool(u8, u8.view(torch.float32), self.slot_bytes(), self.kv, self.d, kernels=family)
        if side:
            pool.bf16 = torch.zeros(self.M.bf16_blocks.side_buffer_shape(len(self.lens) + 2, self.kv, self.d),
                                    dtype=torch.bfloat16, device=DEV)
        return pool

    def xform(self):
        return self.M.transform.JQSLayerTransform(head_dim=self.d, num_kv_heads=self.kv, device=DEV, mu=self.mu)

    def side_slots(self) -> torch.Tensor:  # request r -> side slot r + 1 (slot 0 is never used)
        return torch.arange(1, len(self.lens) + 1, dtype=torch.int32, device=DEV)

    def store_prefix(self, pool, counts, side: bool = False, mean: bool = False):
        """Rows [0, counts[i]) of sequence i in one store call, as a prompt of that length writes them (the side
        store's length is the prompt's)."""
        idx = torch.cat([torch.arange(self.cu[i], self.cu[i] + c) for i, c in enumerate(counts)]).to(DEV)
        if idx.numel() == 0:
            return
        req = torch.cat([torch.full((c,), i, dtype=torch.int32) for i, c in enumerate(counts)]).to(DEV)
        pos = torch.cat([torch.arange(c, dtype=torch.int64) for c in counts]).to(DEV)
        kw = {}
        if side:
            kw["side"] = (self.side_slots(),
                          torch.cat([torch.full((c,), c, dtype=torch.int32) for c in counts]).to(DEV))
        if mean:
            kw["xform"] = self.xform()
        self.M.kernels.jqs_store_kv(self.k.index_select(0, idx), self.v.index_select(0, idx), pool, self.bt, req, pos,
                                    **kw)

    def current(self, lens):
        """The current token of every sequence at ``lens``: k, v [R, KV, D], req, positions, kv_lens."""
        idx = torch.tensor([self.cu[i] + n - 1 for i, n in enumerate(lens)], device=DEV)
        return (self.k.index_select(0, idx), self.v.index_select(0, idx),
                torch.arange(len(lens), dtype=torch.int32, device=DEV),
                torch.tensor([n - 1 for n in lens], dtype=torch.int64, device=DEV),
                torch.tensor(lens, dtype=torch.int32, device=DEV))

    def budget_kwargs(self, name: str) -> dict:
        b = dict(BUDGETS[name])
        rho = b.pop("rho", None)
        if rho is not None:
            tau = self.M.quant.budget_from_table(self.tau0, rho)[0].to(torch.float32).to(DEV).contiguous()
            b.update(tau=tau, cap_tok=self.cap.contiguous())
        return b


def canon_selection(sel: dict, kv_lens: torch.Tensor, g: int) -> Dict[str, torch.Tensor]:
    out = {k: sel[k] for k in ("qc", "qs", "qg")}
    if "idx" in sel:
        idx, cnt = sel["idx"].clone(), sel["cnt"]
        ar = torch.arange(idx.shape[-1], device=idx.device)
        idx[ar.view(1, 1, -1) >= cnt.unsqueeze(-1)] = 0
        live = ar.view(1, 1, -1, 1) < ((kv_lens.long() + BLOCK - 1) // BLOCK).view(-1, 1, 1, 1)
        out.update(idx=idx, cnt=cnt)
        for k in ("bm", "bl"):
            x = sel[k][..., :g].clone()
            x[~live.expand_as(x)] = 0
            out[k] = x
    return out


def decode(S, pool, budget: dict, lens, *, side=False, mean=False, fused=False, rows: Optional[int] = None):
    """One decode step of the first ``rows`` sequences at ``lens``: the current token's K / V into the pool (or
    fused into the query pack), then the decode. Returns the named outputs."""
    M = S.M
    t = len(lens) if rows is None else rows
    k1, v1, req, pos, kv_lens = S.current(lens[:t])
    q, bt = S.q[:t], S.bt[:t]
    out = torch.empty_like(q)
    store = dict(k=k1, v=v1, block_table=bt, req_idx=req, positions=pos)
    kw = dict(budget)
    if side:
        slots = S.side_slots()[:t]
        store["side"] = (slots, kv_lens)
        kw["bf16_slot"] = slots
    if mean:
        xf = S.xform()
        store["xform"] = xf
        q = xf.apply_q(q)
    if fused:
        kw["kv_store"] = store
    else:
        M.kernels.jqs_store_kv(pool=pool, **store)
    _, sel = M.kernels.jqs_decode_attention(q, pool, bt, req, kv_lens, sm_scale=S.d ** -0.5, output=out,
                                            return_selection=True, **kw)
    torch.cuda.synchronize()
    res = {"out": out.clone(), **{k: v.clone() for k, v in canon_selection(sel, kv_lens, S.h // S.kv).items()}}
    if not torch.isfinite(out.float()).all():
        res["NONFINITE"] = torch.ones(1)
    return res


def _side_live(S, pool, n: int) -> torch.Tensor:
    return pool.bf16[1:n + 1]


def store_and_decode_cases(M, family: str, gname: str) -> Iterator[Tuple[str, Callable[[], dict]]]:
    """Length sweep: the four store variants' pools, then every budget's decode on each, and the fused step."""
    S = Scene(M, GEOMS[gname], LEN_SWEEP, seed=1000 + list(GEOMS).index(gname))
    prompt = [n - 1 for n in S.lens]
    for variant in STORE_VARIANTS:
        side, mean, nan = variant in ("bf16", "mean_bf16"), variant == "mean_bf16", variant == "nanfill"
        pool = S.pool(family, nanfill=nan, side=side)
        S.store_prefix(pool, prompt, side=side, mean=mean)
        snap = (pool.u8.clone(), pool.bf16.clone() if side else None)
        base = {"pool": snap[0], **({"side": _side_live(S, pool, len(S.lens)).clone()} if side else {})}
        yield f"store/{family}/{gname}/{variant}", lambda b=base: b

        def restore(pool=pool, snap=snap):
            pool.u8.copy_(snap[0])
            if snap[1] is not None:
                pool.bf16.copy_(snap[1])

        for bname in BUDGETS:
            def run(pool=pool, restore=restore, bname=bname, side=side, mean=mean):
                restore()
                res = decode(S, pool, S.budget_kwargs(bname), S.lens, side=side, mean=mean)
                if bname == "dense":
                    res["pool_after"] = pool.u8.clone()
                    if side:
                        res["side_after"] = _side_live(S, pool, len(S.lens)).clone()
                return res
            yield f"decode/{family}/{gname}/{variant}/{bname}", run
        if variant in ("plain", "mean_bf16"):
            for bname in ("dense", "n64", "rho40"):
                def run_fused(pool=pool, restore=restore, bname=bname, side=side, mean=mean):
                    restore()
                    res = decode(S, pool, S.budget_kwargs(bname), S.lens, side=side, mean=mean, fused=True)
                    res["pool_after"] = pool.u8.clone()
                    if side:
                        res["side_after"] = _side_live(S, pool, len(S.lens)).clone()
                    return res
                yield f"fused/{family}/{gname}/{variant}/{bname}", run_fused


def batch_cases(M, family: str, gname: str) -> Iterator[Tuple[str, Callable[[], dict]]]:
    """Batches of 1 .. 64 requests of 1 .. 8192 tokens: bf16 blocks, key mean, the fused store."""
    r = Rng(2000 + list(GEOMS).index(gname))
    S = Scene(M, GEOMS[gname], r.integers(1, 8193, max(BATCHES)), seed=3000 + list(GEOMS).index(gname))
    pool = S.pool(family, side=True)
    S.store_prefix(pool, [n - 1 for n in S.lens], side=True, mean=True)
    snap = (pool.u8.clone(), pool.bf16.clone())
    for b in BATCHES:
        for bname in ("dense", "n64", "rho40"):
            def run(b=b, bname=bname):
                pool.u8.copy_(snap[0])
                pool.bf16.copy_(snap[1])
                return decode(S, pool, S.budget_kwargs(bname), S.lens, side=True, mean=True, fused=True, rows=b)
            yield f"batch/{family}/{gname}/b{b}/{bname}", run


def prefill_cases(M, family: str, gname: str) -> Iterator[Tuple[str, Callable[[], dict]]]:
    """Two requests prefilled in two chunked steps (a cached prefix in step 2), with the bf16 side store and the key
    mean: native, FMHA, FP8 dual, and FP8 dual with an arena too small for one request (the FMHA fallback)."""
    h, kv, d = GEOMS[gname]
    lens = [6000, 1500]
    S = Scene(M, GEOMS[gname], lens, seed=4000 + list(GEOMS).index(gname))
    qall = Rng(5000 + list(GEOMS).index(gname)).normal((sum(lens), h, d), 3.0)
    steps = [[(0, 0, 4096), (1, 0, 1500)], [(0, 4096, 1904)]]  # (request, cached, chunk)
    sm = d ** -0.5

    def write_rows(out, rows, fn):
        if isinstance(rows, slice):
            fn(out[rows])
        else:
            tmp = torch.empty((rows.numel(),) + tuple(out.shape[1:]), dtype=out.dtype, device=out.device)
            fn(tmp)
            out.index_copy_(0, rows, tmp)

    def run(mode, arena_pages=None):
        K, P = M.kernels, M.prefill_fp8
        pool = S.pool(family, side=True)
        slots = S.side_slots()
        outs, arena, reqs = {}, None, None
        if mode == "fp8":
            pages = arena_pages if arena_pages is not None else 2 * sum(blocks(n) for n in lens)
            arena = P.JQSPrefillArena({0: (kv, d)}, pages, DEV, {0: (2.0, 1.0, 2.0)}, mode="dual", report_every=0)
            reqs = [types.SimpleNamespace(py_request_id=100 + i, context_current_position=0,
                                          context_remaining_length=n) for i, n in enumerate(lens)]
        for si, step in enumerate(steps):
            rows = torch.cat([torch.arange(S.cu[i] + c, S.cu[i] + c + n) for i, c, n in step]).to(DEV)
            k, v, q = S.k.index_select(0, rows), S.v.index_select(0, rows), qall.index_select(0, rows)
            req = torch.cat([torch.full((n,), j, dtype=torch.int32) for j, (_, _, n) in enumerate(step)]).to(DEV)
            pos = torch.cat([torch.arange(c, c + n) for _, c, n in step]).to(DEV)
            klen = torch.cat([torch.full((n,), c + n, dtype=torch.int32) for _, c, n in step]).to(DEV)
            ids = [i for i, _, _ in step]
            bt = S.bt[ids]
            sl = slots[ids]
            ctx_len, ctx_cached = [n for _, _, n in step], [c for _, c, _ in step]
            ctx_req = torch.arange(len(step), dtype=torch.int32, device=DEV)
            store = dict(k=k, v=v, block_table=bt, req_idx=req, positions=pos, side=(sl, klen), xform=S.xform())
            out = torch.empty_like(q)
            K.jqs_store_kv(pool=pool, **store)  # dual: every row into the pool, every option, as prefill='fmha'
            if mode == "fp8":
                for i, _, n in step:
                    arena.on_context_chunk(reqs[i], n)
                plan = P.JQSFp8Plan.build(arena, [100 + i for i in ids], ctx_len, ctx_cached, num_tokens=len(rows),
                                          device=DEV)
                if plan is None:
                    K.jqs_prefill_attention_fmha(q, pool, bt, ctx_req, K.JQSFmhaPlan(ctx_len, ctx_cached, DEV),
                                                 sm_scale=sm, output=out, bf16_slot=sl)
                else:
                    if plan.n_fp8:
                        _, s_k, s_v = arena.scales(0)
                        P.jqs_fp8_store(k, v, arena.layer(0), plan.fbt, plan.fon, req, pos, len(rows), s_k=s_k,
                                        s_v=s_v, counters=arena.counter_row(0))
                    if plan.fb_plan is not None:
                        fb = plan.fb_rows
                        qfb = q[fb] if isinstance(fb, slice) else q.index_select(0, fb)
                        write_rows(out, fb, lambda o: K.jqs_prefill_attention_fmha(
                            qfb, pool, bt, plan.fb_req, plan.fb_plan, sm_scale=sm, output=o, bf16_slot=sl))
                    if plan.n_fp8:
                        P.jqs_prefill_attention_fp8(q, arena.layer(0), plan, sm_scale=sm, scales=arena.scales(0),
                                                    output=out, counters=arena.counter_row(0))
                for i, _, n in step:
                    reqs[i].context_current_position += n
                    reqs[i].context_remaining_length -= n
                    arena.after_step(reqs[i])
                outs[f"fp8_served_step{si}"] = torch.tensor([0 if plan is None else plan.n_fp8])
            elif mode == "fmha":
                K.jqs_prefill_attention_fmha(q, pool, bt, ctx_req, K.JQSFmhaPlan(ctx_len, ctx_cached, DEV),
                                             sm_scale=sm, output=out, bf16_slot=sl)
            else:
                cu = torch.tensor(np.concatenate([[0], np.cumsum(ctx_len)[:-1]]).tolist(), dtype=torch.int32,
                                  device=DEV)
                K.jqs_prefill_attention(q, pool, bt, ctx_req, cu, torch.tensor(ctx_len, dtype=torch.int32, device=DEV),
                                        torch.tensor(ctx_cached, dtype=torch.int32, device=DEV), max(ctx_len),
                                        sm_scale=sm, output=out, bf16_slot=sl)
            torch.cuda.synchronize()
            outs[f"out_step{si}"] = out.clone()
            if not torch.isfinite(out.float()).all():
                outs[f"NONFINITE_step{si}"] = torch.ones(1)
        outs["pool"] = pool.u8.clone()
        outs["side"] = _side_live(S, pool, len(lens)).clone()
        return outs

    for mode in ("native", "fmha", "fp8"):
        yield f"prefill/{family}/{gname}/{mode}", (lambda mode=mode: run(mode))
    yield f"prefill/{family}/{gname}/fp8_fallback", (lambda: run("fp8", arena_pages=12))


def graph_cases(M, family: str, gname: str) -> Iterator[Tuple[str, Callable[[], dict]]]:
    """The fused store + decode step (bf16 blocks, key mean) captured in a CUDA graph at one set of lengths and
    replayed at others: lengths, positions and the new rows come from device memory. Each replay must give the same
    output, pool and side buffer as the eager step from the same state."""
    sets = {"a": [20000, 3000, 129, 12000], "b": [16000, 3300, 1, 15001], "c": [20000, 3000, 129, 12000]}
    S = Scene(M, GEOMS[gname], [max(x) for x in zip(*sets.values())], seed=6000 + list(GEOMS).index(gname))
    for bname in ("dense", "n64", "rho40"):
        def run(bname=bname):
            pool = S.pool(family, side=True)
            snaps = {}
            for name, lens in sets.items():
                pool.u8.copy_(S.fill.view(S.slots, -1))
                pool.bf16.zero_()
                S.store_prefix(pool, [n - 1 for n in lens], side=True, mean=True)
                snaps[name] = (pool.u8.clone(), pool.bf16.clone())
            xf, slots = S.xform(), S.side_slots()
            k1, v1, req, pos, kvl = (x.clone() for x in S.current(sets["a"]))
            q = xf.apply_q(S.q).clone()
            out = torch.empty_like(q)
            kw = S.budget_kwargs(bname)

            def set_state(name):
                pool.u8.copy_(snaps[name][0])
                pool.bf16.copy_(snaps[name][1])
                for dst, src in zip((k1, v1, req, pos, kvl), S.current(sets[name])):
                    dst.copy_(src)

            def step():
                store = dict(k=k1, v=v1, block_table=S.bt, req_idx=req, positions=pos, side=(slots, kvl), xform=xf)
                M.kernels.jqs_decode_attention(q, pool, S.bt, req, kvl, sm_scale=S.d ** -0.5, output=out,
                                               bf16_slot=slots, max_live_blocks=S.maxb, kv_store=store, **kw)
            eager, bad = {}, {}
            for name in sets:
                set_state(name)
                step()
                torch.cuda.synchronize()
                eager[name] = (out.clone(), pool.u8.clone(), pool.bf16.clone())
                if not torch.isfinite(out.float()).all():
                    bad[f"NONFINITE_eager_{name}"] = torch.ones(1)
            set_state("a")
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                step()
            torch.cuda.current_stream().wait_stream(s)
            set_state("a")
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                step()
            res = dict(bad)
            for name in sets:
                set_state(name)
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                res[f"replay_{name}"] = out.clone()
                if not torch.isfinite(out.float()).all():
                    res[f"NONFINITE_replay_{name}"] = torch.ones(1)
                same = (torch.equal(out, eager[name][0]) and torch.equal(pool.u8, eager[name][1])
                        and torch.equal(pool.bf16, eager[name][2]))
                if not same:
                    res[f"REPLAY_{name}_DIFFERS_FROM_EAGER"] = torch.ones(1)
            res.update({f"eager_{k}": v[0] for k, v in eager.items()})
            del g
            return res
        yield f"graph/{family}/{gname}/{bname}", run


def all_cases(M, families=FAMILIES, geoms=None) -> Iterator[Tuple[str, Callable[[], dict]]]:
    """Every case as (id, thunk); the thunks of one generator share pools, so run them in order."""
    for family in families:
        for gname in (geoms or GEOMS):
            yield from store_and_decode_cases(M, family, gname)
            yield from batch_cases(M, family, gname)
            yield from prefill_cases(M, family, gname)
            yield from graph_cases(M, family, gname)
            torch.cuda.empty_cache()


def case_parts(cid: str) -> Tuple[str, str]:
    """``(family, geometry)`` of a case id (``<kind>/<family>/<geometry>/...``)."""
    parts = cid.split("/")
    return parts[1], parts[2]


def failed_outputs(res: Dict[str, dict]) -> Dict[str, List[str]]:
    """The cases whose outputs flag a failure (a non-finite output, a CUDA-graph replay unequal to its eager step)."""
    out = {cid: sorted(k for k in outs if k.startswith(("NONFINITE", "REPLAY_"))) for cid, outs in res.items()}
    return {cid: keys for cid, keys in out.items() if keys}


def run_all(prefix: str, families=FAMILIES, geoms=None, only=None, log=None, seen=None) -> Dict[str, dict]:
    """{case id: {output name: digest}} for every case (or the ids in ``only``). ``seen`` (a set): filled with the id of
    every case the generators yield, the ones ``only`` skips included (no extra GPU work)."""
    M = load(prefix)
    res = {}
    for cid, thunk in all_cases(M, families, geoms):
        if seen is not None:
            seen.add(cid)
        if only is not None and cid not in only:
            continue
        out = thunk()
        res[cid] = {k: digest(v) for k, v in out.items()}
        if log is not None:
            log(cid)
    return res
