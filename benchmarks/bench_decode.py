# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-step microbenchmark: one attention layer's fused store + decode (bf16 sink + current blocks, key mean),
captured in a CUDA graph and replayed, as an engine runs it.

    python benchmarks/bench_decode.py [--impl package|original] [--cells 128kx16 32kx32] [--geoms 24x4x256 32x2x128]
                                      [--budgets dense n64] [--families triton cute] [--json out.json]

``--impl original`` times the same kernels inside TensorRT-LLM (``tensorrt_llm._torch.attention.backends.sparse.
jqsparse``, importable from a TensorRT-LLM checkout) for comparison; run each implementation in its own process.
Prints the median replay time (ms) over ``--iters`` replays after ``--warmup`` replays.
"""
import argparse
import importlib
import json
import statistics
import sys

import torch

CELLS = {"128kx16": (131072, 16), "32kx32": (32768, 32), "250kx4": (256000, 4), "1kx64": (1024, 64)}
GEOMS = {"24x4x256": (24, 4, 256), "16x2x256": (16, 2, 256), "32x2x128": (32, 2, 128), "64x4x256": (64, 4, 256)}


def load(impl: str):
    prefix = "jet_qsparse" if impl == "package" else "tensorrt_llm._torch.attention.backends.sparse.jqsparse"
    return {n: importlib.import_module(f"{prefix}.{n}") for n in ("kernels", "transform", "bf16_blocks", "params",
                                                                  "cute_decode")}


def bench(M, family, geom, cell, budget, iters, warmup):
    K, T, B, P = M["kernels"], M["transform"], M["bf16_blocks"], M["params"]
    h, kv, d = geom
    n, rows = cell
    nb = (n + 127) // 128
    maxb = nb + 1
    slots = rows * maxb + 4
    g = torch.Generator(device="cuda").manual_seed(0)
    u8 = torch.randint(0, 256, (slots, 2 * kv * 128 * P.jqs_row_bytes(d)), dtype=torch.uint8, device="cuda",
                       generator=g)
    pool = K.JQSPool(u8, u8.view(torch.float32), u8.shape[1], kv, d, kernels=family)
    pool.bf16 = torch.zeros(B.side_buffer_shape(rows + 1, kv, d), dtype=torch.bfloat16, device="cuda")
    bt = torch.arange(rows * maxb, dtype=torch.int32, device="cuda").view(rows, maxb)
    # a valid NVFP4 history for every row: store random rows once (the bytes the decode reads)
    k = torch.randn(n - 1, kv, d, device="cuda", generator=g).to(torch.bfloat16)
    v = torch.randn(n - 1, kv, d, device="cuda", generator=g).to(torch.bfloat16)
    side = torch.arange(1, rows + 1, dtype=torch.int32, device="cuda")
    xf = T.JQSLayerTransform(head_dim=d, num_kv_heads=kv, device="cuda", mu=torch.randn(kv, d, generator=g,
                                                                                       device="cuda"))
    for r in range(rows):
        K.jqs_store_kv(k, v, pool, bt, torch.full((n - 1,), r, dtype=torch.int32, device="cuda"),
                       torch.arange(n - 1, device="cuda"), xform=xf,
                       side=(side, torch.full((n - 1,), n - 1, dtype=torch.int32, device="cuda")))
    q = torch.randn(rows, h, d, device="cuda", generator=g).to(torch.bfloat16)
    k1 = torch.randn(rows, kv, d, device="cuda", generator=g).to(torch.bfloat16)
    v1 = torch.randn(rows, kv, d, device="cuda", generator=g).to(torch.bfloat16)
    req = torch.arange(rows, dtype=torch.int32, device="cuda")
    pos = torch.full((rows,), n - 1, dtype=torch.int64, device="cuda")
    kvl = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    kw = dict(sparse=False) if budget == "dense" else dict(sparse=True, union_blocks=int(budget[1:]))
    kw.update(tau=torch.zeros(h, device="cuda"), cap_tok=torch.ones(h, device="cuda"))
    store = dict(k=k1, v=v1, block_table=bt, req_idx=req, positions=pos, side=(side, kvl), xform=xf)

    def step():
        # max_live_blocks: the engine's selector length at max_seq_len 262,144 (ceil(262144 / 128) = 2048)
        K.jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d ** -0.5, output=out, bf16_slot=side,
                               max_live_blocks=2048, kv_store=store, **kw)
    step()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        step()
    for _ in range(warmup):
        gr.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    del gr
    return statistics.median(ts)


def budget_arg(text: str) -> str:
    if text == "dense" or (text[:1] == "n" and text[1:].isdigit() and int(text[1:]) > 0):
        return text
    raise argparse.ArgumentTypeError(f"budget {text!r}: 'dense' or 'n<blocks>' (e.g. n64)")


def positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{n}: must be >= 1")
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["package", "original"], default="package")
    ap.add_argument("--cells", nargs="+", default=["128kx16", "32kx32"], choices=list(CELLS))
    ap.add_argument("--geoms", nargs="+", default=["24x4x256", "32x2x128"], choices=list(GEOMS))
    ap.add_argument("--budgets", nargs="+", default=["dense", "n64"], type=budget_arg)
    ap.add_argument("--families", nargs="+", default=None, choices=["triton", "cute"],
                    help="default: triton, and cute when the CuTe DSL decode kernels are available")
    ap.add_argument("--iters", type=positive_int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    M = load(a.impl)
    cute_ok = M["cute_decode"].cute_decode_available()
    if a.families is None:
        a.families = ["triton", "cute"] if cute_ok else ["triton"]
        if not cute_ok:
            print("note: the CuTe DSL decode kernels are unavailable (nvidia-cutlass-dsl, SM100-family GPU); "
                  "timing the Triton family only", file=sys.stderr)
    elif "cute" in a.families and not cute_ok:
        ap.error("--families cute: the CuTe DSL decode kernels are unavailable (install the 'cute' extra; they need "
                 "an SM100-family GPU)")
    stack = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, iters=a.iters, warmup=a.warmup)
    res = []
    for fam in a.families:
        for gname in a.geoms:
            for cname in a.cells:
                for budget in a.budgets:
                    ms = bench(M, fam, GEOMS[gname], CELLS[cname], budget, a.iters, a.warmup)
                    res.append(dict(impl=a.impl, family=fam, geom=gname, cell=cname, budget=budget, ms=round(ms, 4),
                                    **stack))
                    print(f"{a.impl:8s} {fam:6s} {gname:9s} {cname:8s} {budget:6s} {ms:8.4f} ms", flush=True)
                    torch.cuda.empty_cache()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
