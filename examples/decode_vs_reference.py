# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense and sparse Jet-QSparse decode of a few random sequences, checked against the float64 reference.

    python examples/decode_vs_reference.py [--kernels auto|triton|cute] [--blocks 8]

Stores four sequences (1 to 9,000 tokens) into an NVFP4 pool and checks, against ``jet_qsparse.reference`` evaluated
in float64:

* the store: the pool's dequantised K and V rows equal the reference pack of the input rows;
* the dense decode (``Budget.dense()``): the output against attention over every key;
* the fixed budget of ``--blocks`` blocks (``Budget.fixed``): the selection -- per KV head ``min(blocks, live
  blocks)`` ascending block ids, the current block among them, no dropped block ranked above a kept one beyond the
  selector's 1e-4 tie band on the kernel's own block statistics, those statistics within the tested tolerance of
  float64 (2e-3 Triton, 1e-5 CuTe), any difference from the float64 reference selection a near-tie -- and the output
  against attention over the selected blocks.

The exit status is non-zero if any check fails, an output is not finite, or the worst relative error reaches 2e-2.
Needs a Blackwell GPU (the kernels convert E2M1 with ``cvt.rn.f16x2.e2m1x2``).
"""
import argparse
import math

import torch

import jet_qsparse as jqs
from jet_qsparse import reference as R

TIE = 1e-4  # the selector's tie band in block mass (3 / 2^16 bisection resolution, as the kernel tests use)
STATS_TOL = {"triton": 2e-3, "cute": 1e-5}  # kernel block masses vs float64 (the kernel tests' tolerances)


def block_mass(m: torch.Tensor, lsum: torch.Tensor) -> torch.Tensor:
    """Per (KV head, block, query head in group) the normalised block mass from ``(m, l)`` in log2 units."""
    w = torch.exp2(m - m.amax(1, keepdim=True)) * lsum
    return w / w.sum(1, keepdim=True)


def ranked(mass: torch.Tensor, cur: int) -> torch.Tensor:
    """The fixed budget's ranking key: the group maximum of the block mass, the current block forced first."""
    um = mass.amax(-1).clone()
    um[:, cur] = 2.0
    return um


def check_selection(sel, row: int, n: int, blocks: int, g: int, ref_mass: torch.Tensor, tol: float):
    """``(picked [KV, nb] bool, problems)`` of the kernel's fixed-budget selection for one row."""
    kv, nb, cur = ref_mass.shape[0], ref_mass.shape[1], (n - 1) // 128
    problems = []
    mass = block_mass(sel["bm"][row, :, :nb, :g].double(), sel["bl"][row, :, :nb, :g].double())
    err = (mass - ref_mass).abs().max().item()
    if not err < tol:
        problems.append(f"kernel block masses differ from float64 by {err:.2e} (>= {tol:.0e})")
    own = ranked(mass, cur)
    picked = torch.zeros(kv, nb, dtype=torch.bool, device=ref_mass.device)
    for c in range(kv):
        k = int(sel["cnt"][row, c])
        ids = sel["idx"][row, c, :k].long()
        if k != min(blocks, nb):
            problems.append(f"KV head {c}: {k} blocks, {min(blocks, nb)} expected")
        if k and (int(ids.min()) < 0 or int(ids.max()) >= nb):
            problems.append(f"KV head {c}: block ids {ids.tolist()} outside [0, {nb})")
            continue
        if not bool(torch.all(ids[1:] > ids[:-1])):
            problems.append(f"KV head {c}: block ids not strictly ascending")
        picked[c, ids] = True
        if not picked[c, cur]:
            problems.append(f"KV head {c}: the current block {cur} is not selected")
        if 0 < k < nb:
            low = own[c][picked[c]].min()
            above = (~picked[c] & (own[c] > low + TIE)).nonzero().flatten().tolist()
            if above:
                problems.append(f"KV head {c}: dropped blocks {above[:8]} outrank a kept one (kernel statistics)")
    return picked, problems


def near_tie(picked: torch.Tensor, want: torch.Tensor, ref_mass: torch.Tensor, cur: int, tol: float) -> list:
    """The KV heads whose kernel selection is not a top-``k`` set of the float64 ranking within ``tol + TIE``."""
    um, bad = ranked(ref_mass, cur), []
    for c in range(picked.shape[0]):
        if torch.equal(picked[c], want[c]) or bool(picked[c].all()):
            continue
        low = um[c][picked[c]].min()
        above = (~picked[c] & (um[c] > low + tol + TIE)).nonzero().flatten().tolist()
        if above:
            bad.append((c, above[:8]))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kernels", default="auto", choices=["auto", "triton", "cute"])
    ap.add_argument("--blocks", type=int, default=8, help="the fixed budget, in 128-token blocks")
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=256)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev, h, kv, d = "cuda", a.heads, a.kv_heads, a.head_dim
    g = h // kv
    lens = [1, 300, 2000, 9000]
    maxb = max((n + 127) // 128 for n in lens)
    num_slots = len(lens) * maxb
    pool = jqs.new_pool(num_slots, kv, d, kernels=a.kernels)
    block_table = torch.randperm(num_slots, device=dev).view(len(lens), maxb).to(torch.int32)
    failures = []
    hats = []
    for row, n in enumerate(lens):  # a prompt of n tokens per sequence
        k = (torch.randn(n, kv, d, device=dev) * 2).to(torch.bfloat16)
        v = torch.randn(n, kv, d, device=dev).to(torch.bfloat16)
        jqs.store_kv(pool, k, v, block_table, torch.full((n,), row, dtype=torch.int32, device=dev),
                     torch.arange(n, device=dev))
        k_hat = R.dequant(*R.read_sequence(pool, block_table[row], n, 0))
        v_hat = R.dequant(*R.read_sequence(pool, block_table[row], n, 1))
        for name, got, x in (("K", k_hat, k), ("V", v_hat, v)):
            if not torch.equal(got, R.pack_dequant(x.transpose(0, 1))):
                failures.append(f"store len {n}: the pool's {name} rows differ from the reference pack")
        hats.append((k_hat, v_hat))
    q = (torch.randn(len(lens), h, d, device=dev) * 3).to(torch.bfloat16)
    req = torch.arange(len(lens), dtype=torch.int32, device=dev)
    kv_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    sm_scale = d ** -0.5
    q_hat = R.pack_dequant(q)  # the query as the kernels pack it
    tol = STATS_TOL[pool.kernels]
    print(f"pool: {num_slots} slots of {jqs.slot_bytes(kv, d)} B, kernels={pool.kernels}; H={h} KV={kv} D={d}")
    worst = 0.0
    for budget in (jqs.Budget.dense(), jqs.Budget.fixed(a.blocks)):
        out = torch.empty_like(q)
        _, sel = jqs.decode(q, pool, block_table, req, kv_lens, budget=budget, sm_scale=sm_scale, output=out,
                            return_selection=True)
        for row, n in enumerate(lens):
            k_hat, v_hat = hats[row]
            note = ""
            if budget.kind == "dense":
                ref = R.decode_dense(q_hat[row], k_hat, v_hat, sm_scale)
            else:
                m, lsum = R.block_stats(q_hat[row], k_hat, sm_scale)
                ref_mass = block_mass(m, lsum)
                picked, problems = check_selection(sel, row, n, a.blocks, g, ref_mass, tol)
                want = R.select_from_stats(m, lsum, n, None, None, union_blocks=a.blocks)
                if torch.equal(picked, want):
                    same = "equal"
                else:
                    off = near_tie(picked, want, ref_mass, (n - 1) // 128, tol)
                    same = "differs within the tie tolerance" if not off else "DIFFERS"
                    problems += [f"KV head {c}: dropped blocks {b} outrank a kept one in float64" for c, b in off]
                failures += [f"{budget.kind} len {n}: {p}" for p in problems]
                note = f"  {int(picked.sum())} blocks, reference selection {same}"
                ref = R.decode_blocks(q_hat[row], k_hat, v_hat, sm_scale, picked)
            if not bool(torch.isfinite(out[row]).all()):
                failures.append(f"{budget.kind} len {n}: non-finite output")
                print(f"{budget.kind:6s} len {n:5d}: non-finite output{note}")
                continue
            err = ((out[row].double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()
            if not math.isfinite(err):
                failures.append(f"{budget.kind} len {n}: non-finite reference")
                err = math.inf
            worst = max(worst, err)
            print(f"{budget.kind:6s} len {n:5d}: max rel. error vs float64 reference {err:.2e}{note}")
    for f in failures:
        print(f"FAILED {f}")
    print(f"worst {worst:.2e}, {len(failures)} failed checks")
    return 0 if worst < 2e-2 and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
