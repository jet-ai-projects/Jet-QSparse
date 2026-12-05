# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the golden file of ``tests/test_golden.py`` from the ORIGINAL kernels: the Jet-QSparse backend of a
TensorRT-LLM checkout, importable as ``tensorrt_llm._torch.attention.backends.sparse.jqsparse`` (put the checkout on
PYTHONPATH in an environment where TensorRT-LLM runs). Needs a GPU; the CuTe cases need an SM100-family GPU.

    python tools/make_golden.py --source "<what was run, e.g. a tag>" [--out tests/golden/golden.json]

The recording's ``meta`` names the families and geometries run (``--families`` / ``--geoms``; a subset needs
``JQS_GOLDEN_PARTIAL=1`` in ``tests/test_golden.py``). Nothing is written, and the exit status is 1, when a case flags a
failure on the original kernels (a non-finite output, a CUDA-graph replay unequal to its eager step).
"""
import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import golden_cases as G  # noqa: E402


def versions() -> dict:
    import torch

    v = {"python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(),
         "compute_capability": ".".join(map(str, torch.cuda.get_device_capability()))}
    for p in ("torch", "triton", "nvidia-cutlass-dsl", "flashinfer-python", "numpy"):
        try:
            v[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            v[p] = None
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="a description of the kernels run (no paths)")
    ap.add_argument("--out", type=Path, default=ROOT / "tests" / "golden" / "golden.json")
    ap.add_argument("--families", nargs="+", default=list(G.FAMILIES), choices=list(G.FAMILIES))
    ap.add_argument("--geoms", nargs="+", default=None, choices=list(G.GEOMS))
    a = ap.parse_args()
    G.load(G.ORIGINAL)  # fails here unless the original backend is importable
    geoms = list(a.geoms or G.GEOMS)
    t0 = time.time()
    res = G.run_all(G.ORIGINAL, families=a.families, geoms=geoms,
                    log=lambda cid: print(f"{time.time() - t0:7.1f}s {cid}", flush=True))
    failed = G.failed_outputs(res)
    if failed:
        for cid, keys in sorted(failed.items()):
            print(f"FAILED {cid}: {keys}", file=sys.stderr)
        print(f"not written: {len(failed)} cases flag a failure", file=sys.stderr)
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"source": a.source, "module": G.ORIGINAL, "versions": versions(), "cases": len(res),
            "families": list(a.families), "geoms": geoms, "seconds": round(time.time() - t0, 1)}
    a.out.write_text(json.dumps({"meta": meta, "cases": res}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(res)} cases to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
