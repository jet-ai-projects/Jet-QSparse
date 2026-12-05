# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bit-identity with the original kernels: every case of ``golden_cases`` run on this package must give the outputs
whose SHA-256 ``tools/make_golden.py`` recorded from the TensorRT-LLM backend, with no non-finite output and every
CUDA-graph replay equal to its eager step; the recording must hold every case ``golden_cases`` produces (for its
recorded families and geometries); and a second run in the same process must give the same bytes again.

``JQS_GOLDEN=<file>`` compares against another golden file (e.g. one recorded on a different software stack).
``JQS_REQUIRE_GOLDEN=1`` (release checks) turns this module's skips -- no GPU, no golden file, a golden file from
another stack -- into failures, so that a green run proves the comparison ran. ``JQS_GOLDEN_PARTIAL=1`` accepts a
recording of a subset of the families or geometries (``make_golden.py --families / --geoms``)."""
import json
import os
from pathlib import Path

import pytest
import torch

import golden_cases as G

GOLDEN = Path(os.environ.get("JQS_GOLDEN") or Path(__file__).parent / "golden" / "golden.json")
REQUIRE = os.environ.get("JQS_REQUIRE_GOLDEN", "") == "1"
PARTIAL = os.environ.get("JQS_GOLDEN_PARTIAL", "") == "1"


def _skip(reason: str):
    if REQUIRE:
        pytest.fail(f"{reason} (JQS_REQUIRE_GOLDEN=1)", pytrace=False)
    pytest.skip(reason)


def _golden():
    return json.loads(GOLDEN.read_text()) if GOLDEN.is_file() else {"cases": {}}


def _families():
    from jet_qsparse.cute_decode import cute_decode_available

    return G.FAMILIES if cute_decode_available() else ("triton",)


def _cute_import_error() -> str:
    try:
        import cutlass.cute  # noqa: F401
    except Exception as e:  # noqa: BLE001 - reported, whatever it is
        return f"{type(e).__name__}: {e}"
    return "the CuTe DSL imports, but cute_decode_available() is False"


def _stack_mismatch(meta: dict) -> list:
    """Bit-identity holds for the same compiled code: the same GPU architecture and the same Triton / CuTe DSL / torch
    builds as the golden run. Elsewhere the kernels are checked against the float64 reference instead."""
    import importlib.metadata

    want = meta.get("versions", {})
    have = {"compute_capability": ".".join(map(str, torch.cuda.get_device_capability()))}
    for p in ("torch", "triton", "nvidia-cutlass-dsl", "flashinfer-python"):
        try:
            have[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            have[p] = None
    return [f"{k}: {have[k]} here, {want.get(k)} in the golden run" for k in have if have[k] != want.get(k)]


@pytest.fixture(scope="module")
def golden():
    if not torch.cuda.is_available():
        _skip("needs a GPU")
    if not GOLDEN.is_file():
        _skip(f"no golden file {GOLDEN} (tools/make_golden.py)")
    g = _golden()
    bad = _stack_mismatch(g.get("meta", {}))
    if bad:
        _skip("golden file made on another stack (" + "; ".join(bad) + ")")
    return g


@pytest.fixture(scope="module")
def produced(golden):
    """``(results of the recorded cases, ids of every case the generators produce)`` on this package."""
    seen: set = set()
    res = G.run_all(G.PACKAGE, families=_families(), only=set(golden["cases"]), seen=seen)
    return res, seen


@pytest.fixture(scope="module")
def results(produced):
    return produced[0]


@pytest.mark.parametrize("cid", sorted(_golden()["cases"]))
def test_bit_identical(cid, golden, results):
    if cid not in results:
        fam = G.case_parts(cid)[0]
        if fam in G.FAMILIES and fam not in _families():
            pytest.fail(f"{cid}: the golden file has {fam} cases and this stack matches the recording, but the {fam} "
                        f"kernels do not load here ({_cute_import_error()})", pytrace=False)
        pytest.fail(f"{cid}: recorded, but tests/golden_cases.py does not produce it (a stale golden file or a "
                    "renamed case)", pytrace=False)
    want, got = golden["cases"][cid], results[cid]
    assert sorted(got) == sorted(want), (sorted(got), sorted(want))
    bad = [k for k in want if got[k] != want[k]]
    assert not bad, f"{cid}: {bad} differ from the original kernels"
    assert not [k for k in got if k.startswith(("NONFINITE", "REPLAY_"))], got.keys()


def test_recording_covers_every_case(golden, produced):
    """Every case the generators produce for the recorded families and geometries is in the golden file (a case that
    is not recorded would never run), and the recording is of the whole suite unless ``JQS_GOLDEN_PARTIAL=1``."""
    meta = golden.get("meta", {})
    fams, geoms = meta.get("families", list(G.FAMILIES)), meta.get("geoms", list(G.GEOMS))
    want = {cid for cid in produced[1] if G.case_parts(cid)[0] in fams and G.case_parts(cid)[1] in geoms}
    missing = sorted(want - set(golden["cases"]))
    assert not missing, f"{len(missing)} cases of tests/golden_cases.py are not in {GOLDEN}: {missing[:20]}"
    narrow = [f for f in G.FAMILIES if f not in fams] + [g for g in G.GEOMS if g not in geoms]
    assert PARTIAL or not narrow, (f"{GOLDEN} records only the families {fams} and geometries {geoms} (missing "
                                   f"{narrow}): record the whole suite, or set JQS_GOLDEN_PARTIAL=1")


def test_repeatable_in_process(golden, results):
    """A second run of one geometry's cases (after every other case ran in this process) gives the same bytes."""
    fams = set(_families())
    recorded = sorted({G.case_parts(cid)[1] for cid in golden["cases"]
                       if G.case_parts(cid)[0] in fams and G.case_parts(cid)[1] in G.GEOMS})
    if not recorded:
        _skip("the golden file has no case of a kernel family available here")
    geom = "g32x2d128" if "g32x2d128" in recorded else recorded[0]
    again = G.run_all(G.PACKAGE, families=_families(), geoms=[geom], only=set(golden["cases"]))
    assert again, "no case ran"
    bad = [cid for cid in again if again[cid] != results[cid]]
    assert not bad, bad
