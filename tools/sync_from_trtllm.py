# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep the package's kernel modules in sync with the Jet-QSparse backend of a TensorRT-LLM tree.

The kernel modules of ``src/jet_qsparse`` are the files of
``tensorrt_llm/_torch/attention/backends/sparse/jqsparse/`` with one fixed transformation and nothing else:

* the four TensorRT-LLM imports of the kernel layer point at ``jet_qsparse._compat`` (a scratch-buffer cache, a
  logger, the KV-manager role type, and the two empty base classes of the sparse-attention configs);
* ``reference.read_sequence``'s helper ``_gather_rows`` is defined in ``reference.py`` (a release snapshot keeps it in
  the engine glue, ``module.py``, and imports it from there: it is moved);
* in docstrings, the design-note path points at this package's ``docs/method.md`` and the calibration command is
  ``python -m jet_qsparse.calibrate``.

The kernel tests (``tests/test_jqs_*.py``) are the backend's unit tests with the module path renamed.

Run it against the ``trt-integrate`` branch of jet-ai-projects/TensorRT-Jet-QSParse, the source of the package's
kernel modules and kernel tests: an upstream tree (the backend's ``README.md``, the helper in ``reference.py``, the
KV-manager role type imported from the package root). The layout of a release snapshot (``doc/JetQSparse.md``, the
helper in ``module.py``), such as the paper's pinned engine on the fork's ``main`` branch, is accepted too, but
``--check`` against it reports differences: its kernel modules carry the same code with different comments and
docstrings, and its kernel tests differ from the ``trt-integrate`` ones.

    python tools/sync_from_trtllm.py <tensorrt_llm checkout> --write   # regenerate src/jet_qsparse/<kernel modules>
    python tools/sync_from_trtllm.py <tensorrt_llm checkout> --check   # exit 1 (and print a diff) if anything differs
"""
import argparse
import ast
import difflib
import re
import sys
from pathlib import Path

BACKEND = "tensorrt_llm/_torch/attention/backends/sparse/jqsparse"
TESTS = "tests/unittest/_torch/attention/sparse/jqsparse"
TEST_FILES = ["test_jqs_cute.py", "test_jqs_fidelity.py", "test_jqs_fused.py", "test_jqs_kernels.py",
              "test_jqs_rank.py", "test_jqs_summary.py"]
KERNEL_FILES = ["params.py", "quant.py", "transform.py", "select.py", "kernels.py", "bf16_blocks.py",
                "cute_dsl_compat.py", "cute_kernel.py", "cute_decode.py", "prefill_fp8.py", "reference.py",
                "calibrate.py", "summary.py", "rank_kernels.py"]
IMPORTS = {
    "from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers": "from ._compat import get_memory_buffers",
    "from tensorrt_llm.logger import logger": "from ._compat import logger",
    "from tensorrt_llm.runtime.kv_cache_manager_v2._config import DataRole": "from ._compat import DataRole",
    "from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole": "from ._compat import DataRole",
    "from ..params import SparseMetadataParams, SparseParams":
        "from ._compat import SparseMetadataParams, SparseParams",
}
# docstring text: the design note (doc/JetQSparse.md of a release snapshot, the backend's README.md of an upstream
# tree) and the calibration command
DOCS = {"design: doc/JetQSparse.md": "design: docs/method.md", "``doc/JetQSparse.md``": "``docs/method.md``",
        "design: README.md": "design: docs/method.md", "``README.md``": "``docs/method.md``",
        "python -m tensorrt_llm._torch.attention.backends.sparse.jqsparse.calibrate":
            "python -m jet_qsparse.calibrate"}
GATHER_NOTE = "\n\n# Packed pool rows of one request (``read_sequence``'s helper).\n"
GATHER_STUB = "pass  # _gather_rows: defined below"


def transform(src_dir: Path) -> dict:
    """{file name: package text} for every kernel module."""
    out = {}
    for name in KERNEL_FILES:
        s = (src_dir / name).read_text()
        for old, new in {**IMPORTS, **DOCS}.items():
            s = s.replace(old, new)
        if name == "reference.py":
            s, n = re.subn(r"^(\s*)from \.module import _gather_rows\s*$", rf"\1{GATHER_STUB}", s, flags=re.M)
            if n == 1:  # release layout: move the helper out of the engine glue
                module = (src_dir / "module.py").read_text()
                fn = next(f for f in ast.parse(module).body
                          if isinstance(f, ast.FunctionDef) and f.name == "_gather_rows")
                s = s.rstrip("\n") + GATHER_NOTE + "\n".join(module.splitlines()[fn.lineno - 1:fn.end_lineno]) + "\n"
            elif GATHER_STUB not in s or GATHER_NOTE + "def _gather_rows(" not in s:
                raise SystemExit("reference.py: neither layout (a lazy import of module._gather_rows, or the helper "
                                 "defined after the references)")
        left = [ln for ln in s.splitlines() if re.match(r"\s*(from|import)\s+tensorrt_llm\b", ln) or
                re.match(r"\s*from \.\.", ln)]
        if left:
            raise SystemExit(f"{name}: imports still leave the package: {left}")
        out[name] = s
    return out


def transform_tests(test_dir: Path) -> dict:
    """{test file name: package text}: the backend's kernel tests importing ``jet_qsparse``."""
    out = {}
    for name in TEST_FILES:
        s = (test_dir / name).read_text().replace("tensorrt_llm._torch.attention.backends.sparse.jqsparse",
                                                  "jet_qsparse")
        if "tensorrt_llm" in s:
            raise SystemExit(f"{name}: still refers to tensorrt_llm")
        out[name] = s
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trtllm", type=Path, help="root of a TensorRT-LLM checkout with the Jet-QSparse backend")
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--pkg", type=Path, default=root / "src" / "jet_qsparse")
    ap.add_argument("--tests", type=Path, default=root / "tests")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sets = [(a.pkg, transform(a.trtllm / BACKEND), "kernel modules"),
            (a.tests, transform_tests(a.trtllm / TESTS), "kernel test files")]
    bad = 0
    for dest, new, what in sets:
        if a.write:
            dest.mkdir(parents=True, exist_ok=True)
            for name, text in new.items():
                (dest / name).write_text(text)
            print(f"wrote {len(new)} {what} to {dest}")
            continue
        n_bad = 0
        for name, text in new.items():
            f = dest / name
            cur = f.read_text() if f.is_file() else ""
            if cur != text:
                n_bad += 1
                sys.stdout.writelines(difflib.unified_diff(cur.splitlines(True), text.splitlines(True),
                                                           f"package/{name}", f"trtllm/{name}"))
        print(f"{len(new) - n_bad}/{len(new)} {what} in sync" + ("" if not n_bad else f"; {n_bad} differ"))
        bad += n_bad
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
