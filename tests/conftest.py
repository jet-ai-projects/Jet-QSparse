# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test-suite setup.

* TensorRT-LLM is BLOCKED: any ``import tensorrt_llm...`` raises, so every test proves the package runs without it
  (``tools/make_golden.py``, which runs the original kernels, is not a test).
* ``JQS_TEST_SHUFFLE=<seed>`` runs the collected tests in a random order (seeded), to catch order dependence: the
  modules in a random order, and the tests of each module in a random order, together (so a module-scoped fixture,
  e.g. ``tests/test_golden.py``'s results, is built once).
* The kernel tests kept identical to TensorRT-LLM (``tests/test_jqs_*.py``) assume its full stack. Their tests that
  need an optional part skip without it: FlashInfer (the ``fp8-prefill`` extra) for the FMHA prefill, the CuTe DSL
  decode (the ``cute`` extra on an SM100-family GPU) for the rank tests' CuTe decodes, and a Blackwell GPU for the
  rank and summary suites.
"""
import importlib.abc
import importlib.util
import os
import random
import sys

import pytest


class _BlockTensorRTLLM(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "tensorrt_llm" or name.startswith("tensorrt_llm."):
            raise ImportError(f"{name}: jet_qsparse must not import TensorRT-LLM (blocked by tests/conftest.py)")
        return None


sys.meta_path.insert(0, _BlockTensorRTLLM())

#: (module, test) of the mirrored tests that call the FMHA prefill (FlashInfer)
_FLASHINFER = {
    ("test_jqs_kernels.py", "test_prefill_fmha"), ("test_jqs_kernels.py", "test_prefill_fmha_groups"),
    ("test_jqs_kernels.py", "test_prefill_fmha_query_windows"),
    ("test_jqs_cute.py", "test_triton_readers_on_chunked_pool"),
}
def _cute() -> bool:
    try:
        from jet_qsparse.cute_decode import cute_decode_available

        return cute_decode_available()
    except Exception:  # noqa: BLE001 - not importable here: the CuTe decode is not available
        return False


def _guard_optional(items) -> None:
    flashinfer = importlib.util.find_spec("flashinfer") is not None
    cute = None
    for item in items:
        mod, name = item.path.name, getattr(item, "originalname", item.name)
        if not flashinfer and (mod, name) in _FLASHINFER:
            item.add_marker(pytest.mark.skip(reason="needs FlashInfer: pip install 'jet-qsparse[fp8-prefill]'"))
        params = getattr(getattr(item, "callspec", None), "params", {})
        if mod == "test_jqs_rank.py" and name.startswith("test_two_level_") and params.get("kernels") == "cute":
            cute = _cute() if cute is None else cute
            if not cute:
                item.add_marker(pytest.mark.skip(reason="needs the CuTe DSL decode: pip install 'jet-qsparse[cute]' "
                                                        "on an SM100-family GPU"))


def pytest_report_header(config):
    return [f"tensorrt_llm imports: blocked; shuffle seed: {os.environ.get('JQS_TEST_SHUFFLE', 'none')}"]


def pytest_collection_modifyitems(config, items):
    _guard_optional(items)
    seed = os.environ.get("JQS_TEST_SHUFFLE")
    if seed:
        rng = random.Random(int(seed))
        modules: dict = {}
        for item in items:
            modules.setdefault(item.path, []).append(item)
        order = list(modules)
        rng.shuffle(order)
        for path in order:
            rng.shuffle(modules[path])
        items[:] = [item for path in order for item in modules[path]]


@pytest.fixture(autouse=True, scope="session")
def _no_tensorrt_llm_loaded():
    yield
    leaked = sorted(k for k in sys.modules if k == "tensorrt_llm" or k.startswith("tensorrt_llm."))
    assert not leaked, leaked
