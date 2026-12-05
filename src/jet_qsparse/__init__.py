# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse kernels: an NVFP4 KV cache with sparse-PV decode attention (arXiv 2611.01022).

The documented API (``jet_qsparse.api``, re-exported here): ``new_pool``, ``attach_side_buffer``, ``store_kv``,
``decode`` with a ``Budget``, the prefills (``prefill_native``, ``prefill_fmha``, ``FP8Prefill``), the calibration-file
loaders and ``warmup``. The kernel modules underneath (``kernels``, ``select``, ``cute_decode``, ``bf16_blocks``,
``prefill_fp8``, ...) are the TensorRT-LLM backend's, unchanged apart from their imports; options outside the method
are in ``jet_qsparse.experimental``, the kernels' environment switches in ``jet_qsparse.debug``. Importing the
package imports nothing else until an API name is used.
"""

__version__ = "0.1.0"

_API = ("Budget", "FP8Prefill", "attach_side_buffer", "decode", "key_mean", "load_budget", "load_fp8_scales",
        "load_key_mean", "new_pool", "page_bytes", "prefill_fmha", "prefill_native", "resolve_kernels", "slot_bytes",
        "store_kv", "warmup")


def __getattr__(name):
    if name in _API:
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module 'jet_qsparse' has no attribute {name!r}")


__all__ = ["__version__", *_API]
