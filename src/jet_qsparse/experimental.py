# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Options of the kernels that are NOT part of the Jet-QSparse method.

They were the paper's ablations and experiments (``docs/method.md``, "Outside the method"); none serves a Table 1 row,
and the documented API (``jet_qsparse.api``) does not expose them. They stay in the kernels, unchanged, for
reproducing those ablations, and are reached through the low-level calls:

* two-level ranking (breaks rule 2 of the method: only a shortlist of the blocks is scored exactly):
  ``kernels.jqs_decode_attention(..., ranking="sub2" | "sub4" | "sub8" | "cen16", shortlist_factor=,
  shortlist_frac=, shortlist_min=, shortlist_omit=, shortlist_blocks=, tail_mass=)``; ``cen16`` needs the block
  summaries (``summary.jqs_summarize`` into ``pool.summ``);
* full-precision or two-term query: ``jqs_decode_attention(..., q_full=True)`` or ``(..., q_x2=True)``;
* Hadamard rotation and per-channel scales: ``transform.JQSLayerTransform(..., seed=, rotate_v=, s=)``. The store
  takes it as ``xform``; the decode takes the query through its ``apply_q`` and, with ``rotate_v``, the transform as
  ``inverse`` (the output is rotated back). The stable API (``api.store_kv`` / ``api.decode`` ``key_mean=``) accepts
  only a mean-only transform;
* MSE block scales: ``kernels.jqs_store_kv(..., scale_search="mse")``;
* a fixed per-tensor global scale: ``kernels.jqs_store_kv(..., gscale=float32 [2, KV])``;
* the FP8 prefill's convert mode: ``prefill_fp8.JQSPrefillArena(..., mode="convert")`` and ``jqs_fp8_convert``;
* block 0 only or a wider bf16 window: ``pool.bf16_sink`` / ``pool.bf16_window`` (sink_current: ``True`` / ``1``).
"""
import os

from . import transform as _transform
from .kernels import RANKINGS, jqs_pack_rows_x2
from .prefill_fp8 import jqs_fp8_convert
from .quant import MSE_CLIP_RATIOS
from .rank_kernels import jqs_rank_summaries
from .summary import SUMMARY_ROWS, jqs_summarize, summary_page_bytes
from .transform import JQSLayerTransform, hadamard_matrix


def load_layer_transform(path, model_layers, layer_idx, **kwargs) -> JQSLayerTransform:
    """``transform.load_layer_transform`` (same arguments) that reads the file again: the transform module caches each
    file by its path for the process, so a file rewritten at the same path would otherwise be served stale."""
    path = os.fspath(path)
    _transform._FILES.pop(path, None)
    return _transform.load_layer_transform(path, model_layers, layer_idx, **kwargs)


__all__ = [
    "MSE_CLIP_RATIOS", "RANKINGS", "SUMMARY_ROWS", "JQSLayerTransform", "hadamard_matrix", "jqs_fp8_convert",
    "jqs_pack_rows_x2", "jqs_rank_summaries", "jqs_summarize", "load_layer_transform", "summary_page_bytes",
]
