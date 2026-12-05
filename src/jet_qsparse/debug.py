# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Environment switches the kernel modules read: at import time, except ``JQS_FP8_SUMMARY_EVERY``, read when an FP8
prefill arena is built. They are A/B and diagnostic knobs, not part of the API: the defaults are the kernels the paper
measured, and every alternative they select gives the same bytes (only the launch structure or the speed changes)
except where noted."""
import os

#: name -> (default, what the non-default value does)
SWITCHES = {
    "JQS_FUSED_PACK": ("1", "0: a two-level-ranking CuTe step (experimental) packs the query twice, once per layout, "
                            "instead of once for both (same bytes)"),
    "JQS_PACK_STORE_FUSED": ("1", "0: a pure decode step stores the new K / V and packs the query in two launches "
                                  "instead of one (same bytes)"),
    "JQS_SCAN_TABLE": ("0", "1: the scan's split count from a per-shape table instead of the served rule (same "
                            "statistics; slower on mixed-length batches)"),
    "JQS_SELECT_BITS": ("1", "0: the earlier selection kernels (same block lists; slower)"),
    "JQS_TOPN_GATE": ("1", "0: the fixed / proportional budget's rewritten top-N kernel at every batch size, "
                           "ungated (same block lists)"),
    "JQS_FP8_SUMMARY_EVERY": ("120", "seconds between the summary lines of an FP8 prefill arena that an engine drives "
                                     "(its scheduler hooks call maybe_report; 0: only at exit), read when the arena is "
                                     "built; FP8Prefill prints its summary only at exit. The summary synchronises the "
                                     "device"),
}


def settings() -> dict:
    """``{switch: (value in this process's environment or None, default)}``. The kernel modules read them once, when
    they are imported (``JQS_FP8_SUMMARY_EVERY``: when an FP8 prefill arena is built)."""
    return {k: (os.environ.get(k), d) for k, (d, _) in SWITCHES.items()}


__all__ = ["SWITCHES", "settings"]
