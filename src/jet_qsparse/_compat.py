# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stand-ins for the five TensorRT-LLM symbols the kernel modules use inside TensorRT-LLM.

The kernel modules are kept identical to the TensorRT-LLM backend except that their TensorRT-LLM imports point here
(``tools/sync_from_trtllm.py``):

* ``get_memory_buffers``: named scratch buffers reused across calls, so that kernels launched inside a CUDA graph see
  the addresses they were captured with (the same best-fit / reserve rule as TensorRT-LLM's ``memory_buffer_utils``,
  without its shared memory pool), kept per CUDA device (the kernels launch on the current one). They are shared by
  every call of the process: calls on several streams must be ordered (``docs/integration.md``);
* ``logger``: the ``info`` / ``warning`` / ``error`` / ``*_once`` calls, on the ``jet_qsparse`` Python logger;
* ``DataRole``: the KV-manager role type, a ``str`` (only the experimental block summaries name a role);
* ``SparseParams`` / ``SparseMetadataParams``: the empty base classes of the sparse-attention parameter objects.
"""
import logging
import math
from typing import Optional

import torch


class _Block:
    __slots__ = ("buffer", "reserved")

    def __init__(self, buffer: torch.Tensor, reserved: bool):
        self.buffer, self.reserved = buffer, reserved


def _cuda_index() -> int:
    """The current CUDA device: Triton and the CuTe DSL launch there, so the scratch of a call is that device's."""
    return torch.cuda.current_device()


def _alloc(size: int, index: int) -> torch.Tensor:
    return torch.empty((size,), dtype=torch.uint8, device=torch.device("cuda", index))


class Buffers:
    """Named, reusable uint8 buffers of each CUDA device. A request takes the smallest existing buffer of that name on
    the current device that is large enough (a reserved one first); otherwise the name's unreserved buffers there are
    dropped and a new one is allocated. Contents are uninitialised."""

    def __init__(self):
        self.buffers: dict[tuple, list[_Block]] = {}  # (device index, name) -> blocks

    def get_buffer(self, tensor_shape, dtype: torch.dtype, buffer_name: str, reserve_buffer: bool) -> torch.Tensor:
        size = math.prod(int(s) for s in tensor_shape) * dtype.itemsize
        dev = _cuda_index()
        key = (dev, buffer_name)
        blocks = self.buffers.get(key, [])
        best: Optional[_Block] = None
        for b in blocks:
            if b.buffer.numel() < size:
                continue
            if best is None or b.buffer.numel() < best.buffer.numel():
                if best is not None and best.reserved and not b.reserved:
                    continue
                best = b
        if best is None:
            for b in list(blocks):
                if not b.reserved:
                    blocks.remove(b)
            best = _Block(_alloc(size, dev), reserve_buffer)
            self.buffers.setdefault(key, []).append(best)
        elif reserve_buffer:
            best.reserved = True
        return best.buffer[:size].view(dtype).view(list(tensor_shape))

    def clear(self) -> None:
        """Drop every unreserved buffer (e.g. between independent workloads), as TensorRT-LLM's
        ``clear_memory_buffers`` does: a reserved buffer is baked into a captured CUDA graph and stays. Outstanding
        views keep their storage alive."""
        for key in list(self.buffers):
            kept = [b for b in self.buffers[key] if b.reserved]
            if kept:
                self.buffers[key] = kept
            else:
                del self.buffers[key]


_BUFFERS = Buffers()


def get_memory_buffers() -> Buffers:
    return _BUFFERS


class _Logger:
    def __init__(self):
        self._log = logging.getLogger("jet_qsparse")
        self._once: set = set()

    def _one(self, level: int, msg: str, key) -> None:
        k = msg if key is None else key
        if k not in self._once:
            self._once.add(k)
            self._log.log(level, msg)

    def debug(self, msg, *args, **kwargs):
        self._log.debug(msg)

    def info(self, msg, *args, **kwargs):
        self._log.info(msg)

    def warning(self, msg, *args, **kwargs):
        self._log.warning(msg)

    def error(self, msg, *args, **kwargs):
        self._log.error(msg)

    def info_once(self, msg, key=None):
        self._one(logging.INFO, msg, key)

    def warning_once(self, msg, key=None):
        self._one(logging.WARNING, msg, key)


logger = _Logger()

DataRole = str


class SparseParams:
    """Base of the lowered sparse-attention parameters (``params.JQSparseParams``)."""

    algorithm: str


class SparseMetadataParams:
    """Base of the per-step sparse-attention metadata parameters (``params.JQSparseMetadataParams``)."""
