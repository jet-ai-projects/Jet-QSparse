# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The kernels' named scratch buffers (``_compat.Buffers``; host code, runs on the CPU with the device index and the
allocation stubbed): each CUDA device has its own buffers, one device keeps the best-fit / reserve rule of
TensorRT-LLM's ``memory_buffer_utils``, and ``clear`` keeps the reserved (graph-captured) buffers."""
import pytest
import torch

from jet_qsparse import _compat as C


@pytest.fixture
def device(monkeypatch):
    """The current device index (settable); allocations on the CPU."""
    cur = [0]
    monkeypatch.setattr(C, "_cuda_index", lambda: cur[0])
    monkeypatch.setattr(C, "_alloc", lambda size, index: torch.empty((size,), dtype=torch.uint8))
    return cur


def _ptr(b, n, name="x", reserve=False):
    return b.get_buffer([n], torch.float32, name, reserve).data_ptr()


def test_each_device_has_its_own_buffers(device):
    b = C.Buffers()
    p0 = _ptr(b, 64)
    assert _ptr(b, 16) == p0  # a smaller request reuses the buffer
    device[0] = 1
    p1 = _ptr(b, 64)
    assert p1 != p0 and _ptr(b, 16) == p1
    device[0] = 0
    assert _ptr(b, 64) == p0
    assert sorted(b.buffers) == [(0, "x"), (1, "x")]


def test_best_fit_reserve_and_clear(device):
    b = C.Buffers()
    small = b.get_buffer([16], torch.float32, "x", False)  # views held: their storage stays alive
    big = b.get_buffer([64], torch.float32, "x", True)  # a capture's request: the small one dropped, this reserved
    assert big.data_ptr() != small.data_ptr() and _ptr(b, 16) == big.data_ptr()
    bigger = b.get_buffer([128], torch.float32, "x", False)  # too large for the reserved one: a new one next to it
    assert bigger.data_ptr() != big.data_ptr() and _ptr(b, 16) == big.data_ptr()
    assert _ptr(b, 100) == bigger.data_ptr()
    view = b.get_buffer([4], torch.float32, "y", False)
    b.clear()  # drops the unreserved buffers, keeps the reserved one (baked into a captured graph)
    assert [len(v) for v in b.buffers.values()] == [1] and _ptr(b, 16) == big.data_ptr()
    assert view.numel() == 4 and small.numel() == 16  # outstanding views keep their storage
