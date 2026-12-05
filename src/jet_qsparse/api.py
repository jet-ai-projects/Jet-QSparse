# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The documented API: what an engine calls per attention layer and step to serve Jet-QSparse's final recipe.

Every function is a thin wrapper that makes the kernel call the TensorRT-LLM integration makes, with the same
arguments; the kernel modules themselves are unchanged. ``docs/integration.md`` describes the engine contract (pool
layout, per-step tables, request slots, CUDA graphs); ``docs/format.md`` the bytes of a page.

The wrappers check what the host knows (shapes, dtypes, strides, devices, host lists) and raise before any launch; the
values of the device tables (slot ids, rows, positions, lengths) are not checked, as that would synchronise the device
(``docs/integration.md``, "Per-step tables"). Every call of a process shares one set of named decode scratch buffers
(baked into captured graphs), the FMHA workspace and the FP8 arena's page allocator: issue the calls on one CUDA stream
(or order the streams), one CUDA device per process (``docs/integration.md``, "Streams and devices").

One layer, one step::

    pool = new_pool(num_slots, kv, d)                     # the layer's NVFP4 pages (an engine may pass its own memory)
    attach_side_buffer(pool, max_requests)                # block 0 + the current block in bf16 (sink + current)
    mean = load_key_mean(path, attn_layers, layer, head_dim=d, num_kv_heads=kv)
    budget = Budget.fixed(64)                             # or Budget.dense(), Budget.fraction(f), load_budget(...)
    store_kv(pool, k, v, block_table, req_idx, positions, key_mean=mean, side=(slots, kv_lens_per_row))
    decode(q, pool, block_table, req_idx, kv_lens, budget=budget, sm_scale=d ** -0.5, output=out,
           side_slots=slots, key_mean=mean)
"""
import contextlib
import importlib.util
import numbers
import operator
import os
import types
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import torch

from . import kernels as _K
from . import prefill_fp8 as _P
from . import quant as _Q
from . import transform as _T
from .bf16_blocks import side_buffer_shape
from .params import JQS_BLOCK, jqs_row_bytes

__all__ = [
    "Budget", "FP8Prefill", "attach_side_buffer", "decode", "key_mean", "load_budget", "load_fp8_scales",
    "load_key_mean", "new_pool", "page_bytes", "prefill_fmha", "prefill_native", "resolve_kernels", "slot_bytes",
    "store_kv", "warmup",
]

#: head dims: the Triton kernels need a power of two (``tl.arange`` over D, D / 2, D / 16), the CuTe kernels 128 or 256
#: (the scan's pipeline depth); 128 and 256 are the tested ones
_TRITON_HEAD_DIMS = (64, 128, 256, 512)
_CUTE_HEAD_DIMS = (128, 256)
_FLOATS = (torch.bfloat16, torch.float16, torch.float32)
_INDEX = (torch.int64, torch.int32)


# ------------------------------------------------------------------------------------------------------ checks --
def _need(ok: bool, what: str, msg) -> None:
    """Raise ``ValueError("what: msg")`` unless ``ok``; ``msg`` is a string or a callable that formats it (the checks
    run on every call, so a message that formats tensors is built only on failure)."""
    if not ok:
        raise ValueError(f"{what}: {msg() if callable(msg) else msg}")


def _about(t) -> str:
    if not isinstance(t, torch.Tensor):
        return type(t).__name__
    return f"{str(t.dtype).replace('torch.', '')} {list(t.shape)} (strides {list(t.stride())}) on {t.device}"


def _rows(x, name: str, dev: torch.device, shape: tuple, what: str) -> None:
    """``x``: a bf16 / f16 / f32 tensor of ``shape`` (``None``: any extent) on ``dev``, unit stride over the last
    axis."""
    ok = (isinstance(x, torch.Tensor) and x.dtype in _FLOATS and x.device == dev and x.dim() == len(shape)
          and all(s is None or x.shape[i] == s for i, s in enumerate(shape)) and x.stride(-1) == 1)
    if not ok:
        want = ", ".join("*" if s is None else str(s) for s in shape)
        raise ValueError(f"{what}: {name} must be a bf16 / f16 / f32 [{want}] tensor on {dev} with a unit stride over "
                         f"the head dim, got {_about(x)}")


def _ints(t, name: str, dev: torch.device, n: Optional[int], what: str, dtypes=(torch.int32,),
          at_least: bool = False) -> None:
    """``t``: a contiguous 1-D tensor of ``dtypes`` on ``dev`` with ``n`` entries (``at_least``: n or more)."""
    ok = (isinstance(t, torch.Tensor) and t.dim() == 1 and t.dtype in dtypes and t.is_contiguous()
          and t.device == dev)
    if not ok:
        kinds = " / ".join(str(d).replace("torch.", "") for d in dtypes)
        raise ValueError(f"{what}: {name} must be a contiguous 1-D {kinds} tensor on {dev}, got {_about(t)}")
    if n is not None and not (t.shape[0] >= n if at_least else t.shape[0] == n):
        raise ValueError(f"{what}: {name} has {t.shape[0]} entries, {'at least ' if at_least else ''}{n} expected")


def _table(block_table, dev: torch.device, what: str) -> None:
    ok = (isinstance(block_table, torch.Tensor) and block_table.dtype == torch.int32 and block_table.dim() == 2
          and block_table.device == dev and (block_table.shape[1] <= 1 or block_table.stride(1) == 1))
    if not ok:
        raise ValueError(f"{what}: block_table must be an int32 [rows, width] tensor on {dev} with a unit stride over "
                         f"the width, got {_about(block_table)}")


def _side_slots(pool, slots, block_table, what: str) -> None:
    _need(getattr(pool, "bf16", None) is not None, what, "side slots need the pool's bf16 side buffer "
                                                         "(attach_side_buffer)")
    _ints(slots, "the side slots", pool.u8.device, block_table.shape[0], what, at_least=True)


def _check_mean(key_mean, pool, what: str) -> None:
    if key_mean is not None:
        _need((key_mean.kv, key_mean.d) == (pool.num_kv_heads, pool.head_dim) and key_mean.mu.device == pool.u8.device,
              what, lambda: f"key_mean is for {key_mean.kv} KV heads x head dim {key_mean.d} on {key_mean.mu.device}, "
                            f"the pool has {pool.num_kv_heads} x {pool.head_dim} on {pool.u8.device}")


def _check_kv(k, v, pool, what: str, rows: Optional[int] = None) -> None:
    shape = (rows, pool.num_kv_heads, pool.head_dim)
    _rows(k, "k", pool.u8.device, shape, what)
    _rows(v, "v", pool.u8.device, shape, what)
    _need(k.shape == v.shape, what, lambda: f"k {list(k.shape)} and v {list(v.shape)} differ")


def _check_qo(q, output, pool, what: str) -> None:
    dev = pool.u8.device
    _rows(q, "q", dev, (None, None, pool.head_dim), what)
    _need(q.shape[1] >= 1 and q.shape[1] % pool.num_kv_heads == 0, what,
          lambda: f"q has {q.shape[1]} heads, not a multiple of the pool's {pool.num_kv_heads} KV heads")
    _rows(output, "output", dev, tuple(q.shape), what)


def _check_store(pool, k, v, block_table, req_idx, positions, side, key_mean, what: str) -> None:
    dev = pool.u8.device
    _check_kv(k, v, pool, what)
    n = k.shape[0]
    _table(block_table, dev, what)
    _ints(req_idx, "req_idx", dev, n, what)
    _ints(positions, "positions", dev, n, what, dtypes=_INDEX)
    if side is not None:
        _need(isinstance(side, (tuple, list)) and len(side) == 2, what, "side must be (slots, kv_lens)")
        _side_slots(pool, side[0], block_table, what)
        _ints(side[1], "the side kv_lens", dev, n, what)
    _check_mean(key_mean, pool, what)


def _on(dev: torch.device):
    """The kernels launch on the current CUDA device: the pool's, for the call (a no-op on a one-device process)."""
    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()


def _require_flashinfer(what: str) -> None:
    if importlib.util.find_spec("flashinfer") is None:
        raise ImportError(f"{what} needs FlashInfer: pip install 'jet-qsparse[fp8-prefill]'")


_CUTE_IMPORT: Optional[str] = None
_CUTE_DEVICE: Optional[torch.device] = None


def _cute_import_error() -> str:
    """Why the CuTe DSL does not import ('' when it does; cached)."""
    global _CUTE_IMPORT
    if _CUTE_IMPORT is None:
        try:
            if importlib.util.find_spec("cutlass") is None:
                _CUTE_IMPORT = "nvidia-cutlass-dsl is not installed (pip install 'jet-qsparse[cute]')"
            else:
                import cutlass.cute  # noqa: F401

                _CUTE_IMPORT = ""
        except Exception as e:  # noqa: BLE001 - any import failure means "not available"
            _CUTE_IMPORT = f"the CuTe DSL does not import ({type(e).__name__}: {e})"
    return _CUTE_IMPORT


def _cute_unavailable(device) -> str:
    """Why the CuTe kernels cannot serve ``device`` (None: the current CUDA device); '' when they can."""
    if device is not None and torch.device(device).type != "cuda":
        return f"{device} is not a CUDA device"
    if not torch.cuda.is_available():
        return "no CUDA device"
    major, minor = torch.cuda.get_device_capability(device)
    if major != 10:
        return f"the GPU is sm_{major}{minor}, not of the SM100 family"
    return _cute_import_error()


def _check_cute_device(pool) -> None:
    """The CuTe kernels are compiled for the device of their first call (a process-wide cache): one device."""
    global _CUTE_DEVICE
    if pool.kernels != "cute":
        return
    dev = pool.u8.device
    if _CUTE_DEVICE is None:
        _CUTE_DEVICE = dev
    elif dev != _CUTE_DEVICE:
        raise RuntimeError(f"the CuTe kernels serve one CUDA device per process (compiled for {_CUTE_DEVICE}), this "
                           f"pool is on {dev}: use one process per GPU, or kernels='triton' for this pool")


# ------------------------------------------------------------------------------------------------------------ pool --
def page_bytes(num_kv_heads: int, head_dim: int) -> int:
    """Bytes of one 128-token page of one layer (K or V): ``num_kv_heads x 128`` packed rows."""
    return int(num_kv_heads) * JQS_BLOCK * jqs_row_bytes(head_dim)


def slot_bytes(num_kv_heads: int, head_dim: int) -> int:
    """Bytes of one pool slot: the K page, then the V page."""
    return 2 * page_bytes(num_kv_heads, head_dim)


def _check_head_dim(head_dim: int, kernels: str) -> int:
    d = int(head_dim)
    if d not in _TRITON_HEAD_DIMS:
        raise ValueError(f"head_dim {d} is not supported: the kernels take a power of two in [64, 512] (tested: 128 "
                         "and 256)")
    if kernels == "cute" and d not in _CUTE_HEAD_DIMS:
        raise ValueError(f"head_dim {d}: the CuTe kernels take head dim 128 or 256 (kernels='triton' for this one)")
    return d


def resolve_kernels(kernels: str, head_dim: int, device=None) -> str:
    """``"triton"`` or ``"cute"`` for a pool of ``head_dim`` on ``device`` (None: the current CUDA device). ``"auto"``
    is the final recipe's choice: the CuTe kernels wherever they run (an SM100-family GPU, the CuTe DSL installed, head
    dim 128 or 256), the Triton kernels elsewhere. Head dims: Triton takes a power of two in [64, 512], CuTe 128 or 256;
    128 and 256 are tested."""
    if kernels not in ("auto", "triton", "cute"):
        raise ValueError(f"kernels must be 'auto', 'triton' or 'cute', got {kernels!r}")
    d = _check_head_dim(head_dim, kernels)
    if kernels == "triton" or d not in _CUTE_HEAD_DIMS:
        return "triton"
    why = _cute_unavailable(device)
    if kernels == "cute":
        if why:
            raise RuntimeError(f"the CuTe kernels need an SM100-family GPU and nvidia-cutlass-dsl: {why}")
        return "cute"
    return "triton" if why else "cute"


def new_pool(num_slots: int, num_kv_heads: int, head_dim: int, *, kernels: str = "auto", device="cuda",
             memory: Optional[torch.Tensor] = None) -> "_K.JQSPool":
    """One attention layer's pool of ``num_slots`` slots of 128 tokens (``docs/format.md``) on a Blackwell GPU.
    ``memory``: an existing contiguous uint8 ``[num_slots, slot_bytes]`` CUDA tensor at a 16-byte aligned address to
    use (an engine's KV-cache memory; its device is the pool's); else it is allocated on ``device`` (zeroed). The K
    block scales are laid out for the kernel family the pool is served by, so a pool is either Triton- or
    CuTe-served."""
    num_slots, num_kv_heads = int(num_slots), int(num_kv_heads)
    if num_slots < 1 or num_kv_heads < 1:
        raise ValueError(f"a pool needs num_slots >= 1 and num_kv_heads >= 1, got {num_slots} and {num_kv_heads}")
    if kernels not in ("auto", "triton", "cute"):
        raise ValueError(f"kernels must be 'auto', 'triton' or 'cute', got {kernels!r}")
    d = _check_head_dim(head_dim, kernels)
    sb = slot_bytes(num_kv_heads, d)
    if memory is not None:
        if (not isinstance(memory, torch.Tensor) or memory.dtype != torch.uint8
                or tuple(memory.shape) != (num_slots, sb) or not memory.is_contiguous()):
            raise ValueError(f"pool memory must be a contiguous uint8 [{num_slots}, {sb}] tensor, got {_about(memory)}")
        if memory.data_ptr() % 16:
            raise ValueError(f"pool memory must start at a 16-byte aligned address (the CuTe kernels' TMA descriptors "
                             f"need it), got one at {memory.data_ptr() % 16} bytes past it")
        dev = memory.device
    else:
        dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"a pool lives on a CUDA device, got {dev}")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(dev)
    if major < 10:
        raise RuntimeError(f"the Jet-QSparse kernels need a Blackwell GPU (they convert E2M1 with "
                           f"cvt.rn.f16x2.e2m1x2); {dev} is sm_{major}{minor}")
    fam = resolve_kernels(kernels, d, dev)
    u8 = memory if memory is not None else torch.zeros((num_slots, sb), dtype=torch.uint8, device=dev)
    return _K.JQSPool(u8, u8.view(torch.float32), sb, num_kv_heads, d, kernels=fam)


def attach_side_buffer(pool, num_request_slots: int) -> torch.Tensor:
    """Give the pool its bf16 side buffer for block 0 and the current block of each request (``sink_current``):
    bf16 ``[num_request_slots, 2, 2, KV, 128, D]``. A request owns one slot index in ``[0, num_request_slots)`` from
    its first context chunk until its KV cache is freed (the engine's request-slot mapping)."""
    pool.bf16 = torch.zeros(side_buffer_shape(num_request_slots, pool.num_kv_heads, pool.head_dim),
                            dtype=torch.bfloat16, device=pool.u8.device)
    pool.bf16_sink, pool.bf16_window = True, 1
    return pool.bf16


# --------------------------------------------------------------------------------------------- calibration files --
def key_mean(mu: torch.Tensor, device="cuda") -> "_T.JQSLayerTransform":
    """A layer's key mean from a float ``[KV, D]`` tensor: the cache stores ``k - mu`` (scores are unchanged: ``q . mu``
    is the same for every key of a query)."""
    mu = torch.as_tensor(mu, dtype=torch.float32)
    return _T.JQSLayerTransform(head_dim=mu.shape[1], num_kv_heads=mu.shape[0], device=device, mu=mu)


def load_key_mean(path: Union[str, os.PathLike], attn_layers: Sequence[int], layer_idx: int, *, head_dim: int,
                  num_kv_heads: int, device="cuda") -> "_T.JQSLayerTransform":
    """The key mean of attention layer ``layer_idx`` from a key-mean file (``mean_sel.pt``, ``docs/format.md``).
    ``attn_layers``: the model's attention-layer indices (the file must be for this model). The layer's entry needs
    ``mu``; ``s`` and ``hadamard_seed`` must be None and ``rotate_v`` False (entries that set them, or carry
    ``k_amax`` / ``v_amax``, describe other transforms: ``jet_qsparse.experimental``). The file is read again on
    every call (a file rewritten at the same path is not served stale)."""
    path = os.fspath(path)
    layers = [int(x) for x in attn_layers]
    if int(layer_idx) not in layers:
        raise ValueError(f"layer {layer_idx} is not among the attention layers {layers}")
    _T._FILES.pop(path, None)  # the transform module caches files by path for the process
    xf = _T.load_layer_transform(path, layers, layer_idx, head_dim=head_dim, num_kv_heads=num_kv_heads,
                                 device=device)
    if xf.mu is None:
        raise ValueError(f"{path}: layer {layer_idx} has no key mean 'mu'")
    rot = _T.layer_entry(path, layers, layer_idx)[1].get("rotate_v", False)
    if isinstance(rot, torch.Tensor):
        rot = bool(rot.item())
    if not xf.mean_only or rot or xf.k_amax is not None or xf.v_amax is not None:
        raise ValueError(f"{path}: layer {layer_idx} is not a key-mean entry ({xf.describe()}, rotate_v={rot!r}, "
                         f"amax={'yes' if xf.k_amax is not None or xf.v_amax is not None else 'no'}): not a key-mean "
                         "file (see jet_qsparse.experimental for the other transforms)")
    return xf


def load_fp8_scales(path: Optional[str], attn_layers: Sequence[int]) -> Dict[int, Tuple[float, float, float]]:
    """``{layer: (s_q, s_k, s_v)}`` from an FP8 prefill-scale file (powers of two), or unit scales for ``None``."""
    return _P.load_fp8_scales(path, attn_layers)


# ------------------------------------------------------------------------------------------------------- budgets --
def _check_budget_values(tau: torch.Tensor, cap: torch.Tensor, what: str) -> None:
    """``tau`` in [0, 1), ``cap_tok`` in (0, 1], finite, non-empty (reads the values: skipped inside a capture)."""
    if tau.numel() == 0:
        raise ValueError(f"{what}: the budget table is empty")
    if tau.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    t, c = tau.float(), cap.float()
    if not bool((torch.isfinite(t) & (t >= 0) & (t < 1)).all()):
        raise ValueError(f"{what}: tau must be finite and in [0, 1) (min {float(t.min())}, max {float(t.max())})")
    if not bool((torch.isfinite(c) & (c > 0) & (c <= 1)).all()):
        raise ValueError(f"{what}: cap_tok must be finite and in (0, 1] (min {float(c.min())}, max {float(c.max())})")


@dataclass(frozen=True)
class Budget:
    """How many 128-token blocks the decode attends per (request, KV head); the current block is always kept.

    * ``Budget.dense()``: every block (the "dense NVFP4 decode");
    * ``Budget.fixed(n)``: exactly ``min(n, live blocks)``, the top ``n`` by the GQA group's maximum block mass;
    * ``Budget.fraction(f, min_blocks)``: ``min(max(min_blocks, ceil(f x live)), live)``, ranked the same way;
    * ``Budget.table(tau, cap_tok)``: per query head the blocks outside its omitted-mass tail ``tau``, at most
      ``ceil(cap_tok x length / 128)`` of them, united over the group -- ``load_budget`` builds it from a budget table
      and ``rho``. Both thresholds are bisected on a ``2^-select_iters`` grid (``docs/method.md`` 1.4): the cap keeps
      AT MOST that many blocks per head (fewer when masses within ``2^-select_iters`` of each other straddle its
      threshold; an exact tie drops the whole tied group), a block with less than ``2^-select_iters`` of a head's mass
      is never picked, so ``tau = 0`` is not the dense decode (``Budget.dense()``).
    """

    kind: str
    blocks: int = 0
    frac: float = 0.0
    min_blocks: int = 0
    tau: Optional[torch.Tensor] = None
    cap_tok: Optional[torch.Tensor] = None
    select_iters: int = 16

    @classmethod
    def dense(cls) -> "Budget":
        return cls("dense")

    @classmethod
    def fixed(cls, n: int) -> "Budget":
        if n < 1:
            raise ValueError("a fixed budget needs n >= 1 blocks")
        return cls("fixed", blocks=int(n))

    @classmethod
    def fraction(cls, f: float, min_blocks: int = 0) -> "Budget":
        if not 0.0 < f <= 1.0:
            raise ValueError("the block fraction must be in (0, 1]")
        return cls("fraction", frac=float(f), min_blocks=int(min_blocks))

    @classmethod
    def table(cls, tau: torch.Tensor, cap_tok: torch.Tensor, select_iters: int = 16) -> "Budget":
        """Per-query-head ``tau`` in [0, 1) and ``cap_tok`` in (0, 1] (float32 ``[H]`` on the pool's device) of one
        layer, finite (checked here: a device sync, outside any capture)."""
        if tau.shape != cap_tok.shape or tau.dim() != 1:
            raise ValueError("tau and cap_tok must be [num query heads] tensors of one layer")
        _check_budget_values(tau, cap_tok, "Budget.table")
        return cls("table", tau=tau.float().contiguous(), cap_tok=cap_tok.float().contiguous(),
                   select_iters=int(select_iters))

    def kernel_kwargs(self, num_heads: int, device) -> dict:
        """The decode kernel's budget arguments (as the TensorRT-LLM integration passes them)."""
        if self.kind == "table":
            if self.tau.shape[0] != num_heads:
                raise ValueError(f"the budget is for {self.tau.shape[0]} query heads, the layer has {num_heads}")
            return dict(sparse=True, tau=self.tau, cap_tok=self.cap_tok, select_iters=self.select_iters)
        kw = dict(sparse=self.kind != "dense", tau=torch.zeros(num_heads, dtype=torch.float32, device=device),
                  cap_tok=torch.ones(num_heads, dtype=torch.float32, device=device), select_iters=self.select_iters)
        if self.kind == "fixed":
            kw["union_blocks"] = self.blocks
        elif self.kind == "fraction":
            kw.update(union_frac=self.frac, union_min=self.min_blocks)
        return kw


def load_budget(path_or_table: Union[str, os.PathLike, Tuple[torch.Tensor, torch.Tensor]], rho: Optional[float],
                layer_ordinal: int, device="cuda", *, attn_layers: Optional[Sequence[int]] = None) -> Budget:
    """The ``Budget.table`` of one attention layer from a budget table (``budget.json``: ``tau`` and ``cap_tok``,
    ``[attention layers, query heads]``, rows in ascending attention-layer order; ``docs/format.md``) and the retained
    mass ``rho``. The table's ``tau0`` (read as float32) is mapped by ``tau = 1 - (1 - tau0) ** s`` with ``s`` solved
    over the WHOLE table so that ``mean(tau) = 1 - rho`` -- a table-wide mean, not a per-head guarantee (``rho=None``:
    the table itself, up to the float32 rounding of ``1 - tau0``; entries below about 3e-8 act as 0), exactly as the
    engine maps it; the solver's notes are re-emitted as warnings. ``layer_ordinal``: the layer's position among the
    attention layers. ``attn_layers``: the model's attention-layer indices, checked against the table's row count and
    its ``meta.layers``. Raises when the table is out of range (``tau0`` in [0, 1), ``cap_tok`` in (0, 1], finite) or
    ``rho`` is not reachable (an all-zero ``tau0``: use ``Budget.table(torch.zeros(H), cap_tok)``, the cap alone)."""
    meta: dict = {}
    if isinstance(path_or_table, (str, os.PathLike)):
        name = os.fspath(path_or_table)
        tau0, cap, meta = _Q.load_budget_table(name)
    else:
        name = "the budget table"
        tau0, cap = path_or_table
        if tau0.shape != cap.shape or tau0.dim() != 2:
            raise ValueError(f"{name}: tau {tuple(tau0.shape)} and cap_tok {tuple(cap.shape)} must be [attention "
                             "layers, query heads]")
    rows = tau0.shape[0]
    _check_budget_values(tau0, cap, name)
    ordinal = operator.index(layer_ordinal)
    if not 0 <= ordinal < rows:
        raise ValueError(f"{name}: layer_ordinal {ordinal} is outside its {rows} attention layers")
    layers = meta.get("layers") if isinstance(meta, dict) else None  # calibrate.fit's list of the table's layers
    layers = layers if isinstance(layers, (list, tuple)) else None
    if layers is not None and len(layers) != rows:
        raise ValueError(f"{name}: meta.layers lists {len(layers)} layers for {rows} table rows")
    if attn_layers is not None:
        want = sorted(int(x) for x in attn_layers)
        if len(want) != rows:
            raise ValueError(f"{name}: {rows} table rows for the model's {len(want)} attention layers")
        if layers is not None and sorted(int(x) for x in layers) != want:
            raise ValueError(f"{name} is for the attention layers {list(layers)}, the model's are {want}")
    if rho is None and not bool((tau0 > 0).any()):
        raise ValueError(f"{name}: every tau0 is 0, so there is no table point to serve; Budget.table("
                         "torch.zeros(H), cap_tok) is the cap-only budget")
    tau, _, rho_used, notes = _Q.budget_from_table(tau0, rho)
    for note in notes:
        warnings.warn(f"{name}: {note}", stacklevel=2)
    mean, target = float(tau.mean()), 1.0 - rho_used
    if abs(mean - target) > 1e-3:
        raise ValueError(f"{name}: rho={rho_used} is not reachable: mean(tau) = {mean:.6f} instead of {target:.6f} "
                         "(the table has no positive tau0 to scale)")
    return Budget.table(tau[ordinal].to(device), cap[ordinal].to(device))


# ------------------------------------------------------------------------------------------------------ decoding --
def _check_key_mean(key_mean) -> None:
    if key_mean is not None and not key_mean.mean_only:
        raise ValueError("key_mean must be a mean-only transform (load_key_mean / key_mean); rotations and scales "
                         "are experimental and go through the low-level calls (jet_qsparse.experimental)")


def store_kv(pool, k: torch.Tensor, v: torch.Tensor, block_table: torch.Tensor, req_idx: torch.Tensor,
             positions: torch.Tensor, *, key_mean: Optional["_T.JQSLayerTransform"] = None,
             side: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> None:
    """Pack post-RoPE ``k``/``v [N, KV, D]`` (the pool's KV and D, unit stride over D) into the pool: row ``n`` at
    position ``positions[n]`` (int64 or int32) of request ``req_idx[n]`` (int32; page ``block_table[req, pos // 128]``,
    ``block_table`` int32 with a unit stride over its width). ``key_mean``: store ``k - mu``. ``side = (slots,
    kv_lens)``: the same launch writes the rows of block 0 and of the current block into the side buffer (``slots``:
    int32 per request, at least ``block_table.shape[0]`` of them, the side-buffer slot; ``kv_lens``: int32 per row,
    the request's length after this step). ``N = 0`` is a no-op."""
    _check_key_mean(key_mean)
    _check_store(pool, k, v, block_table, req_idx, positions, side, key_mean, "store_kv")
    kw = {}
    if key_mean is not None:
        kw["xform"] = key_mean
    if side is not None:
        kw["side"] = side
    with _on(pool.u8.device):
        _K.jqs_store_kv(k, v, pool, block_table, req_idx, positions, **kw)


def _check_decode(q, pool, block_table, req_idx, kv_lens, budget, output, side_slots, key_mean, fused_store,
                  max_live_blocks, what: str) -> None:
    dev = pool.u8.device
    _check_qo(q, output, pool, what)
    t = q.shape[0]
    _table(block_table, dev, what)
    _ints(req_idx, "req_idx", dev, t, what)
    _ints(kv_lens, "kv_lens", dev, t, what)
    if side_slots is not None:
        _side_slots(pool, side_slots, block_table, what)
    _check_mean(key_mean, pool, what)
    _need(isinstance(budget, Budget), what, lambda: f"budget must be a Budget, got {type(budget).__name__}")
    if budget.kind == "table":
        _need(budget.tau.device == dev and budget.cap_tok.device == dev, what,
              lambda: f"the table budget is on {budget.tau.device}, the pool on {dev} (load_budget(..., device=))")
    _need(max_live_blocks is None or (isinstance(max_live_blocks, numbers.Integral)
                                      and not isinstance(max_live_blocks, bool) and max_live_blocks >= 1),
          what, lambda: f"max_live_blocks must be None or an int >= 1, got {max_live_blocks!r}")
    if fused_store is not None:
        _need(isinstance(fused_store, dict) and all(x in fused_store for x in ("k", "v", "positions")), what,
              "fused_store must be dict(k=, v=, positions=)")
        _check_kv(fused_store["k"], fused_store["v"], pool, f"{what} (fused_store: the decode rows)", rows=t)
        _ints(fused_store["positions"], "fused_store positions", dev, t, what, dtypes=_INDEX)


def decode(q: torch.Tensor, pool, block_table: torch.Tensor, req_idx: torch.Tensor, kv_lens: torch.Tensor, *,
           budget: Budget, sm_scale: float, output: torch.Tensor, side_slots: Optional[torch.Tensor] = None,
           key_mean: Optional["_T.JQSLayerTransform"] = None, fused_store: Optional[dict] = None,
           max_live_blocks: Optional[int] = None, return_selection: bool = False):
    """One decode step: single-token rows ``q [T, H, D]`` (post-RoPE) into ``output`` (q's shape, unit stride over
    D); ``T = 0`` is a no-op.

    Every row is live: ``kv_lens[t] >= 1`` (int32 per row) counts the current token, whose K / V must be in the pool
    -- or ``fused_store`` (a pure decode step) = ``dict(k=, v=, positions=)`` of the step's T rows: the store then
    runs in the query-pack launch, with this call's ``key_mean`` and side buffer -- and ``block_table[req_idx[t],
    :ceil(kv_lens[t] / 128)]`` holds the row's slots; pad a captured batch with live dummy rows (``kv_lens`` 1 on a
    slot the engine reserves for them; ``warmup``'s rows read slot 0), never zero-length ones. ``side_slots`` (int32
    per request, at least ``block_table.shape[0]``): read block 0 and the current block from the bf16 side buffer.
    ``max_live_blocks``: a bound on every row's block count (``ceil(max_seq_len / 128)``) -- the selector's vector
    length, needed for stable shapes under CUDA graphs; None (the block-table width) is always safe. A row with more
    blocks than the bound is silently mis-selected: its blocks from ``max(16, next_pow2(max_live_blocks))`` on are
    never selected and its current block is not forced (only the bf16 side buffer still covers it). The table values
    are not checked (``docs/integration.md``). ``return_selection``: also the packed query and the selection (block
    lists and statistics: views of the shared decode scratch, valid until the next decode)."""
    _check_key_mean(key_mean)
    _check_decode(q, pool, block_table, req_idx, kv_lens, budget, output, side_slots, key_mean, fused_store,
                  max_live_blocks, "decode")
    if q.shape[0] == 0:
        return (output, {}) if return_selection else output
    _check_cute_device(pool)
    with _on(pool.u8.device):
        h = q.shape[1]
        kw = budget.kernel_kwargs(h, q.device)
        if side_slots is not None:
            kw["bf16_slot"] = side_slots
        if fused_store is not None:
            st = dict(k=fused_store["k"], v=fused_store["v"], block_table=block_table, req_idx=req_idx,
                      positions=fused_store["positions"])
            if side_slots is not None:
                st["side"] = (side_slots, kv_lens)
            if key_mean is not None:
                st["xform"] = key_mean
            kw["kv_store"] = st
        if key_mean is not None:
            q = key_mean.apply_q(q)
        return _K.jqs_decode_attention(q, pool, block_table, req_idx, kv_lens, sm_scale=sm_scale, output=output,
                                       max_live_blocks=max_live_blocks, return_selection=return_selection, **kw)


def warmup(pool, num_rows: int, num_heads: int, *, budget: Budget, block_table: Optional[torch.Tensor] = None,
           side_slots: Optional[torch.Tensor] = None, max_live_blocks: Optional[int] = None) -> None:
    """Run one eager decode of ``num_rows >= 1`` live dummy rows (output discarded; the pool is only read) so that the
    kernels are compiled and the scratch is allocated before a CUDA graph is captured: a first CuTe call inside a
    capture raises. The CuTe kernels are compiled per dense / sparse budget, with or without side slots, H, KV, D,
    block-table width and row stride, and pool size (``num_slots``): pass the captured decode's own ``budget``,
    ``block_table`` (only its width and row stride are used; or None and ``max_live_blocks`` for a contiguous ``[rows,
    max_live_blocks]`` table), ``side_slots`` and ``max_live_blocks``, once per pool geometry and batch size the
    engine captures. It covers bf16 queries without the fused store; the robust alternative is one eager call of the
    exact step just before the capture."""
    num_rows = int(num_rows)
    if num_rows < 1:
        raise ValueError(f"warmup needs num_rows >= 1, got {num_rows}")
    dev = pool.u8.device
    if block_table is not None:
        _table(block_table, dev, "warmup")
        width, row = int(block_table.shape[1]), int(block_table.stride(0))
        if width < 1 or row < width:
            raise ValueError(f"warmup: block_table {_about(block_table)} needs a width >= 1 and a row stride >= it")
    elif max_live_blocks is not None:
        _need(isinstance(max_live_blocks, numbers.Integral) and not isinstance(max_live_blocks, bool)
              and max_live_blocks >= 1, "warmup",
              lambda: f"max_live_blocks must be an int >= 1, got {max_live_blocks!r}")
        width = row = int(max_live_blocks)
    else:
        raise ValueError("warmup needs the captured decode's block_table (its width and row stride select the compiled "
                         "kernels), or max_live_blocks for a contiguous [rows, max_live_blocks] table")
    bt = torch.zeros((num_rows, row), dtype=torch.int32, device=dev)[:, :width]
    req = torch.arange(num_rows, dtype=torch.int32, device=dev)
    kvl = torch.ones(num_rows, dtype=torch.int32, device=dev)
    q = torch.zeros((num_rows, num_heads, pool.head_dim), dtype=torch.bfloat16, device=dev)
    slots = None if side_slots is None else side_slots[:num_rows]
    decode(q, pool, bt, req, kvl, budget=budget, sm_scale=pool.head_dim ** -0.5, output=torch.empty_like(q),
           side_slots=slots, max_live_blocks=max_live_blocks)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ------------------------------------------------------------------------------------------------------ prefill --
def _ctx_tables(ctx_lens, ctx_cached, device):
    lens = [int(x) for x in ctx_lens]
    cu = [0]
    for n in lens[:-1]:
        cu.append(cu[-1] + n)
    t = lambda x: torch.tensor(x, dtype=torch.int32, device=device)  # noqa: E731
    return t(cu), t(lens), t([int(x) for x in ctx_cached]), max(lens, default=0)


def _check_ctx(q, pool, block_table, ctx_req, ctx_lens, ctx_cached, output, side_slots, what: str):
    """The prefill's host lists as ints, checked against the tensors."""
    lens, cached = [int(x) for x in ctx_lens], [int(x) for x in ctx_cached]
    dev = pool.u8.device
    _check_qo(q, output, pool, what)
    _table(block_table, dev, what)
    _need(len(cached) == len(lens), what, lambda: f"ctx_lens has {len(lens)} entries, ctx_cached {len(cached)}")
    _ints(ctx_req, "ctx_req", dev, len(lens), what)
    _need(min(lens + cached, default=0) >= 0, what, "ctx_lens and ctx_cached must be >= 0")
    _need(sum(lens) == q.shape[0], what, lambda: f"q has {q.shape[0]} rows, ctx_lens sum to {sum(lens)}")
    if side_slots is not None:
        _side_slots(pool, side_slots, block_table, what)
    return lens, cached


def prefill_native(q: torch.Tensor, pool, block_table: torch.Tensor, ctx_req: torch.Tensor, ctx_lens: Sequence[int],
                   ctx_cached: Sequence[int], *, sm_scale: float, output: torch.Tensor,
                   side_slots: Optional[torch.Tensor] = None) -> None:
    """Causal attention of the context rows ``q [N, H, D]`` (request after request: ``ctx_lens[i]`` rows of request
    ``ctx_req[i]`` (int32) that has ``ctx_cached[i]`` tokens before them; ``N = sum(ctx_lens)``) over the pool into
    ``output`` (q's shape), natively on NVFP4 (Triton). The chunk's own K / V must be stored first. ``N = 0`` is a
    no-op."""
    lens, cached = _check_ctx(q, pool, block_table, ctx_req, ctx_lens, ctx_cached, output, side_slots,
                              "prefill_native")
    if q.shape[0] == 0:
        return
    with _on(pool.u8.device):
        cu, lens_t, cached_t, mx = _ctx_tables(lens, cached, q.device)
        kw = {"bf16_slot": side_slots} if side_slots is not None else {}
        _K.jqs_prefill_attention(q, pool, block_table, ctx_req, cu, lens_t, cached_t, mx, sm_scale=sm_scale,
                                 output=output, **kw)


def prefill_fmha(q: torch.Tensor, pool, block_table: torch.Tensor, ctx_req: torch.Tensor, ctx_lens: Sequence[int],
                 ctx_cached: Sequence[int], *, sm_scale: float, output: torch.Tensor,
                 side_slots: Optional[torch.Tensor] = None) -> None:
    """As ``prefill_native``, through FlashInfer's trtllm-gen context FMHA on f16 expansions of the pool (needs the
    ``fp8-prefill`` extra)."""
    _require_flashinfer("prefill_fmha")
    lens, cached = _check_ctx(q, pool, block_table, ctx_req, ctx_lens, ctx_cached, output, side_slots, "prefill_fmha")
    if q.shape[0] == 0:
        return
    with _on(pool.u8.device):
        plan = _K.JQSFmhaPlan(lens, cached, q.device)
        kw = {"bf16_slot": side_slots} if side_slots is not None else {}
        _K.jqs_prefill_attention_fmha(q, pool, block_table, ctx_req, plan, sm_scale=sm_scale, output=output, **kw)


class FP8Prefill:
    """The final recipe's prefill (``prefill: fp8``, dual): the context rows are packed into the NVFP4 pool as usual
    (``store_kv``) AND their raw K / V go to a transient FP8 arena; the prefill attention runs on the FP8 copies
    (FlashInfer's trtllm-gen FP8 context kernel; needs the ``fp8-prefill`` extra). A request that gets no arena pages
    (or loses them) is served by ``prefill_fmha`` over the pool instead. Decode always reads the NVFP4 pool.

    One step at a time: ``plan = fp8.begin_step(chunks)`` with ``chunks = [(request_id, chunk_len), ...]`` in row
    order (each request at most once, ``1 <= chunk_len <= remaining prompt``); per layer ``fp8.store(...)`` after
    ``store_kv`` and ``fp8.attention(...)``; then ``fp8.end_step(plan)``, or ``fp8.cancel_step()`` if the step did not
    run. Call ``release(request_id)`` when a request's KV cache is freed. Run every step on the same CUDA stream (or
    order the streams): pages freed by ``end_step`` / ``release`` go to the next ``begin_step`` without a device
    synchronisation. ``layers``: ``{layer: (num_kv_heads, head_dim)}``; ``scales``: ``{layer: (s_q, s_k, s_v)}``
    (``load_fp8_scales``)."""

    def __init__(self, layers: Dict[int, Tuple[int, int]], num_pages: int, scales: Dict[int, tuple], device="cuda"):
        _require_flashinfer("FP8Prefill")
        self.arena = _P.JQSPrefillArena(layers, num_pages, device, scales, mode="dual", report_every=0)
        self.device = self.arena.counters.device  # an indexed device: the plans go where the arena is
        self._req: Dict[int, types.SimpleNamespace] = {}
        self._step: Optional[list] = None  # the open step's [(request_id, chunk_len)], begin_step .. end / cancel
        self._cached: Optional[list] = None  # the open step's tokens before each chunk
        self._plan = None

    def add_request(self, request_id: int, prompt_len: int) -> None:
        rid, n = int(request_id), int(prompt_len)
        if n < 1:
            raise ValueError(f"FP8Prefill.add_request: request {rid} needs a prompt of at least 1 token, got {n}")
        if rid in self._req:
            raise ValueError(f"FP8Prefill.add_request: request {rid} is already in its prefill")
        self._req[rid] = types.SimpleNamespace(py_request_id=rid, context_current_position=0,
                                               context_remaining_length=n)

    def begin_step(self, chunks: Sequence[Tuple[int, int]], num_tokens: Optional[int] = None):
        """Admit this step's context chunks (``(request_id, chunk_len)`` in row order) and plan the step; ``None``
        when no chunk is served in FP8 (``attention`` then runs ``prefill_fmha``). The whole schedule is checked
        before any chunk is admitted."""
        if self._step is not None:
            raise RuntimeError("FP8Prefill.begin_step: the previous step is open; call end_step(plan) after it ran, "
                               "or cancel_step() if it did not")
        step = [(int(rid), int(n)) for rid, n in chunks]
        ids, lens = [rid for rid, _ in step], [n for _, n in step]
        if len(set(ids)) != len(ids):
            raise ValueError(f"FP8Prefill.begin_step: a request has at most one chunk per step, got {ids}")
        for rid, n in step:
            r = self._req.get(rid)
            if r is None:
                raise KeyError(f"FP8Prefill.begin_step: request {rid} is not in its prefill (add_request)")
            if not 1 <= n <= r.context_remaining_length:
                raise ValueError(f"FP8Prefill.begin_step: request {rid}: a chunk of {n} tokens, "
                                 f"{r.context_remaining_length} prompt tokens remain")
        if num_tokens is not None and int(num_tokens) < sum(lens):
            raise ValueError(f"FP8Prefill.begin_step: num_tokens {num_tokens} < the {sum(lens)} context rows")
        cached, admitted = [], []
        try:
            for rid, n in step:
                r = self._req[rid]
                self.arena.on_context_chunk(r, n)
                admitted.append(r)
                cached.append(int(r.context_current_position))
            plan = _P.JQSFp8Plan.build(self.arena, ids, lens, cached, num_tokens=num_tokens or sum(lens),
                                       device=self.device)
        except BaseException:
            for r in admitted:
                self.arena.revert_chunk(r)
            raise
        self._step, self._cached, self._plan = step, cached, plan
        return plan

    def _open(self, plan, what: str) -> int:
        """The open step's context rows (``plan`` must be its plan)."""
        if self._step is None:
            raise RuntimeError(f"FP8Prefill.{what}: no open step (begin_step)")
        if plan is not self._plan:
            raise ValueError(f"FP8Prefill.{what}: plan is not the open step's (the value begin_step returned)")
        return sum(n for _, n in self._step)

    def store(self, layer: int, plan, k: torch.Tensor, v: torch.Tensor, req_idx: torch.Tensor,
              positions: torch.Tensor) -> None:
        """The FP8 copies of this step's FP8-served context rows. Rows ``[0, sum of the chunk lengths)`` of ``k`` /
        ``v [N, KV, D]`` (the layer's KV and D), ``req_idx`` (int32: the row's index in ``chunks``) and ``positions``
        (int64 or int32: cached + offset) are the context rows in ``chunks`` order; later rows (e.g. the step's
        generation rows) are not read, so the step's full tensors may be passed."""
        n = self._open(plan, "store")
        what = "FP8Prefill.store"
        a = self.arena.layer(layer)
        dev = a.device
        for name, x in (("k", k), ("v", v)):
            _rows(x, name, dev, (None, a.shape[2], a.shape[4]), what)
        _need(k.shape == v.shape and k.shape[0] >= n, what,
              lambda: f"k {list(k.shape)} and v {list(v.shape)} need the same shape and the step's {n} context rows "
                      "first")
        _ints(req_idx, "req_idx", dev, n, what, at_least=True)
        _ints(positions, "positions", dev, n, what, dtypes=_INDEX, at_least=True)
        if plan is not None and plan.n_fp8:
            _, s_k, s_v = self.arena.scales(layer)
            with _on(dev):
                _P.jqs_fp8_store(k, v, a, plan.fbt, plan.fon, req_idx, positions, plan.nctx_tok, s_k=s_k, s_v=s_v,
                                 counters=self.arena.counter_row(layer))

    def attention(self, layer: int, plan, q: torch.Tensor, *, sm_scale: float, output: torch.Tensor, pool,
                  block_table: torch.Tensor, side_slots: Optional[torch.Tensor] = None) -> None:
        """The step's context attention into ``output`` (q's shape): the FP8-served requests on their FP8 copies, the
        others (``plan.fb_*``) through ``prefill_fmha`` over the pool. ``q``: the context rows first, in ``chunks``
        order (later rows are not touched). ``block_table`` / ``side_slots``: rows in ``chunks`` order."""
        n = self._open(plan, "attention")
        what = "FP8Prefill.attention"
        dev = pool.u8.device
        _need(dev == self.arena.counters.device, what,
              lambda: f"the pool is on {dev}, the FP8 arena on {self.arena.counters.device}")
        _check_qo(q, output, pool, what)
        _need(q.shape[0] >= n, what, lambda: f"q has {q.shape[0]} rows, the step's chunks {n}")
        _table(block_table, dev, what)
        _need(block_table.shape[0] >= len(self._step), what,
              lambda: f"block_table has {block_table.shape[0]} rows for the step's {len(self._step)} chunks")
        if side_slots is not None:
            _side_slots(pool, side_slots, block_table, what)
        if n == 0:
            return
        kw = {"bf16_slot": side_slots} if side_slots is not None else {}
        with _on(dev):
            if plan is None:
                lens = [c for _, c in self._step]
                ctx = torch.arange(len(lens), dtype=torch.int32, device=q.device)
                _K.jqs_prefill_attention_fmha(q, pool, block_table, ctx, _K.JQSFmhaPlan(lens, self._cached, q.device),
                                              sm_scale=sm_scale, output=output, **kw)
                return
            if plan.fb_plan is not None:
                fb = plan.fb_rows
                if isinstance(fb, slice):
                    _K.jqs_prefill_attention_fmha(q[fb], pool, block_table, plan.fb_req, plan.fb_plan,
                                                  sm_scale=sm_scale, output=output[fb], **kw)
                else:
                    o = torch.empty((fb.numel(),) + tuple(output.shape[1:]), dtype=output.dtype, device=output.device)
                    _K.jqs_prefill_attention_fmha(q.index_select(0, fb), pool, block_table, plan.fb_req, plan.fb_plan,
                                                  sm_scale=sm_scale, output=o, **kw)
                    output.index_copy_(0, fb, o)
            if plan.n_fp8:
                _P.jqs_prefill_attention_fp8(q, self.arena.layer(layer), plan, sm_scale=sm_scale,
                                             scales=self.arena.scales(layer), output=output,
                                             counters=self.arena.counter_row(layer))

    def end_step(self, plan=None) -> None:
        """After the step ran (``plan``: its plan, or None for the open step): advance every chunk's request and free
        the arena pages of finished prefills."""
        if self._step is None:
            raise RuntimeError("FP8Prefill.end_step: no open step (begin_step)")
        if plan is not None and plan is not self._plan:
            raise ValueError("FP8Prefill.end_step: plan is not the open step's (the value begin_step returned)")
        step, self._step, self._cached, self._plan = self._step, None, None, None
        for rid, n in step:
            r = self._req.get(rid)
            if r is None:  # released during the step
                continue
            r.context_current_position += n
            r.context_remaining_length -= n
            self.arena.after_step(r)
            if r.context_remaining_length == 0:
                self._req.pop(rid, None)

    def cancel_step(self) -> None:
        """The open step did not run: undo its admission (the arena's ``revert_chunk``, as the engine reverts a
        context allocation); positions are unchanged and the pages stay for the next admission. No-op without an open
        step."""
        if self._step is not None:
            for rid, _ in self._step:
                r = self._req.get(rid)
                if r is not None:
                    self.arena.revert_chunk(r)
        self._step = self._cached = self._plan = None

    def release(self, request_id: int) -> None:
        self.arena.release(int(request_id))
        self._req.pop(int(request_id), None)
