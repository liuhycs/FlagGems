# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MTHREADS specialization of ``scatter`` / ``scatter_`` (``aten::scatter.src``).

The generic implementation routes every rank through a generated
rank-specialized kernel that decodes flat offsets with ``%``/``//`` per axis,
carries a ``tl.device_assert`` per lane and launches through the usual
``libentry``/heuristics wrapper.  For the dense last-dimension scatter that
torch's muDNN ``scatter_kernel`` serves at ~0.7 ms (4096x4096 fp16), that
kernel is 2-4x slower.

This override adds a row-tiled kernel for the common layout: contiguous
operands of the same rank whose index/src share the destination's leading
dimensions (so they flatten to ``rows`` independent rows) and scatter along
the last dimension.  The kernel is launched through a cached compiled handle
(``CompiledKernel.warmup(...).run.launch``), so the per-call host cost is a
stream query plus one launcher call.  Out-of-place ``scatter`` copies the
destination with a cached flat copy kernel first.

Everything else -- non-contiguous or lazy-negative layout, other dimensions,
``reduce``, autograd (routed to the generic ``_scatter_autograd`` graph),
integer edge cases and unsupported dtypes -- falls back to the generic
``flag_gems.ops.scatter`` implementation, preserving its validation and error
contracts.  Out-of-range indices are masked out, matching the vendor kernel.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.runtime import driver as _triton_driver

from flag_gems.ops.scatter import scatter as _generic_scatter
from flag_gems.ops.scatter import scatter_ as _generic_scatter_
from flag_gems.utils.memory_overlap import assert_no_overlap
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)

__all__ = ["scatter", "scatter_"]

# Moore Threads hardware does not support fp64.
_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
)
_INDEX_DTYPES = (torch.int32, torch.int64)
_INT32_LIMIT = 2**31


@triton.jit(do_not_specialize=["out_ld", "idx_ld", "src_ld", "out_dim", "K"])
def _scatter_2d_kernel(
    out_ptr,
    idx_ptr,
    src_ptr,
    out_ld,
    idx_ld,
    src_ld,
    out_dim,
    K,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        i = tl.load(idx_ptr + row * idx_ld + cols).to(tl.int64)
        v = tl.load(src_ptr + row * src_ld + cols)
        mask = (i >= 0) & (i < out_dim)
    else:
        live = cols < K
        i = tl.load(idx_ptr + row * idx_ld + cols, mask=live, other=0).to(tl.int64)
        v = tl.load(src_ptr + row * src_ld + cols, mask=live)
        mask = live & (i >= 0) & (i < out_dim)
    tl.store(out_ptr + row * out_ld + i, v, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _copy_flat_kernel(
    src_ptr,
    dst_ptr,
    n,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        tl.store(dst_ptr + offs, tl.load(src_ptr + offs))
    else:
        mask = offs < n
        tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


# Cached launch closures keyed by everything Triton specializes on: operand
# dtypes, the constexpr config, pointer 16-byte alignment and the device.
_FAST_RUNNERS = {}
_COPY_RUNNERS = {}
_FAST_OK = True


def _disable_fast():
    global _FAST_OK
    _FAST_OK = False


def _stream(device_index):
    return _triton_driver.active.get_current_stream(device_index)


def _build_runner(compiled):
    """Turn a CompiledKernel into a closure taking ``(grid0, grid1, stream, *args)``.

    ``args`` are the kernel arguments in declaration order including the
    constexpr placeholders this Triton build forwards positionally.
    """
    runner = compiled.run
    function = compiled.function
    metadata = compiled.packed_metadata
    raw = getattr(runner, "launch", None)
    needs_expand = getattr(runner, "_needs_runtime_expansion", False)
    scratch = getattr(runner, "global_scratch_size", None)
    if raw is not None and not needs_expand and not scratch:

        def launch(grid0, grid1, stream, *args):
            raw(
                grid0,
                grid1,
                1,
                stream,
                function,
                metadata,
                None,
                None,
                None,
                *args,
            )

    else:

        def launch(grid0, grid1, stream, *args):
            runner(
                grid0,
                grid1,
                1,
                stream,
                function,
                metadata,
                None,
                None,
                None,
                *args,
            )

    return launch


def _pick_config(K, rows):
    """Return ``(BLOCK, num_warps)`` for a last-dim scatter of width K.

    Tables measured on MTT S5000 (60 cores) against the muDNN kernel across the
    benchmark shapes; both small shapes (latency bound) and large rows
    (bandwidth bound) stay close to the native kernel.
    """
    if K <= 256:
        return 128, 4
    if K <= 1024:
        return 512, 8
    if K <= 2048:
        return 1024, 8
    if K <= 4096:
        return 2048, 32
    if K <= 16384:
        return 4096, 32
    if rows <= 128:
        return 4096, 32
    if K >= 65536:
        return 64, 4
    return 2048, 32


def _pick_copy_config(n):
    if n <= 4096:
        return 64, 2
    if n <= 65536:
        return 256, 4
    return 2048, 8


def _launch_scatter_rows(out, index, src, out_dim, K):
    """Launch the row-tiled scatter; returns False if it could not be prepared."""
    rows = index.numel() // K
    block, warps = _pick_config(K, rows)
    even = (K % block) == 0
    grid0 = (K + block - 1) // block
    device_index = out.device.index if out.device.index is not None else 0
    # Contiguous operands: for a contiguous tensor the flat leading (row)
    # index r maps to element offset r * shape[-1], independent of arbitrary
    # strides on size-1 axes.
    out_ld = out.shape[-1]
    idx_ld = K
    src_ld = src.shape[-1]
    key = (
        out.dtype,
        index.dtype,
        block,
        warps,
        even,
        device_index,
        out.data_ptr() & 15,
        index.data_ptr() & 15,
        src.data_ptr() & 15,
    )
    runner = _FAST_RUNNERS.get(key)
    if runner is None:
        try:
            compiled = _scatter_2d_kernel.warmup(
                out,
                index,
                src,
                out_ld,
                idx_ld,
                src_ld,
                out_dim,
                K,
                BLOCK=block,
                EVEN=even,
                num_warps=warps,
                grid=(1, 1, 1),
            )
            runner = _build_runner(compiled)
        except Exception:
            _disable_fast()
            return False
        _FAST_RUNNERS[key] = runner
    try:
        runner(
            grid0,
            rows,
            _stream(device_index),
            out,
            index,
            src,
            out_ld,
            idx_ld,
            src_ld,
            out_dim,
            K,
            block,
            even,
        )
    except Exception:
        _FAST_RUNNERS.pop(key, None)
        _disable_fast()
        return False
    return True


def _launch_copy(inp, out):
    """Copy contiguous ``inp`` into contiguous ``out``; False on failure."""
    n = inp.numel()
    if n == 0:
        return True
    block, warps = _pick_copy_config(n)
    even = (n % block) == 0
    grid0 = (n + block - 1) // block
    device_index = out.device.index if out.device.index is not None else 0
    key = (
        inp.dtype,
        block,
        warps,
        even,
        device_index,
        inp.data_ptr() & 15,
        out.data_ptr() & 15,
    )
    runner = _COPY_RUNNERS.get(key)
    if runner is None:
        try:
            compiled = _copy_flat_kernel.warmup(
                inp,
                out,
                n,
                BLOCK=block,
                EVEN=even,
                num_warps=warps,
                grid=(1, 1, 1),
            )
            runner = _build_runner(compiled)
        except Exception:
            _disable_fast()
            return False
        _COPY_RUNNERS[key] = runner
    try:
        runner(
            grid0,
            1,
            _stream(device_index),
            inp,
            out,
            n,
            block,
            even,
        )
    except Exception:
        _COPY_RUNNERS.pop(key, None)
        _disable_fast()
        return False
    return True


def _fast_layout_ok(inp, dim, index, src, reduce):
    """Return ``(out_dim, K)`` when the row-tiled fast path applies, else None."""
    if not _FAST_OK or reduce is not None:
        return None
    if not (
        isinstance(inp, torch.Tensor)
        and isinstance(index, torch.Tensor)
        and isinstance(src, torch.Tensor)
    ):
        return None
    if inp.device.type != "musa":
        return None
    if inp.layout != torch.strided or inp.dtype not in _SUPPORTED_DTYPES:
        return None
    if index.device != inp.device or src.device != inp.device:
        return None
    if src.dtype != inp.dtype or index.dtype not in _INDEX_DTYPES:
        return None
    ndim = inp.ndim
    if ndim < 1 or index.ndim != ndim or src.ndim != ndim:
        return None
    if not isinstance(dim, int) or isinstance(dim, bool):
        return None
    if dim != ndim - 1 and dim != -1:
        return None
    if not (inp.is_contiguous() and index.is_contiguous() and src.is_contiguous()):
        return None
    if inp.is_neg() or index.is_neg() or src.is_neg():
        return None
    if inp.is_conj() or index.is_conj() or src.is_conj():
        return None
    lead = inp.shape[:-1]
    if index.shape[:-1] != lead:
        return None
    src_lead = src.shape[:-1]
    # Each leading dim must match except the outermost, which may be larger
    # (contiguity keeps every row at flat stride shape[-1]).
    if ndim > 1 and (src_lead[1:] != lead[1:] or src_lead[0] < lead[0]):
        return None
    K = index.shape[-1]
    out_dim = inp.shape[-1]
    if K == 0 or src.shape[-1] < K or out_dim == 0:
        return None
    if index.numel() // K > 65535:
        return None
    if (
        inp.numel() >= _INT32_LIMIT
        or index.numel() >= _INT32_LIMIT
        or src.numel() >= _INT32_LIMIT
        or K > _INT32_LIMIT - 65536
    ):
        return None
    return out_dim, K


def scatter(inp, dim, index, src, reduce=None):
    logger.debug("GEMS_MTHREADS SCATTER")
    if not (
        torch.is_grad_enabled()
        and isinstance(inp, torch.Tensor)
        and (inp.requires_grad or (isinstance(src, torch.Tensor) and src.requires_grad))
    ):
        plan = _fast_layout_ok(inp, dim, index, src, reduce)
        if plan is not None:
            out_dim, K = plan
            out = torch.empty_like(inp)
            if _launch_copy(inp, out) and _launch_scatter_rows(
                out, index, src, out_dim, K
            ):
                return out
    return _generic_scatter(inp, dim, index, src, reduce)


def scatter_(inp, dim, index, src, reduce=None):
    logger.debug("GEMS_MTHREADS SCATTER_")
    plan = _fast_layout_ok(inp, dim, index, src, reduce)
    if plan is not None:
        if has_internal_overlapping(inp) == MemOverlap.Yes:
            raise RuntimeError("scatter destination has internal overlap")
        assert_no_overlap(inp, index)
        assert_no_overlap(inp, src)
        out_dim, K = plan
        if _launch_scatter_rows(inp, index, src, out_dim, K):
            return inp
    return _generic_scatter_(inp, dim, index, src, reduce)
