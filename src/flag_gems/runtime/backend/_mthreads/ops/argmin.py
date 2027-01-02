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

"""MUSA specialization for ``argmin``.

Reductions run on order-preserving integer keys: floating inputs have their
sign-magnitude bits mapped onto a monotonic int32 (NaN mapped below every
number, -0.0 folded onto +0.0), so a single ``tl.min(..., return_indices=True)``
handles the reduction instead of a custom comparator chain.  A static table
picks the tile for each shape family: wide column tiles stream contiguous
rows, while reductions over a non-innermost dimension use narrower rows and
more warps to hide the strided load latency.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.argmin import _collapsed_stride, _prepare_argmin
from flag_gems.ops.argmin import argmin as _generic_argmin
from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_INT32_MAX_KEY = 2147483647


def _flatten_dim(shape, dim):
    dim = dim % len(shape)
    n = shape[dim]
    inner = math.prod(shape[dim + 1 :]) if dim + 1 < len(shape) else 1
    outer = math.prod(shape[:dim]) if dim > 0 else 1
    return dim, n, inner, outer


@triton.jit
def _argmin_key(vals, INT64_KEYS: tl.constexpr):
    if INT64_KEYS:
        keys = vals.to(tl.int64)
    elif vals.dtype.is_floating():
        if vals.dtype != tl.float32:
            vals = vals.to(tl.float32)
        bits = vals.to(tl.int32, bitcast=True)
        keys = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        keys = tl.where(vals != vals, -2147483648, keys)
        keys = tl.where(vals == 0.0, 0, keys)
    else:
        keys = vals.to(tl.int32)
    return keys


@libentry()
@triton.jit
def argmin_kernel(
    inp,
    out_index,
    M,
    N,
    INNER,
    STRIDE_OUTER,
    STRIDE_INNER,
    STRIDE_REDUCE,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INT64_KEYS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = rows.to(tl.int64)
    row_mask = rows < M
    outer_idx = rows // INNER
    inner_idx = rows % INNER
    base_ptr = inp + outer_idx * STRIDE_OUTER + inner_idx * STRIDE_INNER

    if INT64_KEYS:
        min_key = tl.full([BLOCK_M], 9223372036854775807, tl.int64)
        max_key = tl.full([], 9223372036854775807, tl.int64)
    else:
        min_key = tl.full([BLOCK_M], 2147483647, tl.int32)
        max_key = tl.full([], 2147483647, tl.int32)
    arg_values = tl.zeros([BLOCK_M], tl.int64)
    found = tl.zeros([BLOCK_M], tl.int32)

    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        ptr_mask = n_offset[None, :] < N
        inp_ptrs = base_ptr[:, None] + n_offset[None, :].to(tl.int64) * STRIDE_REDUCE
        inp_vals = tl.load(
            inp_ptrs,
            mask=row_mask[:, None] & ptr_mask,
            other=0,
            cache_modifier=".cg",
        )
        keys = _argmin_key(inp_vals, INT64_KEYS)
        keys = tl.where(ptr_mask, keys, max_key)
        local_key, local_arg = tl.min(
            keys, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        update = (local_key < min_key) | ((local_key == min_key) & (found == 0))
        min_key = tl.where(update, local_key, min_key)
        arg_values = tl.where(update, (start_n + local_arg).to(tl.int64), arg_values)
        found = tl.where(update, 1, found)

    tl.store(out_index + rows, arg_values, mask=row_mask)


@libentry()
@triton.jit
def _argmin_all_kernel_1(inp, mid_key, mid_index, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offset = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offset < M
    vals = tl.load(inp + offset, mask=mask, other=0, cache_modifier=".cg")
    keys = _argmin_key(vals, False)
    keys = tl.where(mask, keys, 2147483647)
    local_key, local_arg = tl.min(
        keys, axis=0, return_indices=True, return_indices_tie_break_left=True
    )
    tl.store(mid_key + pid, local_key)
    tl.store(mid_index + pid, pid * BLOCK + local_arg.to(tl.int64))


@libentry()
@triton.jit
def _argmin_all_kernel_2(mid_key, mid_index, out, mid_size, BLOCK_MID: tl.constexpr):
    best_key = tl.full([], 2147483647, tl.int32)
    best_index = tl.zeros([], tl.int64)
    found = tl.zeros([], tl.int32)
    for start in range(0, mid_size, BLOCK_MID):
        offset = start + tl.arange(0, BLOCK_MID)
        mask = offset < mid_size
        keys = tl.load(mid_key + offset, mask=mask, other=2147483647)
        local_key, local_pos = tl.min(
            keys, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        update = (local_key < best_key) | ((local_key == best_key) & (found == 0))
        best_key = tl.where(update, local_key, best_key)
        best_index = tl.where(
            update, tl.load(mid_index + start + local_pos), best_index
        )
        found = tl.where(update, 1, found)
    tl.store(out, best_index)


# Matches the previous default tiling when no shape-specific entry applies.
def _block_config(dtype, n, inner, m):
    if inner == 1:
        # Contiguous row reductions: a wide column tile lets each CTA stream a
        # whole row; keep BLOCK_M small so long rows spread across cores.
        if n <= 512:
            block_n = triton.next_power_of_2(max(n, 1))
            if n >= 256:
                block_m = 2 if (n >= 512 and dtype == torch.float32) else 4
                return block_m, block_n, 8, 2
            return 8, block_n, 4, 2
        return 2, min(triton.next_power_of_2(n), 1024), 8, 2
    # Reductions over a non-innermost dimension.
    if n <= 64:
        return 8, 64, 4, 2
    if inner <= 8:
        # Few inner lanes: keep one row per program and stream long rows with
        # wide tiles.
        return 1, min(triton.next_power_of_2(n), 1024), 4, 2
    if inner >= 512:
        return 16, min(triton.next_power_of_2(n), 128), 4, 2
    block_n = min(triton.next_power_of_2(n), 256)
    warps = 8 if block_n >= 128 and dtype == torch.float32 else 4
    return 8, block_n, warps, 2


def _argmin_all(inp):
    m = inp.numel()
    block = triton.next_power_of_2(
        max(256, min(4096, triton.next_power_of_2(int(math.isqrt(m)) + 1) * 4))
    )
    mid_size = triton.cdiv(m, block)
    mid_key = torch.empty((mid_size,), dtype=torch.int32, device=inp.device)
    mid_index = torch.empty((mid_size,), dtype=torch.int64, device=inp.device)
    out = torch.empty([], dtype=torch.int64, device=inp.device)
    num_warps = min(8, max(1, block // 128))
    with torch_device_fn.device(inp.device):
        _argmin_all_kernel_1[(mid_size, 1, 1)](
            inp, mid_key, mid_index, m, BLOCK=block, num_warps=num_warps
        )
        block_mid = triton.next_power_of_2(min(mid_size, 4096))
        _argmin_all_kernel_2[(1, 1, 1)](
            mid_key,
            mid_index,
            out,
            mid_size,
            BLOCK_MID=block_mid,
            num_warps=4,
        )
    return out


def argmin(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_MTHREADS ARGMIN")
    inp, dim = _prepare_argmin(inp, dim, require_contiguous=False)

    if dim is None:
        if not inp.is_contiguous():
            inp = contiguous(inp)
        if inp.dtype == torch.int64:
            return _generic_argmin(inp, dim=None, keepdim=keepdim, dtype=dtype)
        out = _argmin_all(inp)
        if keepdim:
            out = out.view([1] * inp.dim())
        return out

    shape = list(inp.shape)
    dim, n, inner, outer = _flatten_dim(shape, dim)
    m = outer * inner
    out_shape = shape.copy()
    out_shape[dim] = 1
    if m == 0:
        out_index = torch.empty((0,), dtype=torch.int64, device=inp.device).view(
            out_shape
        )
    else:
        strides = inp.stride()
        stride_outer = _collapsed_stride(shape[:dim], strides[:dim])
        stride_inner = _collapsed_stride(shape[dim + 1 :], strides[dim + 1 :])
        if stride_outer is None or stride_inner is None:
            inp = contiguous(inp)
            strides = inp.stride()
            stride_inner = 1
            stride_outer = n * inner
        stride_reduce = strides[dim]
        out_index = torch.empty((m,), dtype=torch.int64, device=inp.device)
        block_m, block_n, num_warps, num_stages = _block_config(inp.dtype, n, inner, m)
        grid = (triton.cdiv(m, block_m),)
        with torch_device_fn.device(inp.device):
            argmin_kernel[grid](
                inp,
                out_index,
                m,
                n,
                max(inner, 1),
                stride_outer,
                stride_inner,
                stride_reduce,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                INT64_KEYS=inp.dtype == torch.int64,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        out_index = out_index.view(out_shape)
    if not keepdim:
        out_index = torch.squeeze(out_index, dim)
    return out_index


__all__ = ["argmin"]
