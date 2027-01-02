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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


@triton.jit
def _diagonal_backward_kernel(
    grad_output,
    grad_input,
    TOTAL_ROWS,
    ROW_LEN,
    OFFSET,
    META: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Row-vectorized diagonal_backward for a contiguous output.

    The output is viewed as ``TOTAL_ROWS`` contiguous rows of length
    ``ROW_LEN`` along its smallest-stride axis (the last axis for a row-major
    tensor). Every row index maps to scalar coordinates of the remaining axes,
    so each row is a straight vector zero store plus at most one diagonal
    element, and no per-element coordinate division is ever needed.

    ``META`` packs the shape-dependent constants into one tuple to keep the
    kernel's launch argument list short (host launch overhead dominates the
    medium-size shapes):

    * ``SIZES``: sizes of the non-lane axes, in order
    * ``GO_STRIDES``: per-axis strides into ``grad_output`` (0 for the
      diagonal's own axes)
    * ``MODE``: 0 if the lane axis is a rest axis, 1 if it is ``dim2``,
      2 if it is ``dim1``
    * ``DIM1_POS`` / ``DIM2_POS``: positions of dim1/dim2 in ``SIZES``
      (-1 when that axis is the lane axis)
    * ``LANE_GO_STRIDE``: stride of the lane axis into ``grad_output``
      (only used when MODE == 0)
    * ``DIAG_START`` / ``DIAG_LEN``: diagonal extent
    * ``N_COL_TILES``: number of column tiles per row
    """
    SIZES: tl.constexpr = META[0]
    GO_STRIDES: tl.constexpr = META[1]
    MODE: tl.constexpr = META[2]
    DIM1_POS: tl.constexpr = META[3]
    DIM2_POS: tl.constexpr = META[4]
    LANE_GO_STRIDE: tl.constexpr = META[5]
    DIAG_START: tl.constexpr = META[6]
    DIAG_LEN: tl.constexpr = META[7]
    N_COL_TILES: tl.constexpr = META[8]

    pid = tl.program_id(0)
    NDIM: tl.constexpr = len(SIZES)
    row0 = pid * ROWS_PER_PROG
    for rr in range(ROWS_PER_PROG):
        row = row0 + rr
        row_ok = row < TOTAL_ROWS
        rem = row.to(tl.int64)
        coords = ()
        for axis in tl.static_range(NDIM - 1, -1, -1):
            coords = (rem % SIZES[axis],) + coords
            rem = rem // SIZES[axis]
        base_out = row.to(tl.int64) * ROW_LEN
        if MODE == 0:
            c1 = coords[DIM1_POS]
            c2 = coords[DIM2_POS]
            d = c1 - DIAG_START
            on = row_ok & (c2 - c1 == OFFSET) & (d >= 0) & (d < DIAG_LEN)
            go_base = d * 0
            for axis in tl.static_range(NDIM):
                if axis != DIM1_POS and axis != DIM2_POS:
                    go_base += coords[axis] * GO_STRIDES[axis]
            go_base += d
            for ct in range(N_COL_TILES):
                cols = ct * BLOCK_C + tl.arange(0, BLOCK_C)
                col_ok = (cols < ROW_LEN) & row_ok
                go_off = go_base + cols * LANE_GO_STRIDE
                val = tl.load(grad_output + go_off, mask=col_ok & on, other=0)
                val = tl.where(on, val, 0)
                tl.store(
                    grad_input + base_out + cols,
                    val.to(grad_input.dtype.element_ty),
                    mask=col_ok,
                )
        else:
            if MODE == 1:
                c1 = coords[DIM1_POS]
                j = c1 + OFFSET
                d = c1 - DIAG_START
                rest_excl = DIM1_POS
            else:
                c2 = coords[DIM2_POS]
                j = c2 - OFFSET
                d = j - DIAG_START
                rest_excl = DIM2_POS
            on = row_ok & (d >= 0) & (d < DIAG_LEN) & (j >= 0) & (j < ROW_LEN)
            go_base = d * 0
            for axis in tl.static_range(NDIM):
                if axis != rest_excl:
                    go_base += coords[axis] * GO_STRIDES[axis]
            go_base += d
            val = tl.load(grad_output + go_base, mask=on, other=0)
            for ct in range(N_COL_TILES):
                cols = ct * BLOCK_C + tl.arange(0, BLOCK_C)
                col_ok = (cols < ROW_LEN) & row_ok
                vec = tl.where(cols == j, val, 0)
                tl.store(
                    grad_input + base_out + cols,
                    vec.to(grad_input.dtype.element_ty),
                    mask=col_ok,
                )


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    stride = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = stride
        stride *= shape[axis]
    return strides


def _diag_geometry(shape, offset, dim1, dim2):
    rank = len(shape)
    if dim1 < 0:
        dim1 += rank
    if dim2 < 0:
        dim2 += rank
    if dim1 == dim2 or not (0 <= dim1 < rank and 0 <= dim2 < rank):
        return None
    n, m = int(shape[dim1]), int(shape[dim2])
    diag_start = max(-offset, 0)
    diag_len = max(min(n, m - offset) - diag_start, 0)
    return dim1, dim2, diag_start, diag_len


# Plan cache keyed by (shape, offset, dim1, dim2): the kernel metadata and
# launch geometry depend only on these, and recomputing them in Python is a
# measurable share of the host time for small/medium tensors.
_PLAN_CACHE = {}


def _build_plan(shape, offset, dim1, dim2):
    geometry = _diag_geometry(shape, offset, dim1, dim2)
    if geometry is None:
        return None
    dim1, dim2, diag_start, diag_len = geometry
    if diag_len == 0:
        return None
    rank = len(shape)
    out_strides = _contiguous_strides(shape)
    # Vectorize along the smallest-stride axis of the contiguous output.
    lane = min(range(rank), key=lambda axis: out_strides[axis])
    row_dims = [axis for axis in range(rank) if axis != lane]
    rest_dims = [axis for axis in range(rank) if axis not in (dim1, dim2)]
    # grad_output is contiguous with shape (*rest, diag_len).
    go_shape = [shape[axis] for axis in rest_dims] + [diag_len]
    go_strides_full = _contiguous_strides(go_shape)
    go_stride_of = {axis: go_strides_full[i] for i, axis in enumerate(rest_dims)}
    if lane == dim2:
        mode = 1
        dim1_pos = row_dims.index(dim1)
        dim2_pos = -1
        lane_go_stride = 1
    elif lane == dim1:
        mode = 2
        dim1_pos = -1
        dim2_pos = row_dims.index(dim2)
        lane_go_stride = 1
    else:
        mode = 0
        dim1_pos = row_dims.index(dim1)
        dim2_pos = row_dims.index(dim2)
        lane_go_stride = go_stride_of[lane]
    row_len = shape[lane]
    block_c = min(4096, triton.next_power_of_2(max(1, row_len)))
    meta = (
        tuple(shape[axis] for axis in row_dims),
        tuple(go_stride_of.get(axis, 0) for axis in row_dims),
        mode,
        dim1_pos,
        dim2_pos,
        lane_go_stride,
        diag_start,
        diag_len,
        triton.cdiv(row_len, block_c),
    )
    return meta, row_len, block_c


def diagonal_backward(grad_output, input_sizes, offset, dim1, dim2):
    logger.debug("GEMS diagonal backward")
    if not grad_output.is_contiguous():
        grad_input = torch.zeros(
            input_sizes, dtype=grad_output.dtype, device=grad_output.device
        )
        diag = torch.diagonal(grad_input, offset, dim1, dim2)
        copy_func.instantiate(grad_output.ndim)(grad_output, out0=diag)
        return grad_input
    key = (tuple(int(s) for s in input_sizes), offset, dim1, dim2)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        plan = _build_plan(key[0], offset, dim1, dim2)
        if plan is None:
            grad_input = torch.zeros(
                input_sizes, dtype=grad_output.dtype, device=grad_output.device
            )
            diag = torch.diagonal(grad_input, offset, dim1, dim2)
            copy_func.instantiate(grad_output.ndim)(grad_output, out0=diag)
            return grad_input
        _PLAN_CACHE[key] = plan
    meta, row_len, block_c = plan
    grad_input = torch.empty(
        input_sizes, dtype=grad_output.dtype, device=grad_output.device
    )
    total = grad_input.numel()
    if total == 0:
        return grad_input
    total_rows = total // row_len
    rows_per_prog = 8 if total_rows >= 2048 else 1
    grid = (triton.cdiv(total_rows, rows_per_prog),)
    with torch_device_fn.device(grad_output.device):
        _diagonal_backward_kernel[grid](
            grad_output,
            grad_input,
            total_rows,
            row_len,
            offset,
            META=meta,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK_C=block_c,
            num_warps=4,
        )
    return grad_input
