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
from triton import language as tl

from flag_gems.ops.repeat_interleave import _short_indices_kernel
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.pointwise_dynamic import pointwise_dynamic
from flag_gems.utils.shape_utils import c_contiguous_stride
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@pointwise_dynamic(num_inputs=1, promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


def repeat_interleave_self_int(inp, repeats, dim=None, *, output_size=None):
    from flag_gems.ops.repeat_interleave import _uniform_input

    inp, repeats = _uniform_input(inp, repeats, dim)
    logger.debug("GEMS_METAX REPEAT_INTERLEAVE_SELF_INT")
    if dim is None:
        inp = inp.flatten()
        dim = 0
    else:
        if (dim < -inp.ndim) or (dim >= inp.ndim):
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                    -inp.ndim, inp.ndim - 1, dim
                )
            )
    inp_shape = list(inp.shape)
    inp_stride = list(inp.stride())
    output_shape = list(inp.shape)

    if dim < 0:
        dim = dim + len(inp_shape)

    output_shape[dim] *= repeats

    if output_size is not None and output_size != output_shape[dim]:
        raise RuntimeError(
            "repeat_interleave: Invalid output_size, expected {} but got {}".format(
                output_shape[dim], output_size
            )
        )

    output = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)

    if repeats == 0:
        return output

    in_view_stride = inp_stride[: dim + 1] + [0] + inp_stride[dim + 1 :]
    out_view_shape = inp_shape[: dim + 1] + [repeats] + inp_shape[dim + 1 :]
    out_view_stride = c_contiguous_stride(out_view_shape)

    in_view = StridedBuffer(inp, out_view_shape, in_view_stride)
    out_view = StridedBuffer(output, out_view_shape, out_view_stride)
    ndim = len(out_view_shape)
    copy_func.instantiate(ndim)(in_view, out0=out_view)
    return output


@triton.jit
def repeat_interleave_tensor_kernel(
    repeats_ptr, cumsum_ptr, out_ptr, size, BLOCK_SIZE: tl.constexpr
):
    pid = ext.program_id(0)
    mask = pid < size
    cumsum = tl.load(cumsum_ptr + pid, mask, other=0)
    repeats = tl.load(repeats_ptr + pid, mask, other=0)
    out_offset = cumsum - repeats

    tl.device_assert(repeats >= 0, "repeats can not be negative")

    out_ptr += out_offset
    for start_k in range(0, repeats, BLOCK_SIZE):
        offsets_k = start_k + tl.arange(0, BLOCK_SIZE)
        mask_k = offsets_k < repeats
        tl.store(out_ptr + offsets_k, pid, mask=mask_k)


@triton.jit
def fused_repeat_and_index_select_kernel(
    inp, out, M, N, repeats, BLOCK_SIZE: tl.constexpr
):
    pid = ext.program_id(0)
    row_idx_mask = pid > 0
    start_row_idx = tl.load(repeats + pid - 1, mask=row_idx_mask, other=0)
    end_row_idx = tl.load(repeats + pid)

    num_of_rows = end_row_idx - start_row_idx
    if num_of_rows == 0:
        return

    inp_row_offset = pid * M
    for m in range(0, tl.cdiv(M, BLOCK_SIZE)):
        cols_offsets = m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols_offsets < M
        cur_inp = tl.load(inp + inp_row_offset + cols_offsets, mask=mask, other=0.0)

        for cur_row_in_pid in range(0, num_of_rows):
            output_row_index = start_row_idx + cur_row_in_pid
            output_row_offsets = output_row_index * M + cols_offsets
            tl.store(out + output_row_offsets, cur_inp, mask=mask)


def repeat_interleave_tensor(repeats, *, output_size=None):
    logger.debug("GEMS SHARED_REPEAT_INTERLEAVE_TENSOR")
    from flag_gems.ops.repeat_interleave import (
        repeat_interleave_tensor as common_repeat,
    )

    return common_repeat(repeats, output_size=output_size)


def fused_repeat_and_index_select(inp, repeats, dim):
    logger.debug("GEMS_METAX FUSED_REPEAT_AND_INDEX_SELECT")

    assert repeats.ndim == 1, "repeat_interleave only accept 1D vector as repeat"

    repeats = repeats.cumsum(axis=0)
    index_len = repeats[-1].item()

    out_shape = list(inp.shape)
    out_shape[dim] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    N = inp.shape[dim]
    M = inp.numel() // N

    grid = (inp.shape[dim],)
    BLOCK_SIZE = min(triton.next_power_of_2(M), 4096)

    fused_repeat_and_index_select_kernel[grid](
        inp, out, M, N, repeats, BLOCK_SIZE=BLOCK_SIZE
    )
    return out


@triton.jit(do_not_specialize=["width", "count", "total"])
def _metax_repeat_copy_kernel(
    inp, indices, out, width, count, total, BLOCK: tl.constexpr
):
    """Copy output rows by gathering the source row from a precomputed map.

    ``indices`` maps each output row (within a batch) to its source row
    (produced by the generic short-prefix scan), so the copy needs no
    per-tile binary search.
    """
    ob = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(0)
    outer = ob // total
    row = ob - outer * total
    src = tl.load(indices + row).to(tl.int64)
    src_row = outer * count + src
    col = tile * BLOCK + tl.arange(0, BLOCK)
    m = col < width
    v = tl.load(inp + src_row * width + col, m, 0)
    tl.store(out + ob * width + col, v, m)


def repeat_interleave_self_tensor(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS_METAX REPEAT_INTERLEAVE_SELF_TENSOR")
    from flag_gems.ops.repeat_interleave import _needs_gather, _tensor_input
    from flag_gems.ops.repeat_interleave import (
        repeat_interleave_self_tensor as common_repeat,
    )

    if (
        dim is None
        or inp.ndim == 0
        or _needs_gather(inp)
        or inp.is_neg()
        or not isinstance(repeats, torch.Tensor)
        or repeats.ndim != 1
        or repeats.dtype not in (torch.int32, torch.int64)
        or repeats.device != inp.device
        or repeats.numel() != inp.shape[dim]
    ):
        return common_repeat(inp, repeats, dim, output_size=output_size)

    inp, dim, prefix, shape = _tensor_input(inp, repeats, dim, output_size)
    total = shape[dim]
    count = prefix.numel()
    if inp.numel() == 0 or total == 0:
        return torch.empty(shape, dtype=inp.dtype, device=inp.device)
    if not inp.is_contiguous() or max(inp.numel(), total) > 2**31 - 1:
        return common_repeat(inp, repeats, dim, output_size=output_size)
    width = 1
    for size in shape[dim + 1 :]:
        width *= size
    outer = 1
    for size in shape[:dim]:
        outer *= size
    indices = torch.empty(total, dtype=torch.int32, device=inp.device)
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    block = min(1024, triton.next_power_of_2(max(width, 1)))
    tiles = triton.cdiv(width, block)
    rows_per_batch = total
    with torch_device_fn.device(inp.device):
        _short_indices_kernel[(count,)](prefix, indices, total, BLOCK=64, num_warps=1)
        _metax_repeat_copy_kernel[(tiles, outer * rows_per_batch)](
            inp, indices, out, width, count, rows_per_batch, BLOCK=block, num_warps=4
        )
    return out
