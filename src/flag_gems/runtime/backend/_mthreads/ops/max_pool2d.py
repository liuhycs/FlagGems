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

"""MTHREADS max_pool2d_with_indices forward implementation.

The generic FlagGems kernel maps programs to a (BLOCK_H, BLOCK_W) tile of
one (n, c) plane and runs a static KxK double loop whose trip count is not
known at compile time when kernel_size is given as a non-tuple value; the
stride division in the receiver also compiles to slow vector integer
modulo/division on MTT S5000.  This override specializes the common
3x3/stride-2/pad-1/dilation-1, ceil_mode=False case into a single flat pass
over the output tensor with the row and column boundary masks factored out
of the 9-tap unrolled window, which removes the per-tap mask recomputation
and the (h_block, w_block) grid arithmetic.  Every other configuration
falls back to the generic kernel unchanged.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.max_pool2d_with_indices import (
    _parse_pool_params as _generic_parse_pool_params,
)
from flag_gems.ops.max_pool2d_with_indices import (
    max_pool2d_output_size as _generic_max_pool2d_output_size,
)
from flag_gems.ops.max_pool2d_with_indices import (
    max_pool2d_with_indices as _generic_max_pool2d_with_indices,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _max_pool2d_k3s2p1_kernel(
    input_ptr,
    output_ptr,
    indices_ptr,
    total,
    in_h: tl.constexpr,
    in_w: tl.constexpr,
    out_h: tl.constexpr,
    out_w: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    ow = offs % out_w
    t = offs // out_w
    oh = t % out_h
    nc = t // out_h
    ih0 = oh * 2 - 1
    iw0 = ow * 2 - 1
    lbase = ih0 * in_w + iw0
    b0 = nc * (in_h * in_w) + lbase
    b1 = b0 + in_w
    b2 = b1 + in_w
    r0 = (ih0 >= 0) & (ih0 < in_h)
    r1 = (ih0 >= -1) & (ih0 < in_h - 1)
    r2 = (ih0 >= -2) & (ih0 < in_h - 2)
    c0 = (iw0 >= 0) & (iw0 < in_w)
    c1 = (iw0 >= -1) & (iw0 < in_w - 1)
    c2 = (iw0 >= -2) & (iw0 < in_w - 2)

    neg_inf = float("-inf")
    acc = tl.full((BLOCK,), neg_inf, input_ptr.dtype.element_ty)
    idx = tl.full((BLOCK,), -1, tl.int32)

    mk = mask & r0 & c0
    v = tl.load(input_ptr + b0, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, lbase, idx)
    mk = mask & r0 & c1
    v = tl.load(input_ptr + b0 + 1, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, lbase + 1, idx)
    mk = mask & r0 & c2
    v = tl.load(input_ptr + b0 + 2, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, lbase + 2, idx)

    l1 = lbase + in_w
    mk = mask & r1 & c0
    v = tl.load(input_ptr + b1, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, l1, idx)
    mk = mask & r1 & c1
    v = tl.load(input_ptr + b1 + 1, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, l1 + 1, idx)
    mk = mask & r1 & c2
    v = tl.load(input_ptr + b1 + 2, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, l1 + 2, idx)

    l2 = lbase + 2 * in_w
    mk = mask & r2 & c0
    v = tl.load(input_ptr + b2, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, l2, idx)
    mk = mask & r2 & c1
    v = tl.load(input_ptr + b2 + 1, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, l2 + 1, idx)
    mk = mask & r2 & c2
    v = tl.load(input_ptr + b2 + 2, mask=mk, other=neg_inf)
    nm = mk & ((v > acc) | (v != v) | (idx < 0))
    acc = tl.where(nm, v, acc)
    idx = tl.where(nm, l2 + 2, idx)

    tl.store(output_ptr + offs, acc, mask=mask)
    tl.store(indices_ptr + offs, idx.to(tl.int64), mask=mask)


def max_pool2d_with_indices(
    input: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    logger.debug("GEMS_MTHREADS MAX_POOL2D_WITH_INDICES")
    if input.device.type != "musa":
        return _generic_max_pool2d_with_indices(
            input, kernel_size, stride, padding, dilation, ceil_mode
        )

    (
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
    ) = _generic_parse_pool_params(kernel_size, stride, padding, dilation)

    in_n, in_c, in_h, in_w = input.shape
    out_h = _generic_max_pool2d_output_size(
        in_h, kernel_h, stride_h, padding_h, dilation_h, ceil_mode
    )
    out_w = _generic_max_pool2d_output_size(
        in_w, kernel_w, stride_w, padding_w, dilation_w, ceil_mode
    )

    fast_path = (
        input.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and input.dim() == 4
        and input.is_contiguous()
        and kernel_h == 3
        and kernel_w == 3
        and stride_h == 2
        and stride_w == 2
        and padding_h == 1
        and padding_w == 1
        and dilation_h == 1
        and dilation_w == 1
        and not ceil_mode
        and out_h > 0
        and out_w > 0
        and input.numel() < 2**31
    )
    if not fast_path:
        return _generic_max_pool2d_with_indices(
            input, kernel_size, stride, padding, dilation, ceil_mode
        )

    output = torch.empty(
        (in_n, in_c, out_h, out_w), device=input.device, dtype=input.dtype
    )
    indices = torch.empty(
        (in_n, in_c, out_h, out_w), device=input.device, dtype=torch.int64
    )
    total = in_n * in_c * out_h * out_w
    block = 256
    num_warps = 4 if input.dtype == torch.bfloat16 else 8
    grid = (triton.cdiv(total, block),)
    with torch_device_fn.device(input.device):
        _max_pool2d_k3s2p1_kernel[grid](
            input,
            output,
            indices,
            total,
            in_h,
            in_w,
            out_h,
            out_w,
            BLOCK=block,
            num_warps=num_warps,
        )
    return output, indices


__all__ = ["max_pool2d_with_indices"]
