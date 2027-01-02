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
def _diagonal_copy_kernel(
    inp,
    out,
    DIAG_LEN: tl.constexpr,
    IN_DIAG_STRIDE: tl.constexpr,
    IN_BASE: tl.constexpr,
    REST_SIZES: tl.constexpr,
    IN_REST_STRIDES: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather a 1-D diagonal slice into a contiguous output.

    The logical output is [*rest, DIAG_LEN] in row-major order; every output
    element reads one strided element of ``inp``. The caller precomputes the
    constant base offset and strides so the kernel has no rank-dependent
    coordinate arithmetic beyond the static rest shapes.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = offs < TOTAL
    d = offs % DIAG_LEN
    rest = offs // DIAG_LEN
    src = IN_BASE + d * IN_DIAG_STRIDE
    rem = rest
    for axis in tl.static_range(len(REST_SIZES) - 1, -1, -1):
        coord = rem % REST_SIZES[axis]
        rem = rem // REST_SIZES[axis]
        src += coord * IN_REST_STRIDES[axis]
    val = tl.load(inp + src, active, 0)
    tl.store(out + offs, val, active)


def _fused_plan(inp, offset, dim1, dim2):
    if inp.is_neg() or inp.is_conj():
        return None
    rank = inp.ndim
    d1 = dim1 + rank if dim1 < 0 else dim1
    d2 = dim2 + rank if dim2 < 0 else dim2
    if d1 == d2:
        raise ValueError("dim1 and dim2 must be different")
    if not (0 <= d1 < rank and 0 <= d2 < rank):
        return None
    n, m = int(inp.shape[d1]), int(inp.shape[d2])
    diag_start = max(-offset, 0)
    diag_len = max(min(n, m - offset) - diag_start, 0)
    if diag_len == 0:
        return None
    strides = inp.stride()
    if offset >= 0:
        base = offset * strides[d2]
    else:
        base = (-offset) * strides[d1]
    rest_dims = [d for d in range(rank) if d not in (d1, d2)]
    rest_sizes = tuple(int(inp.shape[d]) for d in rest_dims)
    in_rest_strides = tuple(int(strides[d]) for d in rest_dims)
    out_shape = rest_sizes + (diag_len,)
    total = diag_len
    for size in rest_sizes:
        total *= size
    return {
        "out_shape": out_shape,
        "total": total,
        "diag_len": diag_len,
        "in_diag_stride": int(strides[d1] + strides[d2]),
        "base": int(base),
        "rest_sizes": rest_sizes,
        "in_rest_strides": in_rest_strides,
    }


def diagonal_copy(
    self: torch.Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1
) -> torch.Tensor:
    """
    Performs the same operation as torch.diagonal, but returns a copy instead of a view.
    """
    logger.debug("GEMS DIAGONAL_COPY")

    # Validate dimensions
    ndim = self.ndim
    dim1 = dim1 if dim1 >= 0 else dim1 + ndim
    dim2 = dim2 if dim2 >= 0 else dim2 + ndim

    if dim1 == dim2:
        raise ValueError("dim1 and dim2 must be different")

    if self.numel() == 0:
        diag_view = torch.diagonal(self, offset=offset, dim1=dim1, dim2=dim2)
        return torch.empty_like(diag_view)

    plan = _fused_plan(self, offset, dim1, dim2)
    if plan is not None and plan["total"] > 0:
        output = torch.empty(plan["out_shape"], dtype=self.dtype, device=self.device)
        total = plan["total"]
        block = 256 if total <= 65536 else 1024
        grid = (triton.cdiv(total, block),)
        with torch_device_fn.device(self.device):
            _diagonal_copy_kernel[grid](
                self,
                output,
                plan["diag_len"],
                plan["in_diag_stride"],
                plan["base"],
                plan["rest_sizes"],
                plan["in_rest_strides"],
                total,
                BLOCK=block,
            )
        return output

    diag_view = torch.diagonal(self, offset=offset, dim1=dim1, dim2=dim2)
    output = torch.empty_like(diag_view)
    if output.numel() == 0:
        return output
    overload = copy_func.instantiate(diag_view.ndim)
    overload(diag_view, out0=output)
    return output
