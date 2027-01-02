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
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)

_FLIP_BLOCK = 4096


@triton.jit
def _flip_flat_kernel(inp_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    """Reverse the whole flat buffer (all non-degenerate dims flipped)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    src = n_elements - 1 - offs
    tl.store(out_ptr + offs, tl.load(inp_ptr + src, mask=mask), mask=mask)


@triton.jit
def _flip_rows_kernel(inp_ptr, out_ptr, n_rows, inner, n_elements, BLOCK: tl.constexpr):
    """Reverse the row order, keeping each row's inner layout.

    ``n_rows * inner`` is the element count: flipping every dimension
    except the last one maps row ``r`` to ``n_rows - 1 - r``.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    row = offs // inner
    col = offs - row * inner
    src = (n_rows - 1 - row) * inner + col
    tl.store(out_ptr + offs, tl.load(inp_ptr + src, mask=mask), mask=mask)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


class FlipFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, dims):
        ctx.dims = dims
        return _flip_impl(A, dims)

    @staticmethod
    def backward(ctx, grad_output):
        return _flip_impl(grad_output, ctx.dims), None


def flip(A: torch.Tensor, dims) -> torch.Tensor:
    logger.debug("GEMS FLIP")
    if torch.is_grad_enabled() and A.requires_grad:
        return FlipFunction.apply(A, tuple(dims))
    return _flip_impl(A, dims)


def _flip_impl(A: torch.Tensor, dims) -> torch.Tensor:
    strides = list(A.stride())
    flip_dims_b = [False for _ in A.stride()]
    for dim in dims:
        assert (
            dim >= -A.dim() and dim < A.dim()
        ), "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
            -A.dim(), A.dim() - 1, dim
        )
        assert not flip_dims_b[
            dim
        ], "dim {} appears multiple times in the list of dims".format(dim)
        flip_dims_b[dim] = True
    n = 0
    offset = 0
    for i in range(len(flip_dims_b)):
        if flip_dims_b[i] and A.size(i) > 1 and A.stride(i) != 0:
            offset += strides[i] * (A.shape[i] - 1)
            strides[i] = -strides[i]
            n += 1
    if n == 0 or A.numel() <= 1:
        return A.clone()
    out = torch.empty_like(A)

    # Dense, contiguous input: flipping a set of leading dimensions (and/or
    # the trailing one) reduces to reversing the row order or the whole flat
    # buffer, avoiding the expensive generic N-D strided copy.
    if A.is_contiguous() and A.dtype not in (torch.complex64, torch.complex128):
        flip_dims_eff = [
            d
            for d in range(A.ndim)
            if flip_dims_b[d] and A.size(d) > 1 and A.stride(d) != 0
        ]
        numel = A.numel()
        block = min(_FLIP_BLOCK, triton.next_power_of_2(numel))
        with torch_device_fn.device(A.device):
            if flip_dims_eff == list(range(A.ndim)):
                _flip_flat_kernel[(triton.cdiv(numel, block),)](A, out, numel, block)
                return out
            if flip_dims_eff == list(range(A.ndim - 1)) and A.ndim > 1:
                inner = A.shape[-1]
                n_rows = numel // inner
                _flip_rows_kernel[(triton.cdiv(numel, block),)](
                    A, out, n_rows, inner, numel, block
                )
                return out

    # a flipped view of A
    flipped_A = StridedBuffer(A, strides=strides, offset=offset)

    # TODO: flip op can have a custom task simplification method, but we skip it now and just use A's rank.
    overload = copy_func.instantiate(A.ndim)
    overload(flipped_A, out0=out)
    return out
