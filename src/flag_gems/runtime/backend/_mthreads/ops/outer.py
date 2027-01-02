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

"""MUSA specialization for ``torch.outer``.

The generic fused implementation only installs its flat dense kernel for
NVIDIA and otherwise materialises ``mul(inp[:, None], weight[None, :])``
through the pointwise wrapper.  A 2D tiled kernel writes the broadcast outer
product directly, keeping the whole output tile in registers and reusing each
loaded vector element across the tile.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.fused.outer import outer as _generic_outer
from flag_gems.ops import mv as _ops_mv
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


@triton.jit
def _outer_tile_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    stride_m,
    LARGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a = tl.load(a_ptr + offs_m, mask=mask_m, other=0.0)
    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    if a.dtype == tl.float16 or a.dtype == tl.bfloat16:
        a = a.to(tl.float32)
        b = b.to(tl.float32)
    out = a[:, None] * b[None, :]
    if LARGE:
        rows = offs_m.to(tl.int64)
    else:
        rows = offs_m
    tl.store(
        out_ptr + rows[:, None] * stride_m + offs_n[None, :],
        out,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _pick_tile(m, n):
    """Return ``(BLOCK_M, BLOCK_N, num_warps)`` for a ``[m, n]`` outer product."""
    if n <= 64:
        block_n = max(64, triton.next_power_of_2(n))
    elif n <= 1024:
        block_n = min(1024, triton.next_power_of_2(n))
    else:
        block_n = 1024
    block_m = 1 if n >= 128 else 4
    return block_m, block_n, 4


def _outer_forward_musa(inp, weight):
    assert inp.ndim == 1 and weight.ndim == 1, "Invalid input"
    m, n = inp.numel(), weight.numel()
    out = torch.empty((m, n), dtype=inp.dtype, device=inp.device)
    if m == 0 or n == 0:
        return out
    block_m, block_n, num_warps = _pick_tile(m, n)
    large = max(m * n, m * inp.stride(0), n * weight.stride(0)) >= 2**31
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    with torch_device_fn.device(inp.device):
        _outer_tile_kernel[grid](
            inp,
            weight,
            out,
            m,
            n,
            out.stride(0),
            LARGE=large,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return out


class _OuterMUSA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, weight):
        logger.debug("GEMS_MTHREADS OUTER")
        out = _outer_forward_musa(inp, weight)
        ctx.save_for_backward(inp, weight)
        return out

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS_MTHREADS OUTER_VJP")
        assert out_grad.ndim == 2, "invalide out_grad shape"
        inp, weight = ctx.saved_tensors
        mv = getattr(_ops_mv, "mv", _ops_mv)
        return mv(out_grad, weight), mv(out_grad.t(), inp)


def _can_use_musa_outer(inp, weight):
    if not (isinstance(inp, torch.Tensor) and isinstance(weight, torch.Tensor)):
        return False
    if inp.device.type != "musa" or weight.device != inp.device:
        return False
    if inp.ndim != 1 or weight.ndim != 1:
        return False
    if inp.dtype != weight.dtype or inp.dtype not in _SUPPORTED_DTYPES:
        return False
    if inp.is_neg() or weight.is_neg():
        return False
    if inp.numel() > 1 and not inp.is_contiguous():
        return False
    if weight.numel() > 1 and not weight.is_contiguous():
        return False
    return True


def outer(inp, weight):
    logger.debug("GEMS_MTHREADS OUTER")
    if _can_use_musa_outer(inp, weight):
        if torch.is_grad_enabled() and (inp.requires_grad or weight.requires_grad):
            return _OuterMUSA.apply(inp, weight)
        return _outer_forward_musa(inp, weight)
    return _generic_outer(inp, weight)


__all__ = ["outer"]
