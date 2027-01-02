# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``nested_select_backward``.

The generic kernel decodes every output element into (row, col) with runtime
integer division/modulo, which on Ascend is ~10x slower than the simple copy
it actually performs: the selected component's gradient goes into a zero
buffer at a contiguous element range ``[start*cols, end*cols)``.  Because the
store target is one contiguous range, the override uses pure element offsets
with no division and a block size tuned for the small tensor sizes nested
tensors have on this backend.

The host still needs the selected component's element range; the scalar reads
of ``offsets`` are performed only for the two values required, and the
remaining nesting/metadata handling stays in the generic wrapper.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _nested_select_backward_flat_kernel(
    grad_ptr,
    out_ptr,
    start_el,
    end_el,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < total
    in_range = (offs >= start_el) & (offs < end_el) & mask
    v = tl.load(grad_ptr + (offs - start_el), mask=in_range, other=0.0)
    tl.store(out_ptr + offs, v, mask=mask)


def nested_select_backward(grad, self, dim, index):
    logger.debug("GEMS_ASCEND NESTED_SELECT_BACKWARD")
    if not self.is_nested:
        raise ValueError(
            "_nested_select_backward expects `self` to be a nested tensor."
        )

    ndim = self.dim()
    if dim < 0:
        dim += ndim
    if dim != 0:
        raise NotImplementedError(
            f"_nested_select_backward only supports dim == 0, got dim == {dim}."
        )

    buffer = self.values().contiguous()
    offsets = self.offsets().contiguous()
    num_components = offsets.numel() - 1
    if index < 0:
        index += num_components
    start = int(offsets[index].item())
    end = int(offsets[index + 1].item())

    grad = grad.contiguous()
    n_cols = buffer.shape[-1] if buffer.dim() > 1 else 1
    total = buffer.numel()

    out = torch.empty(buffer.shape, dtype=grad.dtype, device=grad.device)
    if total:
        block = 512
        grid = (triton.cdiv(total, block),)
        with torch_device_fn.device(grad.device):
            _nested_select_backward_flat_kernel[grid](
                grad.reshape(-1),
                out.view(-1),
                start * n_cols,
                end * n_cols,
                total,
                BLOCK=block,
                num_warps=4,
            )

    return torch.nested.nested_tensor_from_jagged(out, offsets=offsets)


def _nested_select_backward(grad, self, dim, index):
    warnings.warn(
        "_nested_select_backward is deprecated and will be removed in a future release; "
        "use nested_select_backward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return nested_select_backward(grad, self, dim, index)
