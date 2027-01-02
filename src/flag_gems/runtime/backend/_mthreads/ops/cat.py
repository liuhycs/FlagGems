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

"""MUSA specialization for ``cat``.

The generic path validates and promotes every operand in Python and then
builds a per-batch argument list for the general strided copy kernel; on MUSA
that host work dominates small and medium concatenations.  This override
serves the common case (2-4 contiguous, same-dtype, same-device MUSA tensors
concatenated along dim 0) with one flat copy kernel and a minimal Python
prologue, and delegates everything else to the generic implementation so
validation, dtype promotion, empty and single-input semantics, meta/fake
tensors and autograd keep their existing behaviour.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_generic_cat = importlib.import_module("flag_gems.ops.cat")

_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
)
_MAX_FAST_TENSORS = 4


@triton.jit
def _cat_dim0_kernel(
    in_ptr_a,
    in_ptr_b,
    in_ptr_c,
    in_ptr_d,
    out_ptr,
    n_a,
    n_b,
    n_c,
    n_d,
    off_a,
    off_b,
    off_c,
    off_d,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0).to(tl.int64)
    pid_y = tl.program_id(1)
    offsets = pid_x * BLOCK + tl.arange(0, BLOCK)
    if pid_y == 0:
        in_ptr = in_ptr_a
        n = n_a
        off = off_a
    elif pid_y == 1:
        in_ptr = in_ptr_b
        n = n_b
        off = off_b
    elif pid_y == 2:
        in_ptr = in_ptr_c
        n = n_c
        off = off_c
    else:
        in_ptr = in_ptr_d
        n = n_d
        off = off_d
    mask = offsets < n
    value = tl.load(in_ptr + offsets, mask=mask)
    tl.store(out_ptr + off + offsets, value, mask=mask)


def _can_use_fast_cat(tensors, dim):
    n = len(tensors)
    if n < 2 or n > _MAX_FAST_TENSORS or dim != 0:
        return False
    first = tensors[0]
    if not isinstance(first, torch.Tensor) or first.device.type != "musa":
        return False
    dtype = first.dtype
    if dtype not in _SUPPORTED_DTYPES:
        return False
    if first.ndim == 0 or not first.is_contiguous() or first.numel() == 0:
        return False
    if first.is_neg() or first.is_conj():
        return False
    tail = first.shape[1:]
    ndim = first.ndim
    device = first.device
    for t in tensors[1:]:
        if not isinstance(t, torch.Tensor):
            return False
        if t.device != device or t.dtype != dtype:
            return False
        if not t.is_contiguous() or t.ndim != ndim or t.numel() == 0:
            return False
        if t.shape[1:] != tail or t.is_neg() or t.is_conj():
            return False
    return True


def _launch_fast_cat(tensors, out):
    n = len(tensors)
    sizes = [t.numel() for t in tensors]
    offsets = []
    acc = 0
    for size in sizes:
        offsets.append(acc)
        acc += size
    max_size = max(sizes)
    extra = tensors[0]
    ptrs = list(tensors) + [extra] * (4 - n)
    while len(sizes) < 4:
        sizes.append(0)
        offsets.append(acc)
    if max_size >= 1024 * 1024:
        block = 2048 if out.element_size() >= 4 else 4096
    else:
        block = 1024
    grid = (triton.cdiv(max_size, block), n)
    with torch_device_fn.device(out.device):
        _cat_dim0_kernel[grid](
            ptrs[0],
            ptrs[1],
            ptrs[2],
            ptrs[3],
            out,
            sizes[0],
            sizes[1],
            sizes[2],
            sizes[3],
            offsets[0],
            offsets[1],
            offsets[2],
            offsets[3],
            BLOCK=block,
        )
    return out


def cat(A, dim=0):
    tensors = tuple(A)
    if not _generic_cat._needs_graph_op(tensors):
        if _can_use_fast_cat(tensors, dim):
            if not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
                logger.debug("GEMS_MTHREADS CAT")
                first = tensors[0]
                out_shape = (sum(t.shape[0] for t in tensors),) + tuple(first.shape[1:])
                out = torch.empty(out_shape, dtype=first.dtype, device=first.device)
                return _launch_fast_cat(tensors, out)
    return _generic_cat.cat(tensors, dim)


__all__ = ["cat"]
