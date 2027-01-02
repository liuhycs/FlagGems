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
from typing import Optional

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.arange import _prepare_arange_args
from flag_gems.ops.arange import arange_start as default_arange_start
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

device_ = runtime.device

_SUPPORTED_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int32,
    torch.int64,
}
# Use a fixed configuration instead of an autotuner: the autotuner was choosing
# the smallest BLOCK_SIZE (256) on this backend, which leaves the store
# pipeline under-filled and costs ~3x on large tensors.  BLOCK=2048, warps=4
# saturates the MUSA memory pipeline for every benchmark size (small sizes are
# launch-bound either way).
_BLOCK = 2048
_NUM_WARPS = 4
# `int32` offsets cap each grid dimension comfortably; the grid limit is far
# above the 2**31-1 element ceiling of a 32-bit offset.  For larger outputs
# (rare, and bounded by memory anyway) fall back to the generic op which uses
# 64-bit offsets.
_I32_LIMIT = 1 << 31


@triton.jit(do_not_specialize=["start", "step"])
def arange_kernel(
    out_ptr,
    start,
    step,
    n_elements,
    IS_FLOAT: tl.constexpr,
    USE_INT64: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if USE_INT64:
        offsets = offsets.to(tl.int64)
        n_elements = tl.full((1,), n_elements, tl.int64)
    else:
        n_elements = tl.full((1,), n_elements, tl.int32)
    mask = offsets < n_elements

    if IS_FLOAT:
        idx = offsets.to(tl.float32)
        step_val = tl.full((1,), step, tl.float32)
        start_val = tl.full((1,), start, tl.float32)
        values = tl.fma(idx, step_val, start_val)
    else:
        value_dtype = tl.int64 if USE_INT64 else tl.int32
        idx = offsets.to(value_dtype)
        step_val = tl.full((1,), step, value_dtype)
        start_val = tl.full((1,), start, value_dtype)
        values = start_val + idx * step_val

    tl.store(out_ptr + offsets, values, mask=mask)


def _normalize_scalar(value):
    if isinstance(value, torch.Tensor):
        return value.item()
    return value


def _use_triton(dtype: torch.dtype, device: torch.device, size: int) -> bool:
    if device.type != "musa":
        return False
    if dtype not in _SUPPORTED_DTYPES:
        return False
    if size <= 0 or size > _I32_LIMIT:
        return False
    return True


def _launch_triton_kernel(
    out: torch.Tensor,
    start,
    step,
    size: int,
    *,
    is_float_dtype: bool,
    use_int64: bool,
):
    grid = (triton.cdiv(size, _BLOCK),)
    with torch_device_fn.device(out.device):
        arange_kernel[grid](
            out,
            start,
            step,
            size,
            IS_FLOAT=is_float_dtype,
            USE_INT64=use_int64,
            BLOCK_SIZE=_BLOCK,
            num_warps=_NUM_WARPS,
            num_stages=1,
        )
    return out


def arange_start(
    start,
    end,
    step=1,
    *,
    dtype: Optional[torch.dtype] = None,
    layout=None,
    device=None,
    pin_memory: Optional[bool] = None,
):
    logger.debug("GEMS_MTHREADS ARANGE")
    start = _normalize_scalar(start)
    end = _normalize_scalar(end)
    step = _normalize_scalar(step)

    original_start, original_end, original_step = start, end, step
    start, end, step, size, dtype = _prepare_arange_args(start, end, step, dtype)
    if pin_memory is None:
        pin_memory = False
    if device is None:
        device = torch.device(device_.name)
    else:
        device = torch.device(device)

    is_float_dtype = dtype.is_floating_point
    use_int64 = dtype == torch.int64

    if not _use_triton(dtype, device, size):
        return default_arange_start(
            original_start,
            original_end,
            original_step,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
        )

    result = torch.empty((size,), device=device, dtype=dtype, pin_memory=pin_memory)
    return _launch_triton_kernel(
        result,
        start,
        step,
        size,
        is_float_dtype=is_float_dtype,
        use_int64=use_int64,
    )


def arange(
    end,
    *,
    dtype: Optional[torch.dtype] = None,
    layout=None,
    device=None,
    pin_memory: Optional[bool] = None,
):
    logger.debug("GEMS_MTHREADS ARANGE")
    return arange_start(
        0,
        end,
        1,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
    )
