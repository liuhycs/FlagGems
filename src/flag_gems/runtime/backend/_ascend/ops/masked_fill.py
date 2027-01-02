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

from flag_gems import runtime
from flag_gems.ops.masked_fill import _scalar_payload
from flag_gems.ops.masked_fill import masked_fill as _generic_masked_fill
from flag_gems.ops.masked_fill import masked_fill_ as _generic_masked_fill_
from flag_gems.utils import broadcastable_to, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("masked_fill"), key=["N"])
@triton.jit
def masked_fill_kernel(
    inp,
    expand_mask,
    value,
    out,
    N,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE_SUB: tl.constexpr,
):
    pid = ext.program_id(axis=0)
    base_offset = pid * BLOCK_SIZE

    # 计算需要处理的总块数
    num_sub_blocks = BLOCK_SIZE // BLOCK_SIZE_SUB

    # 循环处理每个子块
    for sub_block_idx in range(num_sub_blocks):
        # 计算当前子块的偏移量
        sub_offset = base_offset + sub_block_idx * BLOCK_SIZE_SUB
        offsets = sub_offset + tl.arange(0, BLOCK_SIZE_SUB)
        mask = offsets < N

        # 加载 input 和 mask
        input_vals = tl.load(inp + offsets, mask=mask, other=0)
        fill_mask_vals = tl.load(expand_mask + offsets, mask=mask, other=0).to(tl.int1)

        # 先写入原始输入
        tl.store(out + offsets, input_vals, mask=mask)

        # 再在需要填充的位置覆盖写入 value
        value_to_write = tl.full([BLOCK_SIZE_SUB], value, dtype=input_vals.dtype)
        overwrite_vals = tl.where(
            fill_mask_vals, value_to_write, tl.load(out + offsets, mask=mask, other=0)
        )
        tl.store(out + offsets, overwrite_vals, mask=mask)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("masked_fill"), key=["N"])
@triton.jit
def masked_fill_kernel_self(
    inp, expand_mask, value, N, BLOCK_SIZE: tl.constexpr, BLOCK_SIZE_SUB: tl.constexpr
):
    pid = ext.program_id(axis=0)
    base_offset = pid * BLOCK_SIZE

    # 计算需要处理的总块数
    num_sub_blocks = BLOCK_SIZE // BLOCK_SIZE_SUB

    # 循环处理每个子块
    for sub_block_idx in range(num_sub_blocks):
        # 计算当前子块的偏移量
        sub_offset = base_offset + sub_block_idx * BLOCK_SIZE_SUB
        offsets = sub_offset + tl.arange(0, BLOCK_SIZE_SUB)
        mask = offsets < N

        # 加载 expand_mask
        fill_mask = tl.load(expand_mask + offsets, mask=mask, other=0).to(tl.int1)

        # 构造写入的值：fill_mask==1 用 value，fill_mask==0 保留原值
        orig = tl.load(inp + offsets, mask=mask, other=0)
        value_vec = tl.full([BLOCK_SIZE_SUB], value, dtype=orig.dtype)
        result = tl.where(fill_mask, value_vec, orig)

        # 存储结果
        tl.store(inp + offsets, result, mask=mask)


def _fast_path_payload(inp, mask, value, *, inplace):
    """Validate inputs for the Ascend kernel; return None to use the generic path."""
    if inp.is_complex() or inp.dtype == torch.bool or inp.ndim == 0:
        return None
    if mask.dtype != torch.bool or mask.device != inp.device:
        return None
    if inp.is_conj() or inp.is_neg():
        return None
    if inplace:
        if not broadcastable_to(mask.shape, inp.shape):
            return None
        if not inp.is_contiguous():
            return None
    if torch.is_tensor(value):
        if value.ndim != 0 or value.is_complex() or value.dtype != inp.dtype:
            return None
        value = value.item()
    elif not isinstance(value, (int, float)):
        return None
    # Checked scalar conversion (overflow, negative-to-unsigned, etc.) matches
    # the generic implementation and ATen before any write.
    payload, fp64_bits = _scalar_payload(value, inp.dtype)
    if fp64_bits:
        return None
    return payload


def masked_fill(inp, mask, value):
    logger.debug("GEMS_ASCEND MASKED_FILL")
    payload = _fast_path_payload(inp, mask, value, inplace=False)
    if payload is None:
        # Complex dtypes, scalar tensors requiring checked conversion, lazy
        # views and other edge cases need the generic implementation.
        return _generic_masked_fill(inp, mask, value)

    # Functional masked_fill broadcast is mutual: the mask may expand the input.
    out_shape = torch.broadcast_shapes(inp.shape, mask.shape)
    if out_shape != inp.shape:
        inp = inp.expand(out_shape)
    inp = inp.contiguous()
    expand_mask = mask.to(torch.int).expand(out_shape).contiguous()
    out = torch.empty_like(inp, dtype=inp.dtype, device=inp.device)

    N = inp.numel()
    if N == 0:
        return out
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    masked_fill_kernel[grid](inp, expand_mask, payload, out, N)
    return out


def masked_fill_(inp, mask, value):
    logger.debug("GEMS_ASCEND MASKED_FILL_")
    payload = _fast_path_payload(inp, mask, value, inplace=True)
    if payload is None:
        return _generic_masked_fill_(inp, mask, value)

    expand_mask = mask.to(torch.int).expand(inp.shape).contiguous()

    N = inp.numel()
    if N == 0:
        return inp
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    masked_fill_kernel_self[grid](inp, expand_mask, payload, N)
    return inp
