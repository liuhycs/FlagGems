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

"""MThreads (MUSA) specialization of scaled dot-product attention.

The MUSA PyTorch build ships a MuDNN flash-attention kernel exposed as
``aten::_scaled_dot_product_attention_flash_musa``.  It is the same kernel
``torch.nn.functional.scaled_dot_product_attention`` dispatches to when its
flash backend is enabled, and it supports forward and backward, GQA/MQA,
causal masking and broadcast attention masks for float16/bfloat16 inputs.
On MTT S5000 it is roughly 5-6x faster than the generic FlagGems Triton
kernel for typical prefill shapes (the native kernel keeps the softmax
inside SRAM and uses the tensor-core path).

This module routes eligible calls to the native kernel and keeps the generic
FlagGems Triton implementation (``flag_gems.ops.attention``) as the fallback
for anything the native kernel does not handle: other dtypes, empty tensors,
unsupported mask layouts, or explicit ``scale=0`` (which MuDNN treats as
unset).
"""

import logging
import math

import torch

from flag_gems.ops.attention import (
    scaled_dot_product_attention as _generic_scaled_dot_product_attention,
)
from flag_gems.ops.attention import (
    scaled_dot_product_attention_forward as _generic_scaled_dot_product_attention_forward,
)

logger = logging.getLogger(__name__)

# ``scaled_dot_product_attention_forward`` returns the log-sum-exp in log2
# base while the native kernel reports it in natural-log base.
_LOG2E = 1.0 / math.log(2.0)

try:
    _native_flash_sdpa = torch.ops.aten._scaled_dot_product_attention_flash_musa.default
except (AttributeError, RuntimeError):  # pragma: no cover - older torch_musa
    _native_flash_sdpa = None


def _native_mask_supported(attn_mask, query, key):
    """Whether the native MuDNN flash kernel accepts ``attn_mask``.

    The native kernel only accepts boolean or query-dtype floating masks in
    the ``[L, S]`` 2D form or an expandable 4D form whose last (key) axis is
    not broadcast.  3D masks, the ``[N, S]`` key-padding form and masks with
    a different floating dtype are rejected by MuDNN.
    """
    if attn_mask.device != query.device:
        return False
    if attn_mask.dtype != torch.bool and attn_mask.dtype != query.dtype:
        return False
    q_len, kv_len = query.shape[2], key.shape[2]
    if attn_mask.ndim == 2:
        return tuple(attn_mask.shape) == (q_len, kv_len)
    if attn_mask.ndim == 4:
        mask_shape = attn_mask.shape
        if mask_shape[3] != kv_len:
            return False
        batch, heads = query.shape[0], query.shape[1]
        return (
            mask_shape[0] in (1, batch)
            and mask_shape[1] in (1, heads)
            and mask_shape[2] in (1, q_len)
        )
    return False


def _can_use_native_flash(
    query,
    key,
    value,
    attn_mask,
    dropout_p,
    is_causal,
    scale,
    enable_gqa,
    needs_grad,
):
    if _native_flash_sdpa is None:
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    dtype = query.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    if key.dtype != dtype or value.dtype != dtype:
        return False
    if query.device.type != "musa":
        return False
    if key.device != query.device or value.device != query.device:
        return False
    if dropout_p != 0.0:
        return False
    if scale is not None:
        if not isinstance(scale, (int, float)) or scale == 0.0:
            return False
    batch, q_heads, q_len, head_dim = query.shape
    kv_batch, kv_heads, kv_len, kv_head_dim = key.shape
    if (
        batch == 0
        or q_heads == 0
        or q_len == 0
        or kv_batch != batch
        or kv_heads == 0
        or kv_len == 0
    ):
        return False
    if value.shape != key.shape:
        return False
    if head_dim != kv_head_dim or head_dim == 0 or head_dim > 512:
        return False
    if enable_gqa:
        if q_heads % kv_heads != 0:
            return False
    elif q_heads != kv_heads:
        return False
    if is_causal and attn_mask is not None:
        return False
    if attn_mask is not None:
        if attn_mask.requires_grad:
            return False
        if not _native_mask_supported(attn_mask, query, key):
            return False
        # MuDNN's masked flash backward rejects head dimensions above 256.
        if needs_grad and head_dim > 256:
            return False
    return True


def scaled_dot_product_attention_forward(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    logger.debug("GEMS_MTHREADS SCALED_DOT_PRODUCT_ATTENTION_FORWARD")
    needs_grad = torch.is_grad_enabled() and (
        query.requires_grad or key.requires_grad or value.requires_grad
    )
    if _can_use_native_flash(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
        needs_grad,
    ):
        output, logsumexp, _, _ = (
            _native_flash_sdpa(  # allow-torch-compute: MUSA MuDNN flash kernel
                query, key, value, attn_mask, dropout_p, is_causal, False, scale=scale
            )
        )
        return output, logsumexp * _LOG2E
    return _generic_scaled_dot_product_attention_forward(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
    )


def scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    logger.debug("GEMS_MTHREADS SCALED_DOT_PRODUCT_ATTENTION")
    needs_grad = torch.is_grad_enabled() and (
        query.requires_grad or key.requires_grad or value.requires_grad
    )
    if _can_use_native_flash(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
        needs_grad,
    ):
        output, _, _, _ = (
            _native_flash_sdpa(  # allow-torch-compute: MUSA MuDNN flash kernel
                query, key, value, attn_mask, dropout_p, is_causal, False, scale=scale
            )
        )
        return output
    return _generic_scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
    )
