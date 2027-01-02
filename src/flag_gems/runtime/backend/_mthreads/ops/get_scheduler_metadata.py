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

"""MThreads fast path for ``get_scheduler_metadata``.

The generic implementation stages the work through two Triton launches, a
device scalar that it synchronously reads back with ``.item()``, several
``torch.full`` / ``torch.zeros`` fills and a slice-copy of the split counts.
On MUSA each of those is a separate tiny launch (or a host stall), which
dominates the ~70us kernel-time budget of flash-attention scheduling.

This override keeps the exact same scheduling policy (the pure-Python block
sizing and split heuristics are imported from the generic module) but folds
all device work into a single Triton launch that writes the final metadata
buffer directly.  It is used when the call has no paged KV, no varlen KV and
no cross-attention extension (the common decode/prefill path); all other
configurations fall back to the generic implementation.
"""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flag_gems.deprecated.get_scheduler_metadata import (
    get_num_splits,
    get_optimal_block_mn,
    get_pack_gqa,
    get_pagedkv_tma,
)
from flag_gems.deprecated.get_scheduler_metadata import (
    get_scheduler_metadata as _generic_get_scheduler_metadata,
)
from flag_gems.deprecated.get_scheduler_metadata import (
    round_up_headdim,
    round_up_headdimv,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.device_info import get_device_capability, get_device_info

logger = logging.getLogger(__name__)

# Above this batch size a single-program loop over the batch is slower than
# the generic two-launch implementation.
_MAX_BATCH = 2048


@triton.jit
def _scheduler_meta_kernel(
    out_ptr,
    seqused_k_ptr,
    cu_seqlens_q_ptr,
    cu_seqlens_k_ptr,
    cu_seqlens_k_new_ptr,
    seqused_q_ptr,
    leftpad_k_ptr,
    batch,
    qhead_per_khead,
    max_seqlen_q,
    max_seqlen_k_new,
    num_head,
    num_sm,
    num_splits_static,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_B: tl.constexpr,
    HAS_CU_SEQLENS_Q: tl.constexpr,
    HAS_CU_SEQLENS_K: tl.constexpr,
    HAS_SEQUSED_Q: tl.constexpr,
    HAS_LEFT_PAD: tl.constexpr,
    HAS_K_NEW: tl.constexpr,
    HAS_CU_SEQLENS_K_NEW: tl.constexpr,
    USE_DYNAMIC_SPLIT: tl.constexpr,
    HAS_SEM: tl.constexpr,
):
    # Single program: walk the batch in BLOCK_B chunks computing block counts
    # and the global total, then derive the per-sequence split counts.
    total = tl.zeros((1,), dtype=tl.int32)
    b0 = 0
    while b0 < batch:
        b_offs = b0 + tl.arange(0, BLOCK_B)
        mask = b_offs < batch

        if HAS_SEQUSED_Q:
            q_len = tl.load(seqused_q_ptr + b_offs, mask=mask, other=0)
        elif HAS_CU_SEQLENS_Q:
            cur = tl.load(cu_seqlens_q_ptr + b_offs, mask=mask, other=0)
            nxt = tl.load(cu_seqlens_q_ptr + b_offs + 1, mask=mask, other=0)
            q_len = nxt - cur
        else:
            q_len = tl.full([BLOCK_B], max_seqlen_q, dtype=tl.int32)
        q_len = q_len * qhead_per_khead
        m_blocks = (q_len + BLOCK_M - 1) // BLOCK_M

        k_len = tl.load(seqused_k_ptr + b_offs, mask=mask, other=0)
        if HAS_LEFT_PAD:
            k_len = k_len - tl.load(leftpad_k_ptr + b_offs, mask=mask, other=0)
        if HAS_K_NEW:
            if HAS_CU_SEQLENS_K_NEW:
                cur_new = tl.load(cu_seqlens_k_new_ptr + b_offs, mask=mask, other=0)
                nxt_new = tl.load(cu_seqlens_k_new_ptr + b_offs + 1, mask=mask, other=0)
                k_len = k_len + (nxt_new - cur_new)
            else:
                k_len = k_len + max_seqlen_k_new
        n_blocks = (k_len + BLOCK_N - 1) // BLOCK_N

        total = total + tl.sum(
            tl.where(mask, m_blocks * n_blocks, 0).to(tl.int32), axis=0
        )
        b0 += BLOCK_B

    total_blocks = tl.sum(total, axis=0)

    if HAS_SEM:
        tl.store(out_ptr, 0)

    if not USE_DYNAMIC_SPLIT:
        return

    blocks_per_sm_float = tl.ceil(total_blocks * 1.1 * num_head / num_sm)
    blocks_per_sm = blocks_per_sm_float.to(tl.int32)
    blocks_per_sm = tl.maximum(1, blocks_per_sm)

    out_off = 1 if HAS_SEM else 0
    b0 = 0
    while b0 < batch:
        b_offs = b0 + tl.arange(0, BLOCK_B)
        mask = b_offs < batch
        k_len = tl.load(seqused_k_ptr + b_offs, mask=mask, other=0)
        if HAS_LEFT_PAD:
            k_len = k_len - tl.load(leftpad_k_ptr + b_offs, mask=mask, other=0)
        if HAS_K_NEW:
            if HAS_CU_SEQLENS_K_NEW:
                cur_new = tl.load(cu_seqlens_k_new_ptr + b_offs, mask=mask, other=0)
                nxt_new = tl.load(cu_seqlens_k_new_ptr + b_offs + 1, mask=mask, other=0)
                k_len = k_len + (nxt_new - cur_new)
            else:
                k_len = k_len + max_seqlen_k_new
        n_blocks = (k_len + BLOCK_N - 1) // BLOCK_N
        num_splits = (n_blocks + blocks_per_sm - 1) // blocks_per_sm
        num_splits = tl.minimum(num_splits, num_splits_static)
        num_splits = tl.maximum(1, num_splits)
        tl.store(out_ptr + out_off + b_offs, num_splits, mask=mask)
        b0 += BLOCK_B


def _is_fast(ctx):
    return (
        ctx["max_seqlen_k_new"] == 0
        and ctx["page_size"] is None
        and ctx["leftpad_k"] is None
        and ctx["cu_seqlens_k"] is None
        and ctx["batch_size"] <= _MAX_BATCH
        and ctx["seqused_k"].device.type == "musa"
    )


def get_scheduler_metadata(
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads: int,
    num_heads_k: int,
    headdim: int,
    headdim_v: int,
    qkv_dtype: torch.dtype,
    seqused_k: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    page_size: Optional[int] = None,
    max_seqlen_k_new: int = 0,
    is_causal: bool = False,
    window_size_left: int = -1,
    window_size_right: int = -1,
    has_softcap: bool = False,
    num_splits: int = 0,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
) -> torch.Tensor:
    logger.debug("GEMS_MTHREADS GET_SCHEDULER_METADATA")
    device = seqused_k.device
    dtype = torch.int32

    supported_dtypes = (torch.half, torch.bfloat16)
    assert (
        qkv_dtype in supported_dtypes
    ), "FlashAttention only supports fp16 and bf16 data type"
    assert (
        num_heads % num_heads_k == 0
    ), "Number of heads in key/value must divide number of heads in query"

    ctx = dict(
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_heads=num_heads,
        num_heads_k=num_heads_k,
        headdim=headdim,
        headdim_v=headdim_v,
        qkv_dtype=qkv_dtype,
        seqused_k=seqused_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cu_seqlens_k_new=cu_seqlens_k_new,
        seqused_q=seqused_q,
        leftpad_k=leftpad_k,
        page_size=page_size,
        max_seqlen_k_new=max_seqlen_k_new,
        is_causal=is_causal,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        has_softcap=has_softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        sm_margin=sm_margin,
    )
    if not _is_fast(ctx):
        return _generic_get_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            num_heads=num_heads,
            num_heads_k=num_heads_k,
            headdim=headdim,
            headdim_v=headdim_v,
            qkv_dtype=qkv_dtype,
            seqused_k=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            cu_seqlens_k_new=cu_seqlens_k_new,
            seqused_q=seqused_q,
            leftpad_k=leftpad_k,
            page_size=page_size,
            max_seqlen_k_new=max_seqlen_k_new,
            is_causal=is_causal,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            has_softcap=has_softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
        )

    # --- Scalar policy, identical to the generic implementation ------------
    effective_window_left = window_size_left if window_size_left >= 0 else -1
    effective_window_right = window_size_right
    if effective_window_left >= max_seqlen_k - 1:
        effective_window_left = -1
    if effective_window_right >= max_seqlen_q - 1:
        effective_window_right = -1
    effective_is_causal = is_causal
    if (
        max_seqlen_q == 1
        and effective_window_left == -1
        and effective_window_right == -1
    ):
        if (headdim <= 64 or headdim > 128) or page_size is None:
            effective_is_causal = False
    if effective_is_causal:
        effective_window_right = 0
    final_is_causal = effective_window_left < 0 and effective_window_right == 0
    final_is_local = (
        effective_window_left >= 0 or effective_window_right >= 0
    ) and not final_is_causal

    major, minor = get_device_capability()
    arch = major * 10 + minor
    num_sm = get_device_info().sm_count - sm_margin
    softcap = 1.0 if has_softcap else 0.0
    element_size = qkv_dtype.itemsize
    has_page_table = page_size is not None
    d_rounded = round_up_headdim(headdim)
    dv_rounded = round_up_headdimv(headdim_v)

    pagedkv_tma = get_pagedkv_tma(
        arch=arch,
        page_size=page_size if page_size is not None else 1,
        has_page_table=has_page_table,
        leftpad_k=leftpad_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k_new=max_seqlen_k_new,
        num_heads=num_heads,
        num_heads_k=num_heads_k,
        d_rounded=d_rounded,
        dv_rounded=dv_rounded,
        is_causal=final_is_causal,
        is_local=final_is_local,
        element_size=element_size,
        softcap=has_softcap,
    )
    blockM, blockN = get_optimal_block_mn(
        device=device,
        headdim=headdim,
        headdim_v=headdim_v,
        is_causal=final_is_causal,
        is_local=final_is_local,
        has_softcap=has_softcap,
        element_size=element_size,
        paged_kv=has_page_table,
        pagedkv_tma=pagedkv_tma,
    )
    varlen_q_flag = cu_seqlens_q is not None or seqused_q is not None
    pack_gqa = (
        pack_gqa
        if pack_gqa is not None
        else get_pack_gqa(
            arch=arch,
            has_page_table=has_page_table,
            pagedkv_tma=pagedkv_tma,
            num_splits=num_splits,
            num_heads=num_heads,
            num_heads_k=num_heads_k,
            varlen_q=varlen_q_flag,
            seqlen_q=max_seqlen_q,
            d_rounded=d_rounded,
            dv_rounded=dv_rounded,
            is_causal=final_is_causal,
            is_local=final_is_local,
            element_size=element_size,
            softcap=has_softcap,
        )
    )
    qhead_per_khead = (
        1 if not pack_gqa else (num_heads + num_heads_k - 1) // num_heads_k
    )
    num_head_k = num_heads_k if pack_gqa else num_heads

    use_dynamic_split = batch_size <= 992

    if num_splits <= 0:
        is_fp16 = qkv_dtype == torch.float16
        is_bf16 = qkv_dtype == torch.bfloat16
        if not (is_fp16 or is_bf16):
            raise ValueError(
                f"不支持的数据类型: {qkv_dtype}. FlashAttention只支持: torch.float16, torch.bfloat16"
            )
        eff_num_splits = get_num_splits(
            batch_size=batch_size,
            num_heads=num_heads,
            num_heads_k=num_heads_k,
            headdim=headdim,
            headdim_v=headdim_v,
            d_rounded=d_rounded,
            dv_rounded=dv_rounded,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_k_new=max_seqlen_k_new,
            arch=arch,
            num_sm=num_sm,
            is_causal=final_is_causal,
            is_local=final_is_local,
            has_softcap=softcap,
            is_varlen=True,
            has_page_table=has_page_table,
            pack_gqa=pack_gqa,
            window_size_left=effective_window_left,
            window_size_right=effective_window_right,
            element_size=element_size,
            use_dynamic_split=use_dynamic_split,
        )
    else:
        eff_num_splits = num_splits

    eff_num_splits = min(eff_num_splits, 256, num_sm)
    pack_gqa = True if eff_num_splits > 1 else pack_gqa
    qhead_per_khead = (
        1 if not pack_gqa else (num_heads + num_heads_k - 1) // num_heads_k
    )
    num_head_k = num_heads_k if pack_gqa else num_heads

    # The generic implementation recomputes the tile sizes after eff_num_splits
    # is known, with varlen_and_split tied to whether splitting is enabled.  The
    # pass-1 kernel therefore uses this second tile size; mirror it so the
    # dynamic split counts match exactly.
    if arch >= 90:
        from flag_gems.deprecated.get_scheduler_metadata import (
            tile_size_fwd_sm90 as _tile90,
        )
        from flag_gems.deprecated.get_scheduler_metadata import use_one_mma_wg

        uomw = use_one_mma_wg(
            arch=arch,
            headdim=headdim,
            seqlen_q=max_seqlen_q,
            pack_gqa=pack_gqa,
            num_heads=num_heads,
            num_heads_k=num_heads_k,
        )
        blockM, blockN = _tile90(
            headdim=round_up_headdim(headdim),
            headdim_v=round_up_headdimv(headdim_v),
            is_causal=final_is_causal,
            is_local=final_is_local,
            element_size=element_size,
            v_colmajor=False,
            paged_kv_non_TMA=(has_page_table and not pagedkv_tma),
            softcap=has_softcap,
            use_one_mma_wg=uomw,
        )
    else:
        blockM, blockN = get_optimal_block_mn(
            device=device,
            headdim=headdim,
            headdim_v=headdim_v,
            is_causal=final_is_causal,
            is_local=final_is_local,
            has_softcap=has_softcap,
            element_size=element_size,
            paged_kv=has_page_table,
            pagedkv_tma=pagedkv_tma,
            varlen_and_split=(eff_num_splits > 1),
            append_kv=(max_seqlen_k_new > 0),
        )

    scheduler_needs_semaphore = arch >= 90 or eff_num_splits > 1
    alloc_size = int(scheduler_needs_semaphore) + (int(use_dynamic_split) * batch_size)
    if alloc_size <= 0:
        return torch.empty((0,), dtype=dtype, device=device)

    out = torch.empty(alloc_size, dtype=dtype, device=device)
    BLOCK_B = 128
    with torch_device_fn.device(device):
        _scheduler_meta_kernel[(1,)](
            out,
            seqused_k,
            cu_seqlens_q,
            cu_seqlens_k,
            cu_seqlens_k_new,
            seqused_q,
            leftpad_k,
            batch_size,
            qhead_per_khead,
            max_seqlen_q,
            max_seqlen_k_new,
            num_head_k,
            num_sm,
            eff_num_splits,
            BLOCK_M=blockM,
            BLOCK_N=blockN,
            BLOCK_B=BLOCK_B,
            HAS_CU_SEQLENS_Q=cu_seqlens_q is not None,
            HAS_CU_SEQLENS_K=cu_seqlens_k is not None,
            HAS_SEQUSED_Q=seqused_q is not None,
            HAS_LEFT_PAD=leftpad_k is not None,
            HAS_K_NEW=False,
            HAS_CU_SEQLENS_K_NEW=False,
            USE_DYNAMIC_SPLIT=use_dynamic_split,
            HAS_SEM=scheduler_needs_semaphore,
            num_warps=4,
        )
    return out
