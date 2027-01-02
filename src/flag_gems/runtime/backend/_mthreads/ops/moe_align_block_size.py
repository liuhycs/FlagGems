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

"""MThreads fast path for ``moe_align_block_size`` / ``moe_align_block_size_triton``.

The generic implementation runs four atomic/scan stages over one program per
expert with a global ``tokens_cnts`` matrix; on MUSA the atomics and the
serial per-program loops dominate (millisecond-scale launches for the
benchmark shapes).  This override replaces it with an atomic-free, sort-based
pipeline of three kernels:

  _moe_prep_kernel    per token tile: sentinel fill, sort (expert, lane),
                      local rank and per-expert token counts into a partial
                      [E, nblk] matrix.
  _moe_scan_kernel    per expert: exclusive scan over tiles -> per-tile
                      offsets and total count.
  _moe_scatter_kernel per token tile: recompute the aligned expert prefix
                      from the counts, scatter each token to its padded slot
                      and write the expert id of its output block.

Each kernel is launched through a cached ``CompiledKernel`` when the plain
ABI is available, which removes the ~15us Python dispatch overhead of a Triton
JIT call per launch (three launches per call otherwise dominate small shapes).

Cases outside the fast-path envelope (large expert counts, non-int32 ids,
non-contiguous inputs) fall back to the generic implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.deprecated.moe_align_block_size import (
    moe_align_block_size as _generic_moe_align_block_size,
)
from flag_gems.deprecated.moe_align_block_size import (
    moe_align_block_size_triton as _generic_moe_align_block_size_triton,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Upper bound on experts for the vectorized sort/prefix kernels.  Larger expert
# counts would need oversized buffers and the generic path stays reasonable.
_MAX_EXPERTS = 1024
_I32_MAX = torch.iinfo(torch.int32).max

_STREAM_FN = None
_CK_CACHE = {}


def _stream(dev):
    global _STREAM_FN
    fn = _STREAM_FN
    if fn is None:
        fn = _STREAM_FN = triton.runtime.driver.active.get_current_stream
    return fn(dev)


def _fast_ok(ck, nargs):
    """True when a CompiledKernel can be launched with the plain ABI."""
    try:
        runner = ck.run
    except Exception:  # noqa: BLE001
        return False
    if getattr(runner, "user_arg_count", None) != nargs:
        return False
    return not getattr(runner, "_needs_runtime_expansion", True)


@triton.jit
def _max_fn(a, b):
    return tl.maximum(a, b)


@triton.jit
def _min_fn(a, b):
    return tl.minimum(a, b)


@triton.jit(
    do_not_specialize=["n_elements", "num_experts", "numel_sorted", "numel_expert"]
)
def _moe_prep_kernel(
    ids_ptr,
    partial_ptr,  # [E_PAD, NBLK_PAD]
    rank_ptr,  # [NBLK_PAD * TILE]
    sorted_tok_ptr,
    expert_ids_ptr,
    n_elements,
    num_experts,
    numel_sorted,
    numel_expert,
    E_PAD: tl.constexpr,
    NBLK_PAD: tl.constexpr,
    TILE: tl.constexpr,
    FILL_BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    nblk = tl.num_programs(0)

    # Fill the output buffers with their sentinel values: `numel` (padding
    # token) in sorted_token_ids and -1 in expert_ids.  Split the ranges over
    # all programs so the fill is parallel with the token work below.
    fb = tl.arange(0, FILL_BLOCK)
    idx = t * FILL_BLOCK + fb
    limit = tl.maximum(numel_sorted, numel_expert)
    while tl.min(idx, axis=0) < limit:
        tl.store(
            sorted_tok_ptr + idx,
            tl.full((FILL_BLOCK,), n_elements, tl.int32),
            mask=idx < numel_sorted,
        )
        tl.store(
            expert_ids_ptr + idx,
            tl.full((FILL_BLOCK,), -1, tl.int32),
            mask=idx < numel_expert,
        )
        idx += nblk * FILL_BLOCK

    e_ar = tl.arange(0, E_PAD)
    # Clear this tile's column of the partial-count matrix; only this program
    # writes to column `t`, so the zero store and the counts below are ordered.
    tl.store(partial_ptr + e_ar * NBLK_PAD + t, tl.zeros((E_PAD,), tl.int32))

    lane = tl.arange(0, TILE)
    offs = t * TILE + lane
    m = offs < n_elements
    ids = tl.load(ids_ptr + offs, mask=m, other=-1)
    valid = m & (ids >= 0) & (ids < num_experts)
    safe = tl.where(valid, ids, 0)

    # Sort by (expert, lane) to obtain the per-expert run-length encoding of
    # the tile.  Padding lanes sort past every valid expert.
    key = tl.where(valid, safe * TILE + lane, E_PAD * TILE)
    s = tl.sort(key)
    vs = s < E_PAD * TILE
    s_lane = s % TILE
    s_exp = tl.where(vs, s // TILE, E_PAD)
    prev = tl.gather(s_exp, tl.maximum(lane - 1, 0), 0)
    nxt = tl.gather(s_exp, tl.minimum(lane + 1, TILE - 1), 0)
    is_start = vs & ((lane == 0) | (s_exp != prev))
    is_end = vs & ((lane == TILE - 1) | (s_exp != nxt))

    # Local rank within (tile, expert) = index in sorted order minus group start.
    gs = tl.associative_scan(tl.where(is_start, lane, 0), 0, _max_fn)
    rank = lane - gs
    tl.store(rank_ptr + t * TILE + s_lane, rank, mask=vs)

    # Group counts: reverse min-scan of group endings yields each group's end.
    rev_end = tl.associative_scan(
        tl.where(is_end, lane, TILE), 0, _min_fn, reverse=True
    )
    cnt = rev_end - lane + 1
    tl.store(partial_ptr + s_exp * NBLK_PAD + t, cnt, mask=is_start)


@triton.jit(do_not_specialize=["nblk"])
def _moe_scan_kernel(
    partial_ptr,  # [E_PAD, NBLK_PAD]
    tile_off_ptr,  # [E_PAD, NBLK_PAD]
    counts_ptr,  # [E_PAD]
    nblk,
    NBLK_PAD: tl.constexpr,
):
    e = tl.program_id(0)
    ar = tl.arange(0, NBLK_PAD)
    m = ar < nblk
    x = tl.load(partial_ptr + e * NBLK_PAD + ar, mask=m, other=0)
    excl = tl.cumsum(x, axis=0) - x
    tl.store(tile_off_ptr + e * NBLK_PAD + ar, excl, mask=m)
    tl.store(counts_ptr + e, tl.sum(x, axis=0))


@triton.jit(do_not_specialize=["n_elements", "num_experts", "block_size"])
def _moe_scatter_kernel(
    topk_ids_ptr,
    rank_ptr,
    counts_ptr,
    tile_off_ptr,
    sorted_tok_ptr,
    expert_ids_ptr,
    total_ptr,
    n_elements,
    num_experts,
    block_size,
    E_PAD: tl.constexpr,
    NBLK_PAD: tl.constexpr,
    TILE: tl.constexpr,
):
    t = tl.program_id(0)

    # Recompute the aligned expert prefix from the per-expert counts: the
    # vector is short (E_PAD) so every program can do it locally instead of
    # launching a separate prefix kernel.
    e_ar = tl.arange(0, E_PAD)
    em = e_ar < num_experts
    c = tl.load(counts_ptr + e_ar, mask=em, other=0)
    aligned = tl.where(em, ((c + block_size - 1) // block_size) * block_size, 0)
    base_all = tl.cumsum(aligned, axis=0) - aligned
    if t == 0:
        tl.store(total_ptr, tl.sum(aligned, axis=0))

    offs = t * TILE + tl.arange(0, TILE)
    m = offs < n_elements
    ids = tl.load(topk_ids_ptr + offs, mask=m, other=-1)
    valid = m & (ids >= 0) & (ids < num_experts)
    rank = tl.load(rank_ptr + offs, mask=valid, other=0)
    safe = tl.where(valid, ids, 0)
    base_e = tl.gather(base_all, safe, 0)
    off_e = tl.load(tile_off_ptr + safe * NBLK_PAD + t, mask=valid, other=0)
    dst = base_e + off_e + rank
    tl.store(sorted_tok_ptr + dst, offs, mask=valid)
    # Every token writes its block's expert id.  All tokens of a block share
    # the same expert, so the redundant stores write identical values.
    tl.store(expert_ids_ptr + dst // block_size, safe, mask=valid)


def _align_bits(args):
    # Triton specializes pointer arguments on 16-byte alignment; keep the
    # cache key in sync because a cached CompiledKernel bypasses the JIT's
    # own specialization check.
    return tuple(
        int(a.data_ptr() % 16 == 0) if isinstance(a, torch.Tensor) else -1 for a in args
    )


def _launch(key, kernel, pos_args, const_kwargs, grid, dev):
    """Launch through a cached CompiledKernel when possible."""
    key = key + (_align_bits(pos_args),)
    entry = _CK_CACHE.get(key)
    if entry is None:
        try:
            ck = kernel.warmup(*pos_args, grid=grid, num_warps=4, **const_kwargs)
            ck_args = tuple(pos_args) + tuple(const_kwargs.values())
            if _fast_ok(ck, len(ck_args)):
                entry = (ck, ck_args)
            else:
                entry = False
        except Exception:  # noqa: BLE001
            entry = False
        _CK_CACHE[key] = entry
    if entry is False:
        return False
    ck, ck_args = entry
    n_pos = len(pos_args)
    launch_args = tuple(pos_args) + ck_args[n_pos:]
    ck.run(
        grid[0],
        1,
        1,
        _stream(dev),
        ck.function,
        ck.packed_metadata,
        None,
        None,
        None,
        *launch_args,
    )
    return True


def _fast_enabled(topk_ids, num_experts, block_size):
    if topk_ids.device.type != "musa":
        return False
    if topk_ids.dtype != torch.int32:
        return False
    if not topk_ids.is_contiguous():
        return False
    if not (1 <= num_experts <= _MAX_EXPERTS):
        return False
    if block_size <= 0:
        return False
    if topk_ids.numel() > _I32_MAX // 2:
        return False
    return True


def _tile_for(n):
    if n <= 16384:
        return 64
    if n <= 32768:
        return 128
    return 256


def _run_fast(
    topk_ids,
    num_experts,
    block_size,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_pad,
):
    device = topk_ids.device
    dev = device.index or 0
    n = topk_ids.numel()
    n_sorted = sorted_token_ids.numel()
    n_expert = expert_ids.numel()
    e_pad = triton.next_power_of_2(max(num_experts, 16))
    tile = _tile_for(n)
    nblk = max(1, triton.cdiv(n, tile))
    nblk_pad = triton.next_power_of_2(max(nblk, 2))
    fill_block = 1024
    sizes = [
        e_pad * nblk_pad,  # partial
        e_pad * nblk_pad,  # tile_off
        e_pad,  # counts
        nblk * tile,  # rank
    ]
    scratch = torch.empty(sum(sizes), dtype=torch.int32, device=device)
    o = 0
    partial = scratch[o : o + sizes[0]]
    o += sizes[0]
    tile_off = scratch[o : o + sizes[1]]
    o += sizes[1]
    counts = scratch[o : o + sizes[2]]
    o += sizes[2]
    rank = scratch[o : o + sizes[3]]

    with torch_device_fn.device(device):
        ok1 = _launch(
            ("prep", dev, e_pad, nblk_pad, tile),
            _moe_prep_kernel,
            (
                topk_ids,
                partial,
                rank,
                sorted_token_ids,
                expert_ids,
                n,
                num_experts,
                n_sorted,
                n_expert,
            ),
            {
                "E_PAD": e_pad,
                "NBLK_PAD": nblk_pad,
                "TILE": tile,
                "FILL_BLOCK": fill_block,
            },
            (nblk,),
            dev,
        )
        ok2 = _launch(
            ("scan", dev, nblk_pad),
            _moe_scan_kernel,
            (partial, tile_off, counts, nblk),
            {"NBLK_PAD": nblk_pad},
            (num_experts,),
            dev,
        )
        ok3 = _launch(
            ("scatter", dev, e_pad, nblk_pad, tile),
            _moe_scatter_kernel,
            (
                topk_ids,
                rank,
                counts,
                tile_off,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_pad,
                n,
                num_experts,
                block_size,
            ),
            {
                "E_PAD": e_pad,
                "NBLK_PAD": nblk_pad,
                "TILE": tile,
            },
            (nblk,),
            dev,
        )
        if not (ok1 and ok2 and ok3):
            _moe_prep_kernel[(nblk,)](
                topk_ids,
                partial,
                rank,
                sorted_token_ids,
                expert_ids,
                n,
                num_experts,
                n_sorted,
                n_expert,
                E_PAD=e_pad,
                NBLK_PAD=nblk_pad,
                TILE=tile,
                FILL_BLOCK=fill_block,
                num_warps=4,
            )
            _moe_scan_kernel[(num_experts,)](
                partial, tile_off, counts, nblk, NBLK_PAD=nblk_pad, num_warps=4
            )
            _moe_scatter_kernel[(nblk,)](
                topk_ids,
                rank,
                counts,
                tile_off,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_pad,
                n,
                num_experts,
                block_size,
                E_PAD=e_pad,
                NBLK_PAD=nblk_pad,
                TILE=tile,
                num_warps=4,
            )


def moe_align_block_size_triton(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    """Fill ``sorted_token_ids`` / ``expert_ids`` / ``num_tokens_post_pad``."""
    logger.debug("GEMS_MTHREADS MOE_ALIGN_BLOCK_SIZE_TRITON")
    if (
        _fast_enabled(topk_ids, num_experts, block_size)
        and sorted_token_ids.dtype == torch.int32
        and expert_ids.dtype == torch.int32
        and sorted_token_ids.is_contiguous()
        and expert_ids.is_contiguous()
    ):
        _run_fast(
            topk_ids,
            num_experts,
            block_size,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
        )
        return
    return _generic_moe_align_block_size_triton(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
    )


def _round_up(x, y):
    return ((x + y - 1) // y) * y


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map=None,
    pad_sorted_ids: bool = False,
):
    logger.debug("GEMS_MTHREADS MOE_ALIGN_BLOCK_SIZE")
    if (
        expert_map is None
        and not pad_sorted_ids
        and _fast_enabled(topk_ids, num_experts, block_size)
    ):
        max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
        sorted_ids = torch.empty(
            (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
        )
        max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
        expert_ids = torch.empty(
            (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
        )
        num_tokens_post_pad = torch.empty(
            (1,), dtype=torch.int32, device=topk_ids.device
        )
        _run_fast(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
        )
        return sorted_ids, expert_ids, num_tokens_post_pad
    return _generic_moe_align_block_size(
        topk_ids, block_size, num_experts, expert_map, pad_sorted_ids
    )
