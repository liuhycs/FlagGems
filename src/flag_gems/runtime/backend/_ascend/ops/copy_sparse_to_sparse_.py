# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``copy_sparse_to_sparse_``.

The generic kernel spreads each stream over one program per block
(``grid = split_i + split_v``), which on Ascend launches thousands of
short-lived programs for large sparse tensors (a copy of 1M entries takes
~150 us).  This override walks the same ``split_i + split_v`` tasks with a
persistent grid capped at the vector core count, keeping each program
streaming contiguous blocks; the two streams (indices and values) are still
copied by one launch.  Structural resizes, non-contiguous operands and the
other error-checking paths delegate to the generic implementation.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_MAX_PROGRAMS = 48


def _generic():
    return importlib.import_module("flag_gems.ops.copy_sparse_to_sparse_")


@libentry()
@triton.jit
def _copy_streams_kernel(
    si,
    di,
    ni,
    sv,
    dv,
    nv,
    SPLIT_I: tl.constexpr,
    SPLIT_V: tl.constexpr,
    BLOCK: tl.constexpr,
    NOMASK_I: tl.constexpr,
    NOMASK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for task in range(pid, SPLIT_I + SPLIT_V, nprog):
        if task < SPLIT_I:
            offs = task * BLOCK + tl.arange(0, BLOCK)
            if NOMASK_I:
                tl.store(di + offs, tl.load(si + offs))
            else:
                mask = offs < ni
                tl.store(di + offs, tl.load(si + offs, mask=mask), mask=mask)
        else:
            offs = (task - SPLIT_I) * BLOCK + tl.arange(0, BLOCK)
            if NOMASK_V:
                tl.store(dv + offs, tl.load(sv + offs))
            else:
                mask = offs < nv
                tl.store(dv + offs, tl.load(sv + offs, mask=mask), mask=mask)


def _copy_block(total):
    if total <= 2048:
        return 512
    if total <= 16384:
        return 2048
    if total <= 131072:
        return 1024
    return 8192


def copy_sparse_to_sparse_(self, src, non_blocking=False):
    logger.debug("GEMS_ASCEND COPY_SPARSE_TO_SPARSE_")
    if (
        self.layout != torch.sparse_coo
        or src.layout != torch.sparse_coo
        or self.device != src.device
        or self is src
    ):
        return _generic().copy_sparse_to_sparse_(self, src, non_blocking)
    if torch.is_grad_enabled() and self.is_leaf and self.requires_grad:
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation"
        )

    s_idx = src._indices()
    s_val = src._values()
    same_structure = (
        self._nnz() == src._nnz()
        and self.shape == src.shape
        and self.sparse_dim() == src.sparse_dim()
        and self.dense_dim() == src.dense_dim()
    )
    if not same_structure:
        return _generic().copy_sparse_to_sparse_(self, src, non_blocking)

    d_idx = self._indices()
    d_val = self._values()
    if not all(t.is_contiguous() for t in (s_idx, s_val, d_idx, d_val)):
        return _generic().copy_sparse_to_sparse_(self, src, non_blocking)

    ni = s_idx.numel()
    nv = s_val.numel()
    if ni + nv > 0:
        block = _copy_block(max(ni, nv))
        split_i = (ni + block - 1) // block
        split_v = (nv + block - 1) // block
        grid = (min(split_i + split_v, _MAX_PROGRAMS),)
        _copy_streams_kernel[grid](
            s_idx,
            d_idx,
            ni,
            s_val,
            d_val,
            nv,
            SPLIT_I=split_i,
            SPLIT_V=split_v,
            BLOCK=block,
            NOMASK_I=(ni % block == 0),
            NOMASK_V=(nv % block == 0),
            num_warps=1,
        )
    self._coalesced_(src.is_coalesced())
    return self
