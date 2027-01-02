# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``special_xlog1py``.

The generic implementation uses the ``pointwise_dynamic`` wrapper, which on
Ascend is ~2-3x slower than a flat persistent streaming kernel for large
contiguous tensors (the wrapper pays for ND-tile offset arithmetic and small
tiles).  This override keeps a fast flat kernel for the common
same-shape/contiguous floating-point case using ``libdevice.log1p`` (the
generic computes ``log(1 + y)``); broadcast, scalar, non-contiguous,
integral and autograd-requiring inputs fall back to the generic
implementation, which also owns the custom backward.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_GRID = 65535
_NUM_VCORE = 48


def _generic():
    return importlib.import_module("flag_gems.ops.special_xlog1py")


@triton.jit
def _xlog1py_flat_kernel(
    a_ptr, b_ptr, out_ptr, N, BLOCK: tl.constexpr, UPCAST: tl.constexpr
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        a = tl.load(a_ptr + offs, mask=mask, other=0)
        b = tl.load(b_ptr + offs, mask=mask, other=0)
        if UPCAST:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        logp = libdevice.log1p(b)
        prod = a * logp
        # ATen: x == 0 and y not NaN -> 0; y NaN -> NaN.
        res = tl.where((a == 0) & (b == b), 0.0, prod)
        tl.store(out_ptr + offs, res, mask=mask)


def special_xlog1py(A, B):
    logger.debug("GEMS_ASCEND SPECIAL_XLOG1PY")
    if not (torch.is_tensor(A) and torch.is_tensor(B)):
        return _generic().special_xlog1py(A, B)
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return _generic().special_xlog1py(A, B)
    if (
        A.dtype not in _FLOAT_DTYPES
        or B.dtype not in _FLOAT_DTYPES
        or A.shape != B.shape
        or not A.is_contiguous()
        or not B.is_contiguous()
        or not A.is_floating_point()
    ):
        return _generic().special_xlog1py(A, B)

    out_dtype = torch.promote_types(A.dtype, B.dtype)
    out = torch.empty(A.shape, dtype=out_dtype, device=A.device)
    n = out.numel()
    if n == 0:
        return out
    BLOCK = 6144 if A.element_size() > 2 else 8192
    grid = (min(triton.cdiv(n, BLOCK), _NUM_VCORE, _MAX_GRID),)
    upcast = out_dtype != torch.float32
    _xlog1py_flat_kernel[grid](
        A.reshape(-1),
        B.reshape(-1),
        out.reshape(-1),
        n,
        BLOCK=BLOCK,
        UPCAST=upcast,
    )
    return out
