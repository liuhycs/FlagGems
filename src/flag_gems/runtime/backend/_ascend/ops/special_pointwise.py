# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend overrides for three pointwise special functions.

``special_spherical_bessel_j0`` and ``special_shifted_chebyshev_polynomial_t``
use the generic ``pointwise_dynamic`` wrapper, which on Ascend is 2-3x slower
than a flat persistent streaming kernel for large contiguous float32 tensors.
``special_chebyshev_polynomial_u`` exceeds the 192 KiB unified buffer when the
generic wrapper compiles its rank-2 kernel (BiShengHIR ub overflow).

Each override keeps a flat kernel for the contiguous float32 fast path and
falls back to the generic implementation for everything else (broadcast,
non-contiguous, unsupported dtypes, fp64, or autograd-requiring inputs).
"""

import importlib
import logging

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_MAX_PROGRAMS = 48


def _generic(name):
    return importlib.import_module(f"flag_gems.ops.{name}")


# ---------------------------------------------------------------------------
# special_spherical_bessel_j0
# ---------------------------------------------------------------------------
@triton.jit
def _spherical_bessel_j0_flat_kernel(a_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        is_small = ax < 1e-6
        sin_x = tl.sin(x)
        safe_x = tl.where(is_small, 1.0, x)
        res = tl.where(is_small, 1.0, sin_x / safe_x)
        tl.store(out_ptr + offs, res, mask=mask)


def special_spherical_bessel_j0(A):
    logger.debug("GEMS_ASCEND SPECIAL_SPHERICAL_BESSEL_J0")
    if (
        not torch.is_tensor(A)
        or A.dtype != torch.float32
        or not A.is_contiguous()
        or (torch.is_grad_enabled() and A.requires_grad)
    ):
        return _generic("special_spherical_bessel_j0").special_spherical_bessel_j0(A)
    out = torch.empty_like(A)
    n = out.numel()
    if n:
        block = 6144
        grid = (min(triton.cdiv(n, block), _MAX_PROGRAMS),)
        with torch_device_fn.device(A.device):
            _spherical_bessel_j0_flat_kernel[grid](
                A.reshape(-1), out.reshape(-1), n, BLOCK=block
            )
    return out


# ---------------------------------------------------------------------------
# special_shifted_chebyshev_polynomial_t
# ---------------------------------------------------------------------------
@triton.jit
def _shifted_chebyshev_t_flat_kernel(
    x_ptr, n_ptr, out_ptr, N, BLOCK: tl.constexpr, N_SCALAR: tl.constexpr
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if N_SCALAR:
            n = tl.load(n_ptr).to(tl.float32)
        else:
            n = tl.load(n_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # T_n^*(x) = T_n(2x - 1); the generic clamps the argument to [-1, 1].
        xs = tl.minimum(tl.maximum(x * 2.0 - 1.0, -1.0), 1.0)
        res = libdevice.cos(n * libdevice.acos(xs))
        tl.store(out_ptr + offs, res, mask=mask)


def special_shifted_chebyshev_polynomial_t(x, n):
    logger.debug("GEMS_ASCEND SPECIAL_SHIFTED_CHEBYSHEV_POLYNOMIAL_T")
    if x.dtype in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"Unsupported dtype {x.dtype}: "
            "shifted_chebyshev_polynomial_t has no Half/BFloat16 implementation"
        )
    if (
        x.dtype != torch.float32
        or not x.is_contiguous()
        or (torch.is_grad_enabled() and x.requires_grad)
    ):
        return _generic(
            "special_shifted_chebyshev_polynomial_t"
        ).special_shifted_chebyshev_polynomial_t(x, n)
    n_scalar = not torch.is_tensor(n)
    if n_scalar:
        n_t = torch.tensor(float(n), dtype=torch.float32, device=x.device)
    else:
        if n.shape != x.shape or not n.is_contiguous():
            return _generic(
                "special_shifted_chebyshev_polynomial_t"
            ).special_shifted_chebyshev_polynomial_t(x, n)
        n_t = n.to(torch.float32)
    out = torch.empty_like(x)
    total = out.numel()
    if total:
        block = 2048
        grid = (min(triton.cdiv(total, block), _MAX_PROGRAMS),)
        with torch_device_fn.device(x.device):
            _shifted_chebyshev_t_flat_kernel[grid](
                x.reshape(-1),
                n_t if n_scalar else n_t.reshape(-1),
                out.reshape(-1),
                total,
                BLOCK=block,
                N_SCALAR=n_scalar,
            )
    return out


# ---------------------------------------------------------------------------
# special_chebyshev_polynomial_u
# ---------------------------------------------------------------------------
@triton.jit
def _chebyshev_u_flat_kernel(
    x_ptr, out_ptr, N, NVAL: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = x * x
        x3 = x2 * x
        x4 = x3 * x
        x5 = x4 * x
        u0 = 1.0
        u1 = 2.0 * x
        u2 = 4.0 * x2 - 1.0
        u3 = 8.0 * x3 - 4.0 * x
        u4 = 16.0 * x4 - 12.0 * x2 + 1.0
        u5 = 32.0 * x5 - 32.0 * x3 + 6.0 * x
        res = tl.where(
            NVAL == 0,
            u0,
            tl.where(
                NVAL == 1,
                u1,
                tl.where(
                    NVAL == 2, u2, tl.where(NVAL == 3, u3, tl.where(NVAL == 4, u4, u5))
                ),
            ),
        )
        tl.store(out_ptr + offs, res, mask=mask)


def special_chebyshev_polynomial_u(x, n):
    logger.debug("GEMS_ASCEND SPECIAL_CHEBYSHEV_POLYNOMIAL_U")
    if x.dtype in (torch.int8, torch.uint8):
        x = x.float()
    if x.dtype != torch.float32 or not x.is_contiguous():
        return _generic(
            "special_chebyshev_polynomial_u"
        ).special_chebyshev_polynomial_u(x, n)
    if isinstance(n, torch.Tensor):
        # Bounded scalar order only for the flat fast path; tensor or
        # out-of-range orders keep the generic guard/behaviour.
        n_ref = n.detach().to("cpu", dtype=torch.int32)
        n_min = int(n_ref.amin().item())
        n_max = int(n_ref.amax().item())
        if n_min != n_max or n_min < 0 or n_min > 5:
            return _generic(
                "special_chebyshev_polynomial_u"
            ).special_chebyshev_polynomial_u(x, n)
        nval = n_min
    else:
        nval = int(n)
        if nval < 0 or nval > 5:
            raise ValueError(
                f"Chebyshev polynomial order n must be in [0, 5], got values in [{nval}, {nval}]"
            )
    out = torch.empty_like(x)
    total = out.numel()
    if total:
        block = 6144
        grid = (min(triton.cdiv(total, block), _MAX_PROGRAMS),)
        with torch_device_fn.device(x.device):
            _chebyshev_u_flat_kernel[grid](
                x.reshape(-1), out.reshape(-1), total, NVAL=nval, BLOCK=block
            )
    return out
