# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``poisson``.

The generic kernel draws its randomness with ``tl.philox``.  On Ascend the
Philox lowering is ~20x slower than the memory traffic it accompanies (see
``_ascend/ops/uniform.py``), so a 1M-element sample takes ~8.8 ms.  This
override keeps the same inverse-transform / normal-approximation algorithm and
only swaps the random source for the fast 32-bit counter hash
(``_unit_stream`` / ``_mix32``) that the Ascend ``uniform_`` override uses.

``poisson`` draws one uniform per element (inverse transform) and two for the
normal-approximation branch.  Everything else (dtype promotion, empty inputs,
the autograd wrapper) reuses the generic implementation.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.random_utils import philox_backend_seed_offset

from .uniform import _mix32, _uint_to_unit_float

logger = logging.getLogger(__name__)

_BLOCK = 2048
_MAX_PROGRAMS = 48


def _generic():
    return importlib.import_module("flag_gems.ops.poisson")


@triton.jit
def _key(seed, philox_offset):
    return seed.to(tl.uint32) ^ (philox_offset.to(tl.uint32) * 0x1E3779B1)


@triton.jit
def _poisson_inverse(lam, lam_bound, key, i, CAP: tl.constexpr):
    u = _uint_to_unit_float(_mix32(i.to(tl.uint32) + key))
    p = tl.exp(-lam)
    s = p
    k = (lam * 0).to(tl.int32)
    iters = tl.minimum((lam_bound + 2.5 * tl.sqrt(lam_bound) + 2.0).to(tl.int32), CAP)
    iters = tl.maximum(iters, 1)
    for _ in range(0, iters):
        active = u > s
        k = tl.where(active, k + 1, k)
        denom = tl.where(active, k.to(tl.float32), 1.0)
        p = tl.where(active, p * lam / denom, p)
        s = tl.where(active, s + p, s)
    return k.to(tl.float32)


@triton.jit
def _poisson_normal(lam, key, i):
    base = i.to(tl.uint32) * 2 + key
    u1 = _uint_to_unit_float(_mix32(base))
    u2 = _uint_to_unit_float(_mix32(base + 1))
    u1 = tl.maximum(u1, 1e-10)
    radius = tl.sqrt(-2.0 * tl.log(u1))
    g = radius * tl.cos(6.283185307179586 * u2)
    y = lam + g * tl.sqrt(lam) + g * g / 6.0
    return tl.floor(tl.maximum(y, 0.0) + 0.5)


@libentry()
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def _poisson_fast_kernel(
    inp_ptr,
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
    CAP: tl.constexpr,
    IMAX: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    key = _key(philox_seed, philox_offset)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        lam = tl.maximum(
            tl.load(inp_ptr + offs, mask=mask, other=0.0).to(tl.float32), 0.0
        )
        bmax = tl.max(lam)
        if bmax <= IMAX:
            result = _poisson_inverse(lam, bmax, key, offs, CAP)
        else:
            inv = _poisson_inverse(lam, IMAX * 1.0, key, offs, CAP)
            nrm = _poisson_normal(lam, key, offs)
            result = tl.where(lam <= IMAX, inv, nrm)
        tl.store(out_ptr + offs, result, mask=mask)


def _launch(inp, out, generator=None):
    n = out.numel()
    if n == 0:
        return out
    from flag_gems.ops.poisson import INVERSE_CAP, INVERSE_MAX, PHILOX_STRIDE

    increment = triton.cdiv(n * PHILOX_STRIDE, 4)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    grid = (min(triton.cdiv(n, _BLOCK), _MAX_PROGRAMS),)
    with torch_device_fn.device(inp.device):
        _poisson_fast_kernel[grid](
            inp,
            out,
            n,
            philox_seed,
            philox_offset,
            BLOCK=_BLOCK,
            CAP=INVERSE_CAP,
            IMAX=INVERSE_MAX,
        )
    return out


def poisson(input, generator=None):
    logger.debug("GEMS_ASCEND POISSON")
    if (
        (torch.is_grad_enabled() and input.requires_grad)
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not input.is_contiguous()
    ):
        return _generic().poisson(input, generator)
    out = torch.empty_like(input)
    return _launch(input, out, generator)
