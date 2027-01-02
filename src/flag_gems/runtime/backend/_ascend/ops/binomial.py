# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``binomial`` / ``binomial_out``.

The generic kernel draws its randomness with ``tl.philox``.  On Ascend the
Philox lowering is ~20x slower than the memory traffic it accompanies (see
``_ascend/ops/uniform.py``), so a 1M-element sample takes ~9.3 ms.  This
override keeps the same inverse-transform / normal-approximation algorithm and
swaps only the random source for the fast 32-bit counter hash
(``_mix32`` / ``_uint_to_unit_float`` from the Ascend ``uniform_`` override).

The edge cases of the generic implementation (dtype promotion, broadcast,
zero-fill for empty tensors, the ``out`` variant) are reused.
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
    return importlib.import_module("flag_gems.ops.binomial")


@triton.jit
def _key(seed, philox_offset):
    return seed.to(tl.uint32) ^ (philox_offset.to(tl.uint32) * 0x1E3779B1)


@triton.jit
def _binomial_inverse(count, pe, mean_bound, key, i, CAP: tl.constexpr):
    u = _uint_to_unit_float(_mix32(i.to(tl.uint32) + key))
    qe = tl.maximum(1.0 - pe, 1e-10)
    ratio_pq = pe / qe
    p = tl.exp(count * tl.log(qe))
    s = p
    k = (count * 0).to(tl.int32)
    iters = tl.minimum(
        (mean_bound + 6.0 * tl.sqrt(mean_bound + 1.0) + 4.0).to(tl.int32), CAP
    )
    iters = tl.maximum(iters, 1)
    for _ in range(0, iters):
        active = (u > s) & (k.to(tl.float32) < count)
        k = tl.where(active, k + 1, k)
        kf = tl.where(active, k.to(tl.float32), 1.0)
        ratio = (count - kf + 1.0) / kf * ratio_pq
        p = tl.where(active, p * ratio, p)
        s = tl.where(active, s + p, s)
    return k.to(tl.float32)


@triton.jit
def _binomial_normal(count, pe, key, i):
    base = i.to(tl.uint32) * 2 + key
    u1 = _uint_to_unit_float(_mix32(base))
    u2 = _uint_to_unit_float(_mix32(base + 1))
    u1 = tl.maximum(u1, 1e-10)
    radius = tl.sqrt(-2.0 * tl.log(u1))
    g = radius * tl.cos(6.283185307179586 * u2)
    mean = count * pe
    std = tl.sqrt(mean * (1.0 - pe))
    y = mean + g * std
    y = tl.minimum(tl.maximum(y, 0.0), count)
    return tl.floor(y + 0.5)


@libentry()
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def _binomial_fast_kernel(
    count_ptr,
    prob_ptr,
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
        count = tl.maximum(
            tl.load(count_ptr + offs, mask=mask, other=0.0).to(tl.float32), 0.0
        )
        prob = tl.load(prob_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        prob = tl.minimum(tl.maximum(prob, 0.0), 1.0)
        flip = prob > 0.5
        pe = tl.where(flip, 1.0 - prob, prob)
        mean = count * pe
        bmean = tl.max(mean)
        if bmean <= IMAX:
            x = _binomial_inverse(count, pe, bmean, key, offs, CAP)
        else:
            inv = _binomial_inverse(count, pe, IMAX * 1.0, key, offs, CAP)
            nrm = _binomial_normal(count, pe, key, offs)
            x = tl.where(mean <= IMAX, inv, nrm)
        result = tl.where(flip, count - x, x)
        tl.store(out_ptr + offs, result, mask=mask)


def _launch(count, prob, out, generator=None):
    n = out.numel()
    if n == 0:
        return out
    from flag_gems.ops.binomial import INVERSE_CAP, INVERSE_MAX, PHILOX_STRIDE

    increment = triton.cdiv(n * PHILOX_STRIDE, 4)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    grid = (min(triton.cdiv(n, _BLOCK), _MAX_PROGRAMS),)
    with torch_device_fn.device(out.device):
        _binomial_fast_kernel[grid](
            count,
            prob,
            out,
            n,
            philox_seed,
            philox_offset,
            BLOCK=_BLOCK,
            CAP=INVERSE_CAP,
            IMAX=INVERSE_MAX,
        )
    return out


def _fast_eligible(count, prob, out):
    if count.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if prob.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if out is not None and not out.is_contiguous():
        return False
    return True


def binomial(count, prob, generator=None):
    logger.debug("GEMS_ASCEND BINOMIAL")
    if not _fast_eligible(count, prob, None):
        return _generic().binomial(count, prob, generator)
    from flag_gems.ops.binomial import _prepare_inputs

    c, p, shape = _prepare_inputs(count, prob)
    out = torch.empty(shape, dtype=c.dtype, device=c.device)
    return _launch(c, p, out, generator)


def binomial_out(count, prob, generator=None, *, out):
    logger.debug("GEMS_ASCEND BINOMIAL_OUT")
    if not _fast_eligible(count, prob, out):
        return _generic().binomial_out(count, prob, generator, out=out)
    from flag_gems.ops.binomial import _prepare_inputs

    c, p, shape = _prepare_inputs(count, prob)
    if out.shape != shape:
        out.resize_(shape)
    return _launch(c, p, out, generator)
