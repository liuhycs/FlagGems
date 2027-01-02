import logging

import torch
import triton
import triton.language as tl
from torch import Tensor

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_MAX_PROGRAMS = 48


@libentry()
@triton.jit
def _bn_backward_reduce_stripe_kernel(
    grad_out_ptr,
    input_ptr,
    mean_ptr,
    invstd_ptr,
    sum_dy_ptr,
    sum_dy_xmu_ptr,
    grad_weight_ptr,
    grad_bias_ptr,
    C,
    S,
    N,
    COMPUTE_INPUT_G: tl.constexpr,
    COMPUTE_GRAD_WEIGHT: tl.constexpr,
    COMPUTE_GRAD_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per (channel, stripe group); stripes are contiguous rows."""
    c = tl.program_id(0)
    pid = tl.program_id(1)
    nprog = tl.num_programs(1)
    mean = tl.load(mean_ptr + c).to(tl.float32)
    invstd = tl.load(invstd_ptr + c).to(tl.float32)
    acc_dy = 0.0
    acc_dyx = 0.0
    acc_gw = 0.0
    acc_gb = 0.0
    tiles_s = tl.cdiv(S, BLOCK)
    total = N * tiles_s
    for tile in range(pid, total, nprog):
        n = tile // tiles_s
        ts = tile - n * tiles_s
        s = ts * BLOCK + tl.arange(0, BLOCK)
        m = s < S
        base = (n * C + c).to(tl.int64) * S + s
        g = tl.load(grad_out_ptr + base, mask=m, other=0.0).to(tl.float32)
        x = tl.load(input_ptr + base, mask=m, other=0.0).to(tl.float32)
        xmu = x - mean
        dy = tl.sum(tl.where(m, g, 0.0))
        acc_dy += dy
        acc_dyx += tl.sum(tl.where(m, g * xmu, 0.0))
        if COMPUTE_GRAD_WEIGHT:
            acc_gw += tl.sum(tl.where(m, g * xmu * invstd, 0.0))
        if COMPUTE_GRAD_BIAS:
            acc_gb += dy
    if nprog == 1:
        if COMPUTE_INPUT_G:
            tl.store(sum_dy_ptr + c, acc_dy)
            tl.store(sum_dy_xmu_ptr + c, acc_dyx)
        if COMPUTE_GRAD_WEIGHT:
            tl.store(grad_weight_ptr + c, acc_gw.to(grad_weight_ptr.dtype.element_ty))
        if COMPUTE_GRAD_BIAS:
            tl.store(grad_bias_ptr + c, acc_gb.to(grad_bias_ptr.dtype.element_ty))
    else:
        if COMPUTE_INPUT_G:
            tl.atomic_add(sum_dy_ptr + c, acc_dy)
            tl.atomic_add(sum_dy_xmu_ptr + c, acc_dyx)
        if COMPUTE_GRAD_WEIGHT:
            tl.atomic_add(grad_weight_ptr + c, acc_gw)
        if COMPUTE_GRAD_BIAS:
            tl.atomic_add(grad_bias_ptr + c, acc_gb)


@libentry()
@triton.jit
def _cast_fp32_to_dtype_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(src + offs, mask=m, other=0.0)
    tl.store(dst + offs, v.to(dst.dtype.element_ty), mask=m)


def _empty_out(C, dtype, device):
    return torch.empty(0, dtype=dtype, device=device)


def batch_norm_backward_reduce(
    grad_out: Tensor,
    input: Tensor,
    mean: Tensor,
    invstd: Tensor,
    weight: Tensor,
    input_g: bool,
    weight_g: bool,
    bias_g: bool,
) -> tuple:
    logger.debug("GEMS_ASCEND BATCH_NORM_BACKWARD_REDUCE")
    grad_out = grad_out.contiguous()
    input = input.contiguous()
    mean = mean.contiguous()
    invstd = invstd.contiguous()

    C = input.shape[1]
    N = input.shape[0]
    S = input.numel() // (N * C) if N * C else 0

    sum_dy = (
        torch.zeros(C, dtype=torch.float32, device=grad_out.device)
        if input_g
        else _empty_out(C, grad_out.dtype, grad_out.device)
    )
    sum_dy_xmu = (
        torch.zeros(C, dtype=torch.float32, device=grad_out.device)
        if input_g
        else _empty_out(C, grad_out.dtype, grad_out.device)
    )
    grad_weight = (
        torch.zeros(C, dtype=grad_out.dtype, device=grad_out.device)
        if weight_g
        else _empty_out(C, grad_out.dtype, grad_out.device)
    )
    grad_bias = (
        torch.zeros(C, dtype=grad_out.dtype, device=grad_out.device)
        if bias_g
        else _empty_out(C, grad_out.dtype, grad_out.device)
    )

    if C and S and N:
        block = min(8192, max(32, triton.next_power_of_2(S)))
        tiles_s = triton.cdiv(S, block)
        tiles = N * tiles_s
        if C >= _MAX_PROGRAMS or tiles <= 1:
            per_c = 1
        else:
            per_c = min(tiles, max(1, _MAX_PROGRAMS // C))
        grid = (C, per_c)
        # Multi-program channels accumulate into fp32 scratch buffers so the
        # atomics stay in fp32 and only the final cast to the output dtype
        # happens once.
        low_precision_acc = per_c > 1 and grad_out.dtype != torch.float32
        gw_acc = (
            torch.zeros(C, dtype=torch.float32, device=grad_out.device)
            if weight_g and low_precision_acc
            else grad_weight
        )
        gb_acc = (
            torch.zeros(C, dtype=torch.float32, device=grad_out.device)
            if bias_g and low_precision_acc
            else grad_bias
        )
        with torch_device_fn.device(input.device):
            _bn_backward_reduce_stripe_kernel[grid](
                grad_out,
                input,
                mean,
                invstd,
                sum_dy,
                sum_dy_xmu,
                gw_acc,
                gb_acc,
                C,
                S,
                N,
                COMPUTE_INPUT_G=input_g,
                COMPUTE_GRAD_WEIGHT=weight_g,
                COMPUTE_GRAD_BIAS=bias_g,
                BLOCK=block,
            )
            if low_precision_acc:
                cast_block = min(1024, max(32, triton.next_power_of_2(C)))
                cast_grid = (triton.cdiv(C, cast_block),)
                if weight_g:
                    _cast_fp32_to_dtype_kernel[cast_grid](
                        gw_acc, grad_weight, C, BLOCK=cast_block
                    )
                if bias_g:
                    _cast_fp32_to_dtype_kernel[cast_grid](
                        gb_acc, grad_bias, C, BLOCK=cast_block
                    )

    return (
        sum_dy if input_g else None,
        sum_dy_xmu if input_g else None,
        grad_weight if weight_g else None,
        grad_bias if bias_g else None,
    )
