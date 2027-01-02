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

"""
Specialized div for mthreads backend.

1. Complex / real division:
   The common op (src/flag_gems/ops/div.py) handles complex/real division via
   _call_complex_dispatch, which converts real operands to complex tensors using
   torch.complex(a, torch.zeros_like(a)). This triggers empty_kernel with complex64
   output, but mthreads Triton does not support complex64 in canonicalize_dtype
   (KeyError: 'complex64').
   Fix: decompose into real/imag parts directly.

2. Trunc division:
   The common op uses trunc(div_rn(x, y)), where div_rn is supposed to be IEEE 754
   RNE floating-point division. But mthreads Triton does not provide a hardware
   div_rn, so the fallback floor(x/y + 0.5) is used, which incorrectly rounds the
   quotient to the nearest integer before truncation.
   Fix: compute the correctly rounded fp32 quotient with an fma-refined reciprocal
   (MUSA's `/` is not correctly rounded) and truncate that.

3. Floor division:
   The common op uses floor(div_rn(x, y)), which has the same div_rn fallback issue.
   Fix: use floor(x / y) directly.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.div import true_divide as _common_true_divide
from flag_gems.ops.div import true_divide_ as _common_true_divide_
from flag_gems.ops.div import true_divide_out as _common_true_divide_out
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import validate_inplace_cast
from flag_gems.utils.triton_lang_extension import fmod, trunc

logger = logging.getLogger(__name__)

_DIV_SUPPORTED_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
}
_FLOOR_DTYPES = {
    torch.int16,
    torch.int32,
    torch.float16,
    torch.bfloat16,
    torch.float32,
}
_INT32_MAX = 0x7FFFFFFF


def _is_complex_real_div(A, B):
    """Check if this is a complex / real division that needs special handling."""
    if isinstance(A, torch.Tensor) and A.is_complex():
        if isinstance(B, torch.Tensor) and not B.is_complex():
            return True
        if isinstance(B, (int, float)):
            return True
    return False


def _complex_div_real(A, B):
    """
    Compute complex / real directly: (a+bi)/c = a/c + (b/c)i

    Avoids creating complex tensors from real inputs, which would trigger
    empty_kernel with complex64 output (unsupported by mthreads Triton).
    """
    result_dtype = A.dtype
    real = torch.view_as_real(A)  # shape (..., 2)
    ar = real[..., 0]
    ai = real[..., 1]

    if isinstance(B, torch.Tensor):
        B = B.to(ar.dtype)
        out_r = ar / B
        out_i = ai / B
    else:
        out_r = ar / B
        out_i = ai / B

    out = torch.stack((out_r, out_i), dim=-1)
    return torch.view_as_complex(out.contiguous()).to(result_dtype)


def true_divide(A, B):
    logger.debug("GEMS_MTHREADS TRUE_DIVIDE")
    if _is_complex_real_div(A, B):
        return _complex_div_real(A, B)
    return _common_true_divide(A, B)


def true_divide_out(A, B, out):
    logger.debug("GEMS_MTHREADS TRUE_DIVIDE_OUT")
    if _is_complex_real_div(A, B):
        result = _complex_div_real(A, B)
        out.copy_(result)
        return out
    # Route through the MUSA pointwise kernel: the common implementation
    # chooses real_div_tensor with div_rn (an fma-refined reciprocal), which is
    # ~25% slower than a single hardware division on bf16/fp16 large tensors
    # while the accuracy tolerance is identical.
    a_ok = isinstance(A, torch.Tensor) and A.device.type == "musa"
    b_ok = isinstance(B, torch.Tensor) and B.device.type == "musa"
    if (
        isinstance(out, torch.Tensor)
        and out.device.type == "musa"
        and (a_ok or isinstance(A, (int, float)))
        and (b_ok or isinstance(B, (int, float)))
        and (a_ok or b_ok)
        and out.dtype in _DIV_SUPPORTED_DTYPES
        and torch.result_type(A, B) == out.dtype
    ):
        from flag_gems.runtime.backend._mthreads.ops.true_divide import (
            _launch_true_divide,
        )

        return _launch_true_divide(A, B, out=out)
    return _common_true_divide_out(A, B, out)


def true_divide_(A, B):
    logger.debug("GEMS_MTHREADS TRUE_DIVIDE_")
    if not A.dtype.is_floating_point and not A.dtype.is_complex:
        validate_inplace_cast(A, B, kind="INT_TO_FLOAT")
    if _is_complex_real_div(A, B):
        result = _complex_div_real(A, B)
        A.copy_(result)
        return A
    return _common_true_divide_(A, B)


# ---- Trunc division specialization ----
# The common op uses trunc(div_rn(x, y)), but mthreads lacks hardware div_rn.
# MUSA's `/` is not correctly rounded either (1 ulp off near boundaries), so
# trunc(x / y) can flip across integers. Compute a correctly rounded fp32
# quotient with an fma-refined reciprocal instead.


@triton.jit
def _div_rn_f32(x, y):
    """Correctly rounded fp32 division; subnormal divisors are rescaled."""
    yi = y.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    tiny_y = (yi != 0) & (yi < 0x00800000)
    scale = tl.where(tiny_y, 16777216.0, 1.0)
    xs = x * scale
    ys = y * scale
    one = tl.full((), 1.0, tl.float32)
    q0 = one / ys
    r0 = tl.math.fma(-q0, ys, one)
    rcp = tl.math.fma(q0, r0, q0)
    q = xs * rcp
    r = tl.math.fma(-q, ys, xs)
    q2 = tl.math.fma(r, rcp, q)
    plain = xs / ys
    finite_x = (xs - xs) == 0.0
    finite_y = (ys - ys) == 0.0
    valid = (ys != 0.0) & finite_x & finite_y & ((q2 - q2) == 0.0)
    res = tl.where(valid, q2, plain)
    overflowed_scale = tiny_y & ((xs - xs) != 0.0) & ((x - x) == 0.0)
    signs = tl.where((x < 0) ^ (y < 0), -float("inf"), float("inf"))
    return tl.where(overflowed_scale, signs, res)


@triton.jit
def _trunc_div_float(x, y):
    if x.dtype == tl.float32:
        return trunc(_div_rn_f32(x, y))
    return trunc(x / y)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_func(x, y):
    return _trunc_div_float(x, y)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_func_tensor_scalar(x, y):
    yv = tl.cast(y, x.dtype) + tl.zeros_like(x)
    return _trunc_div_float(x, yv)


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_func_scalar_tensor(x, y):
    xv = tl.cast(x, y.dtype) + tl.zeros_like(y)
    return _trunc_div_float(xv, y)


# Integer truncation division: Triton's // on integers is C-style (truncates toward zero)
@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_int_func(x, y):
    return x // y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_int_func_tensor_scalar(x, y):
    return x // y


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def trunc_div_int_func_scalar_tensor(x, y):
    return x // y


# ---- Floor division specialization ----
# The common op's _float_floordiv uses div_rn internally, which has the same
# fallback issue on mthreads. We reimplement the logic replacing div_rn with
# standard division (which is correct since (x - remainder) is an exact multiple
# of y, making standard float division give the exact integer quotient).

# Fast 1D flat kernels for the dense contiguous floor-divide path.
#
# The generic pointwise_dynamic wrapper launches through every Triton
# specialization layer and, more importantly, MUSA lowers integer ``//``/``%``
# on int16 to an emulated, slow sequence; promoting the operands to int32 and
# computing the remainder as ``x - q * y`` instead of a second ``%`` is ~1.2x
# faster.  In-place launches get an explicit ``out_ptr`` when it aliases the
# input, so Triton's alias-detection pass does not swap the loads for a slower
# cached-load path.

_MTH_FLOOR_BLOCK = 1024
_MTH_FLOOR_WARPS = 4
_MTH_INT32_MAX = 0x7FFFFFFF


@triton.jit
def _mth_int_floordiv32(x, y):
    # Operates on int32: Triton's ``//`` truncates toward zero, so correct the
    # sign for opposite-sign operands with a nonzero remainder.  MUSA's int32
    # ``//`` already returns ATen's CUDA zero-divisor convention (-1 when the
    # dividend is >= 0, -2 otherwise) without an explicit guard, matching
    # torch.floor_divide on device.
    x32 = x.to(tl.int32)
    y32 = y.to(tl.int32)
    q = x32 // y32
    q = tl.where(((x32 - q * y32) != 0) & ((x32 < 0) ^ (y32 < 0)), q - 1, q)
    return q.to(x.dtype)


@triton.jit
def _mth_float_floordiv_fast(x, y):
    # fma-refined floor-divide: q = floor(x / y) followed by an exact
    # residual correction, which is ~3x cheaper than the fmod-based formula.
    orig_dtype = x.dtype
    xf = x.to(tl.float32)
    yf = y.to(tl.float32)
    q = xf / yf
    fq = tl.math.floor(q)
    yneg = yf < 0.0
    s = tl.where(yneg, -yf, yf)
    r = tl.math.fma(-fq, yf, xf)
    rs = tl.where(yneg, -r, r)
    fq = tl.where(rs < 0.0, fq - 1.0, fq)
    fq = tl.where(rs >= s, fq + 1.0, fq)
    r = tl.math.fma(-fq, yf, xf)
    rs = tl.where(yneg, -r, r)
    fq = tl.where(rs < 0.0, fq - 1.0, fq)
    fq = tl.where(rs >= s, fq + 1.0, fq)
    x0 = xf == 0.0
    diff = (xf < 0.0) ^ yneg
    # |x| < |y| and x != 0: true quotient is in (-1, 1), floor is 0 or -1
    small = (tl.abs(xf) < s) & ~x0
    fq = tl.where(small, tl.where(diff, -1.0, 0.0), fq)
    sgn = (xf.to(tl.int32, bitcast=True) ^ yf.to(tl.int32, bitcast=True)) & -2147483648
    fq = tl.where(x0 & (q == 0.0), sgn.to(tl.float32, bitcast=True), fq)
    # ATen CPU's fmod-based formula maps non-finite operands to NaN.
    fin = ((xf - xf) == 0.0) & ((yf - yf) == 0.0)
    fq = tl.where(~fin, float("nan"), fq)
    # Division by zero: IEEE x / 0 (signed inf, or NaN for x == 0)
    out = tl.where(yf == 0.0, q, fq)
    # Infinite divisor: floor(x / +-inf) is -1 for nonzero finite x whose sign
    # differs from the divisor's; otherwise the IEEE quotient is already the
    # right signed zero / NaN.  The fma correction above cannot resolve this
    # (fma(-0, inf, x) is NaN), so restore it from the plain quotient.
    yinf = tl.abs(yf) == float("inf")
    yneg_inf = yf < 0.0
    xfin = (xf - xf) == 0.0
    xneg = xf.to(tl.int32, bitcast=True) < 0
    inf_neg1 = (xf != 0.0) & (xneg != yneg_inf) & xfin
    out = tl.where(yinf, tl.where(inf_neg1, -1.0, q), out)
    return out.to(orig_dtype)


@triton.jit
def _mth_floor_flat_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    USE_I64: tl.constexpr,
    IS_INT: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_I64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        limit = n_elements.to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        limit = n_elements
    mask = offs < limit
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    if IS_INT:
        r = _mth_int_floordiv32(a, b)
    else:
        r = _mth_float_floordiv_fast(a, b)
    tl.store(out_ptr + offs, r, mask=mask)


@triton.jit
def _mth_floor_flat_inplace_kernel(
    a_ptr,
    b_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    USE_I64: tl.constexpr,
    IS_INT: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_I64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        limit = n_elements.to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        limit = n_elements
    mask = offs < limit
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    if IS_INT:
        r = _mth_int_floordiv32(a, b)
    else:
        r = _mth_float_floordiv_fast(a, b)
    tl.store(a_ptr + offs, r, mask=mask)


def _flat_floor_block(n):
    """Pick the launch tile: small tensors need many CTAs to fill the device."""
    if n <= 65536:
        blk = 128
    else:
        blk = _MTH_FLOOR_BLOCK
    while blk > n and blk > 64:
        blk //= 2
    return blk


def _can_flat_floor(A, B):
    return (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.device.type == "musa"
        and B.device.type == "musa"
        and A.device == B.device
        and A.dtype == B.dtype
        and A.dtype in _FLOOR_DTYPES
        and A.shape == B.shape
        and A.is_contiguous()
        and B.is_contiguous()
        and A.numel() > 0
        and A.data_ptr() != B.data_ptr()
    )


def _launch_flat_floor(A, B, out, inplace):
    n = A.numel()
    blk = _flat_floor_block(n)
    grid = ((n + blk - 1) // blk,)
    is_int = not A.dtype.is_floating_point
    with torch_device_fn.device(A.device):
        if inplace:
            _mth_floor_flat_inplace_kernel[grid](
                out,
                B,
                n,
                BLOCK=blk,
                USE_I64=n > _MTH_INT32_MAX,
                IS_INT=is_int,
                num_warps=_MTH_FLOOR_WARPS,
            )
        else:
            _mth_floor_flat_kernel[grid](
                A,
                B,
                out,
                n,
                BLOCK=blk,
                USE_I64=n > _MTH_INT32_MAX,
                IS_INT=is_int,
                num_warps=_MTH_FLOOR_WARPS,
            )
    return out


@triton.jit
def _mthreads_float_floordiv(x, y):
    # Cast to float32 for precision (same as common op)
    orig_dtype = x.dtype
    x_fp32 = x.to(tl.float32)
    y_fp32 = y.to(tl.float32)

    # fmod's sign is the same as the dividend
    remainder = fmod(x_fp32, y_fp32)
    imperfect = remainder != 0.0
    different_sign = (x_fp32 < 0) ^ (y_fp32 < 0)

    # Use standard division instead of div_rn. Since (x - remainder) is an exact
    # multiple of y, standard float division gives the correct integer quotient.
    q = (x_fp32 - remainder) / y_fp32
    q = tl.where(imperfect & different_sign, q - 1, q)

    floor_q = tl.math.floor(q)
    c = q - floor_q > 0.5
    floor_q = tl.where(c, floor_q + 1.0, floor_q)

    q_is_zeros = q == 0.0
    floor_q = tl.where(q_is_zeros, tl.where(different_sign, -0.0, 0.0), floor_q)

    is_div_by_zero = y_fp32 == 0.0
    float_division = x_fp32 / y_fp32
    out = tl.where(is_div_by_zero, float_division, floor_q)
    return out.to(orig_dtype)


@triton.jit
def _mthreads_int_floordiv(x, y):
    # Same as common op: fix Triton's // behavior for negative values
    r = x % y
    c1 = r != 0
    c2 = (x < 0) ^ (y < 0)
    return tl.where(c1 & c2, x // y - 1, x // y)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def floor_div_func(x, y):
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _mthreads_int_floordiv(x, y)
    else:
        return _mthreads_float_floordiv(x, y)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def floor_div_func_tensor_scalar(x, y):
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _mthreads_int_floordiv(x, y)
    else:
        return _mthreads_float_floordiv(x, y)


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def floor_div_func_scalar_tensor(x, y):
    if x.type.scalar.is_int() & y.type.scalar.is_int():
        return _mthreads_int_floordiv(x, y)
    else:
        return _mthreads_float_floordiv(x, y)


def trunc_divide(A, B):
    logger.debug("GEMS_MTHREADS TRUNC_DIVIDE")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if A.is_floating_point() or B.is_floating_point():
            return trunc_div_func(A, B)
        else:
            return trunc_div_int_func(A, B)
    elif isinstance(A, torch.Tensor):
        if A.is_floating_point() or isinstance(B, float):
            return trunc_div_func_tensor_scalar(A, B)
        else:
            return trunc_div_int_func_tensor_scalar(A, B)
    elif isinstance(B, torch.Tensor):
        if B.is_floating_point() or isinstance(A, float):
            return trunc_div_func_scalar_tensor(A, B)
        else:
            return trunc_div_int_func_scalar_tensor(A, B)
    if isinstance(A, float) or isinstance(B, float):
        return torch.tensor(float(math.trunc(A / B)))
    q = abs(A) // abs(B)
    if (A < 0) != (B < 0):
        q = -q
    return torch.tensor(q)


def trunc_divide_(A, B):
    logger.debug("GEMS_MTHREADS TRUNC_DIVIDE_")
    if not A.dtype.is_floating_point and not A.dtype.is_complex:
        validate_inplace_cast(A, B, kind="DEFAULT")
    if isinstance(B, torch.Tensor):
        if A.is_floating_point() or B.is_floating_point():
            return trunc_div_func(A, B, out0=A)
        else:
            return trunc_div_int_func(A, B, out0=A)
    else:
        if A.is_floating_point() or isinstance(B, float):
            return trunc_div_func_tensor_scalar(A, B, out0=A)
        else:
            return trunc_div_int_func_tensor_scalar(A, B, out0=A)


def floor_divide(A, B):
    logger.debug("GEMS_MTHREADS FLOOR_DIVIDE")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        if _can_flat_floor(A, B):
            out = torch.empty_like(A)
            return _launch_flat_floor(A, B, out, inplace=False)
        return floor_div_func(A, B)
    elif isinstance(A, torch.Tensor):
        return floor_div_func_tensor_scalar(A, B)
    elif isinstance(B, torch.Tensor):
        return floor_div_func_scalar_tensor(A, B)
    else:
        # Both scalar (matches the generic implementation).
        return torch.tensor(A // B)


def floor_divide_(A, B):
    logger.debug("GEMS_MTHREADS FLOOR_DIVIDE_")
    if not A.dtype.is_floating_point and not A.dtype.is_complex:
        validate_inplace_cast(A, B, kind="DEFAULT")
    if isinstance(B, torch.Tensor):
        if _can_flat_floor(A, B):
            return _launch_flat_floor(A, B, A, inplace=True)
        return floor_div_func(A, B, out0=A)
    else:
        return floor_div_func_tensor_scalar(A, B, out0=A)


def div_mode(A, B, rounding_mode=None):
    logger.debug("GEMS_MTHREADS DIV_MODE")
    if rounding_mode is None:
        return true_divide(A, B)
    elif rounding_mode == "trunc":
        return trunc_divide(A, B)
    elif rounding_mode == "floor":
        return floor_divide(A, B)
    else:
        raise ValueError(f"Invalid rounding_mode: {rounding_mode}")


def div_mode_(A, B, rounding_mode=None):
    logger.debug("GEMS_MTHREADS DIV_MODE_")
    if rounding_mode is None:
        return true_divide_(A, B)
    elif rounding_mode == "trunc":
        return trunc_divide_(A, B)
    elif rounding_mode == "floor":
        return floor_divide_(A, B)
    else:
        raise ValueError(f"Invalid rounding_mode: {rounding_mode}")
