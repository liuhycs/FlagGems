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

import logging
import math
import numbers
from dataclasses import replace

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.arithmetic_contracts import normalize_binary_devices
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.pointwise_dynamic import ComplexMode
from flag_gems.utils.scalar_promotion import (
    FP8_STORAGE_DTYPES,
    cast_operand,
    kernel_dtype,
    narrow_ascend_weak_fp64_tensors,
    pointwise_output,
    promoted_dtypes,
    scalar_payload,
)
from flag_gems.utils.triton_lang_extension import div_rn, fmod, trunc

logger = logging.getLogger(__name__)

_NVIDIA_TRUE_DIV_RN = tl.constexpr(runtime_device.vendor_name == "nvidia")


# ---------------------------------------------------------------------------
# MetaX C550 flat fast path
# ---------------------------------------------------------------------------
# The generic pointwise kernels materialise each tile through block pointers
# and a grid-stride loop; on C550 that costs 1-4x more than a flat kernel
# issuing one unmasked load/store per 1024-element tile with num_warps=4
# (and up to 6x on the 1G shapes).  Gated on the metax vendor so every other
# backend keeps the existing kernels.
_METAX = runtime_device.vendor_name == "metax"
_METAX_BLOCK = 1024
_METAX_SCALAR_BLOCK = 2048
_METAX_WARPS = 4
_METAX_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_METAX_PLANS = {}
_METAX_DRIVER = None
_METAX_KNOBS = None
# C550's tensor/scalar division lowers to an approximate reciprocal product
# and is not correctly rounded.  One FMA Newton step on a scalar whose
# reciprocal is normal in fp32 reproduces the correctly rounded quotient bit
# for bit; outside this range div_rn is used.
_METAX_RECIP_MIN = 1e-12
_METAX_RECIP_MAX = 1e12
try:  # low-overhead launch path (see _metax_launch)
    from triton import knobs as _triton_knobs
    from triton.runtime import driver as _triton_driver
except Exception:  # pragma: no cover
    _triton_knobs = None
    _triton_driver = None


@triton.jit
def _metax_floor_value(x, y, q):
    # floor(x / y) from a correctly rounded fp32 quotient q.  One FMA residual
    # decides the -1 step; the +1 step only triggers when the true quotient
    # sits on an integer boundary wider than an fp32 ulp, so it is checked
    # with a second residual against qf + 1.
    inf = float("inf")
    qf = tl.floor(q)
    rem = tl.math.fma(-qf, y, x)
    down = (rem != 0.0) & ((rem < 0.0) != (y < 0.0))
    rn = tl.math.fma(-(qf + 1.0), y, x)
    up = (rn == 0.0) | ((rn < 0.0) == (y < 0.0))
    res = tl.where(down, qf - 1.0, tl.where(up, qf + 1.0, qf))
    res = tl.where(tl.abs(x) == inf, tl.where(y == 0.0, q, float("nan")), res)
    opposite = (x < 0.0) != (y < 0.0)
    yinf = tl.where(
        x != x, float("nan"), tl.where(x == 0.0, q, tl.where(opposite, -1.0, 0.0))
    )
    res = tl.where(tl.abs(y) == inf, yinf, res)
    return tl.where((x != x) | (y != y), float("nan"), res)


@triton.jit
def _metax_trunc_value(q):
    return tl.where(q >= 0.0, tl.floor(q), tl.ceil(q))


@triton.jit
def _metax_quotient(x, val, inv, NEWTON: tl.constexpr):
    if NEWTON:
        q = x * inv
        r = tl.where(tl.abs(q) < float("inf"), tl.math.fma(-q, val, x), 0.0)
        q = tl.math.fma(r, inv, q)
        q = tl.where((x == 0.0) & (val == val), x * tl.where(val < 0.0, -1.0, 1.0), q)
    else:
        q = div_rn(x, val)
    return q


@triton.jit(do_not_specialize=["n", "val", "inv"])
def _metax_div_flat_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n,
    val,
    inv,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    A_SCALAR: tl.constexpr,
    B_SCALAR: tl.constexpr,
    B_ONE_ELEM: tl.constexpr,
    NEWTON: tl.constexpr,
    INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    if INT64:
        base = pid.to(tl.int64) * BLOCK
        offs = base + tl.arange(0, BLOCK).to(tl.int64)
    else:
        base = pid * BLOCK
        offs = base + tl.arange(0, BLOCK)
    full = base + BLOCK <= n
    if full:
        if A_SCALAR:
            x = val
        else:
            x = tl.load(x_ptr + offs).to(tl.float32)
        if B_SCALAR:
            y = val
        elif B_ONE_ELEM:
            y = tl.load(y_ptr).to(tl.float32)
        else:
            y = tl.load(y_ptr + offs).to(tl.float32)
        if A_SCALAR:
            q = x / y
        elif B_SCALAR:
            q = _metax_quotient(x, val, inv, NEWTON)
        elif B_ONE_ELEM:
            q = div_rn(x, y)
        else:
            q = x / y
        if MODE == 1:
            z = _metax_trunc_value(q)
        elif MODE == 2:
            z = _metax_floor_value(x, y, q)
        else:
            z = q
        tl.store(out_ptr + offs, z.to(out_ptr.dtype.element_ty))
    else:
        mask = offs < n
        if A_SCALAR:
            x = val
        else:
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if B_SCALAR:
            y = val
        elif B_ONE_ELEM:
            y = tl.load(y_ptr).to(tl.float32)
        else:
            y = tl.load(y_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        if A_SCALAR:
            q = x / y
        elif B_SCALAR:
            q = _metax_quotient(x, val, inv, NEWTON)
        elif B_ONE_ELEM:
            q = div_rn(x, y)
        else:
            q = x / y
        if MODE == 1:
            z = _metax_trunc_value(q)
        elif MODE == 2:
            z = _metax_floor_value(x, y, q)
        else:
            z = q
        tl.store(out_ptr + offs, z.to(out_ptr.dtype.element_ty), mask=mask)


def _metax_scalar_value(scalar):
    """Return (fp32 value, reciprocal, use_newton) for a finite scalar."""
    try:
        value = float(scalar)
    except (TypeError, ValueError, OverflowError):
        return None
    value32 = float(torch.tensor(value, dtype=torch.float32).item())
    if not math.isfinite(value32):
        return None
    if value32 != 0.0 and _METAX_RECIP_MIN <= abs(value32) <= _METAX_RECIP_MAX:
        return value32, 1.0 / value32, True
    return value32, 0.0, False


def _metax_launch(x_arg, y_arg, out, n, val, inv, mode, a_scalar, b_scalar, b_one):
    global _METAX_DRIVER, _METAX_KNOBS
    # Low-precision scalar tiles need a wider block to saturate memory; the
    # floor/trunc kernels keep the narrower tile.
    if mode == 0 and b_scalar and out.dtype in (torch.float16, torch.bfloat16):
        blk = _METAX_SCALAR_BLOCK
    else:
        blk = _METAX_BLOCK
    while blk > n and blk > 16:
        blk //= 2
    grid = triton.cdiv(n, blk)
    int64 = n > 2**31 - 1
    newton = b_scalar and inv != 0.0
    dev = out.device.index
    if dev is None:
        dev = torch_device_fn.current_device()
    key = (
        dev,
        x_arg.dtype,
        out.dtype,
        blk,
        int64,
        mode,
        a_scalar,
        b_scalar,
        b_one,
        newton,
    )
    entry = _METAX_PLANS.get(key)
    if entry is None:
        # Compile without launching: the x_arg == out in-place plans must run
        # the kernel exactly once per call.
        compiled = _metax_div_flat_kernel.warmup(
            x_arg,
            y_arg,
            out,
            n,
            val,
            inv,
            BLOCK=blk,
            MODE=mode,
            A_SCALAR=a_scalar,
            B_SCALAR=b_scalar,
            B_ONE_ELEM=b_one,
            NEWTON=newton,
            INT64=int64,
            num_warps=_METAX_WARPS,
            grid=(grid,),
        )
        compiled._init_handles()
        if _METAX_DRIVER is None:
            _METAX_DRIVER = _triton_driver
            _METAX_KNOBS = _triton_knobs
        entry = (
            compiled.run,
            compiled.function,
            compiled.packed_metadata,
            (blk, mode, a_scalar, b_scalar, b_one, newton, int64),
        )
        if len(_METAX_PLANS) >= 256:
            _METAX_PLANS.clear()
        _METAX_PLANS[key] = entry
    run, fn, meta, consts = entry
    stream = _METAX_DRIVER.active.get_current_stream(dev)
    run(
        grid,
        1,
        1,
        stream,
        fn,
        meta,
        None,
        _METAX_KNOBS.runtime.launch_enter_hook,
        _METAX_KNOBS.runtime.launch_exit_hook,
        x_arg,
        y_arg,
        out,
        n,
        val,
        inv,
        *consts,
    )


def _metax_flat_divide(A, B, output, mode):
    """Flat C550 fast path for contiguous float division; True if handled."""
    if not _METAX or _triton_driver is None:
        return False
    if output.dtype not in _METAX_FLOAT_DTYPES or output.ndim == 0:
        return False
    n = output.numel()
    if n == 0 or not output.is_contiguous():
        return False
    a_tensor = isinstance(A, torch.Tensor)
    b_tensor = isinstance(B, torch.Tensor)
    if a_tensor and b_tensor:
        if not (A.is_contiguous() and B.is_contiguous()):
            return False
        if A.dtype != output.dtype or B.dtype != output.dtype:
            return False
        if A.shape != output.shape:
            return False
        if B.shape == output.shape:
            _metax_launch(A, B, output, n, 0.0, 0.0, mode, False, False, False)
            return True
        if B.numel() == 1:
            _metax_launch(A, B, output, n, 0.0, 0.0, mode, False, False, True)
            return True
        return False
    if a_tensor:
        if not isinstance(B, numbers.Real) or isinstance(B, bool):
            return False
        if not A.is_contiguous():
            return False
        if A.shape != output.shape or A.dtype != output.dtype:
            return False
        info = _metax_scalar_value(B)
        if info is None:
            return False
        val, inv, _ = info
        _metax_launch(A, output, output, n, val, inv, mode, False, True, False)
        return True
    if b_tensor:
        if not isinstance(A, numbers.Real) or isinstance(A, bool):
            return False
        if not B.is_contiguous():
            return False
        if B.shape != output.shape or B.dtype != output.dtype:
            return False
        info = _metax_scalar_value(A)
        if info is None:
            return False
        val, _, _ = info
        _metax_launch(B, B, output, n, val, 0.0, mode, True, False, False)
        return True
    return False


@pointwise_dynamic(
    is_tensor=[True, True, True, True],
    num_outputs=2,
    promotion_methods=[
        (0, 1, 2, 3, "INT_TO_FLOAT"),
        (0, 1, 2, 3, "INT_TO_FLOAT"),
    ],
)
@triton.jit
def div_complex_kernel(ar, ai, br, bi):
    # Smith's method: avoid overflow by dividing by the larger component
    abs_br = tl.abs(br)
    abs_bi = tl.abs(bi)
    use_br = abs_br >= abs_bi

    # When |br| >= |bi|: ratio = bi/br, denom = br + bi*ratio
    ratio1 = tl.where(br == 0, 0.0, bi / br)
    denom1 = br + bi * ratio1
    real1 = (ar + ai * ratio1) / denom1
    imag1 = (ai - ar * ratio1) / denom1

    # When |bi| > |br|: ratio = br/bi, denom = bi + br*ratio
    ratio2 = tl.where(bi == 0, 0.0, br / bi)
    denom2 = bi + br * ratio2
    real2 = (ar * ratio2 + ai) / denom2
    imag2 = (ai * ratio2 - ar) / denom2

    real = tl.where(use_br, real1, real2)
    imag = tl.where(use_br, imag1, imag2)
    return real, imag


@pointwise_dynamic(promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def true_div_func(x, y):
    return x / y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def true_div_func_tensor_scalar(x, y):
    return x / y


@pointwise_dynamic(is_tensor=[False, True], promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def true_div_func_scalar_tensor(x, y):
    return x / y


# Register complex support
true_div_func.register_complex(mode=ComplexMode.CROSS, cross_kernel=div_complex_kernel)
true_div_func_tensor_scalar.register_complex(
    mode=ComplexMode.CROSS, tensorize_scalars=True, fallback_target=true_div_func
)
true_div_func_scalar_tensor.register_complex(
    mode=ComplexMode.CROSS, tensorize_scalars=True, fallback_target=true_div_func
)


def _trunc_divide_scalars(A, B):
    """Both operands are Python/NumPy scalars: mirror aten's wrapped-number
    semantics for ``div(..., rounding_mode="trunc")``.

    A plain ``A / B`` is wrong twice over: it does not truncate, and it turns
    int inputs into a float result. aten promotes two int scalars to int64 and
    truncates toward zero; any float operand promotes to the default float
    dtype. Bool operands are rejected, and int division by zero raises, as they
    do in aten.
    """
    if isinstance(A, bool) or isinstance(B, bool):
        raise NotImplementedError("\"div_trunc_cpu\" not implemented for 'Bool'")
    if isinstance(A, numbers.Integral) and isinstance(B, numbers.Integral):
        if B == 0:
            raise RuntimeError("ZeroDivisionError")
        # int() before abs() so huge NumPy ints cannot overflow the negation
        quot = abs(int(A)) // abs(int(B))
        return torch.tensor(-quot if (A < 0) != (B < 0) else quot)
    # At least one float operand: compute in the default float dtype so inf/nan
    # and the sign of zero come out exactly as torch produces them.
    a = torch.tensor(float(A), dtype=torch.get_default_dtype())
    b = torch.tensor(float(B), dtype=torch.get_default_dtype())
    return torch.trunc(a / b)


@triton.jit
def _int_floordiv(x, y):
    # TODO: request Triton to add an integer remainder builtin
    # The semantic of Triton floordiv differs from Pytorch/Numpy
    # Triton floordiv equates to
    #     (x - np.fmod(x, y)) / y
    # whereas Pytorch floordiv is
    #     (x - np.remainder(x, y)) y
    # The results show a one off difference when
    #     C1) x and y have opposite signs
    # and C2) x is not multiples of y.
    # Apart from the above, there's an erroneous case x // 0 returns -1
    # whereas in Pytorch x // 0 returns -1 if x >=0 and -2 if x < 0
    # but this special case is coalesced into the c1 and c2 check so
    # there's extra handling.
    bits: tl.constexpr = x.dtype.primitive_bitwidth
    if bits == 64:
        # 64-bit division by zero already matches ATen's CUDA reference on
        # this hardware; keep the original formula.
        r = x % y
        c1 = r != 0
        c2 = (x < 0) ^ (y < 0)
        return tl.where(c1 & c2, x // y - 1, x // y)
    # Guard the divisor before the modulo/division. Dividing by zero is
    # undefined in Triton and on Iluvatar int16 it produces wrong results
    # (and poisons the subsequent tl.where), so zero-divisor lanes divide by
    # 1 and are replaced with Pytorch's result afterwards.
    is_zero = y == 0
    y_safe = tl.where(is_zero, 1, y)
    r = x % y_safe
    c1 = r != 0
    c2 = (x < 0) ^ (y_safe < 0)
    q = tl.where(c1 & c2, x // y_safe - 1, x // y_safe)
    # Match ATen CUDA floor_divide for a zero divisor. int16/int32 return -1
    # if x >= 0 else -2; int8/uint8 return 0 when x == 0 and -1 otherwise.
    if bits == 8:
        zero_div = tl.where(x == 0, 0, -1)
    else:
        zero_div = tl.where(x < 0, -2, -1)
    return tl.where(is_zero, zero_div.to(q.dtype), q)


@triton.jit
def _ascend_floor_divide_f16_value(x, y):
    a = x.to(tl.float32)
    b = y.to(tl.float32)
    sign = (a.to(tl.int32, bitcast=True) ^ b.to(tl.int32, bitcast=True)) & (-2147483648)
    negative = sign != 0
    signed_zero = sign.to(tl.float32, bitcast=True)

    ax = tl.abs(a)
    ay = tl.abs(b)
    div = div_rn(ax, ay)
    # Larger quotients already round to infinity in the FP16 output.
    q = tl.floor(tl.where(div < 65536.0, div, 0.0))
    # Split the integral quotient so both products fit exactly in FP32.
    # Do not rely on FMA fusion in the Ascend vector lowering.
    hi = tl.floor(q * (1.0 / 256.0)) * 256.0
    lo = q - hi
    residual = (ax - hi * ay) - lo * ay
    too_high = residual < 0.0
    too_low = residual >= ay
    residual = tl.where(
        too_high, residual + ay, tl.where(too_low, residual - ay, residual)
    )
    q = q + too_low.to(tl.float32) - too_high.to(tl.float32)
    result = tl.where(negative, -(q + (residual != 0).to(tl.float32)), q)
    inf = float("inf")
    result = tl.where(div >= 65536.0, tl.where(negative, -inf, inf), result)
    result = tl.where(result == 0.0, signed_zero, result)
    result = tl.where(
        ay == inf, tl.where(negative & (ax != 0.0), -1.0, signed_zero), result
    )
    result = tl.where((a != a) | (b != b) | (ax == inf), float("nan"), result)
    return tl.where(ay == 0.0, tl.where(negative, -div, div), result)


# This residual-based kernel needs smaller tiles than the default Ascend
# pointwise kernel to fit the unified buffer, including with single buffering.
@pointwise_dynamic(
    promotion_methods=[(0, 1, "DEFAULT")],
    config=(
        replace(get_codegen_config(), max_tile_size=128)
        if runtime_device.vendor_name == "ascend"
        else None
    ),
)
@triton.jit
def _ascend_floor_divide_f16_tensors(x, y):
    return _ascend_floor_divide_f16_value(x, y)


@triton.jit
def _float_floordiv(x, y):
    # Use opmath for low precision and retain FP64 throughout fmod/div_rn.
    orig_dtype = x.dtype
    compute_dtype: tl.constexpr = (
        tl.float64 if x.dtype.is_fp64() or y.dtype.is_fp64() else tl.float32
    )
    x_fp32 = x.to(compute_dtype)
    y_fp32 = y.to(compute_dtype)

    # NOTE: fmod's sign is the same as the dividend
    remainder = fmod(x_fp32, y_fp32)
    imperfect = remainder != 0.0
    different_sign = (x_fp32 < 0) ^ (y_fp32 < 0)

    # NOTE: we have to use div_rn explicitly here
    q = div_rn(x_fp32 - remainder, y_fp32)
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
def real_divide_value(
    x,
    y,
    DTYPE: tl.constexpr,
    X_BITS: tl.constexpr,
    Y_BITS: tl.constexpr,
    MODE: tl.constexpr,
):
    # Cast original operands directly to opmath: casting via the result dtype
    # would round e.g. fp16(65504) / int64(65505) to one before truncation.
    x = cast_operand(x, DTYPE, X_BITS)
    y = cast_operand(y, DTYPE, Y_BITS)
    if MODE == 0:
        # On NVIDIA the libdevice wrapper can flush subnormals to zero.
        # Triton's FP32 intrinsic preserves both subnormals and RN rounding.
        if _NVIDIA_TRUE_DIV_RN and DTYPE == tl.float32:
            return tl.math.div_rn(x, y)
        return div_rn(x, y)
    elif MODE == 1:
        if DTYPE.is_int():
            return x // y
        else:
            return trunc(div_rn(x, y))
    else:
        if DTYPE.is_int():
            return _int_floordiv(x, y)
        else:
            return _float_floordiv(x, y)


@pointwise_dynamic(
    is_tensor=[True, True, False, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def real_div_tensor(
    x,
    y,
    DTYPE: tl.constexpr,
    X_BITS: tl.constexpr,
    Y_BITS: tl.constexpr,
    MODE: tl.constexpr,
):
    return real_divide_value(x, y, DTYPE, X_BITS, Y_BITS, MODE)


@pointwise_dynamic(
    is_tensor=[True, False, False, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def real_div_tensor_scalar(
    x,
    y,
    DTYPE: tl.constexpr,
    X_BITS: tl.constexpr,
    Y_BITS: tl.constexpr,
    MODE: tl.constexpr,
):
    return real_divide_value(x, y, DTYPE, X_BITS, Y_BITS, MODE)


@pointwise_dynamic(
    is_tensor=[False, True, False, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def real_div_scalar_tensor(
    x,
    y,
    DTYPE: tl.constexpr,
    X_BITS: tl.constexpr,
    Y_BITS: tl.constexpr,
    MODE: tl.constexpr,
):
    return real_divide_value(x, y, DTYPE, X_BITS, Y_BITS, MODE)


def _real_divide(A, B, mode, out=None, *, resize=False):
    A, B = normalize_binary_devices(A, B, inplace=out is not None and out is A)
    compute, result = promoted_dtypes(
        A,
        B,
        kind="INT_TO_FLOAT" if mode == 0 else "DEFAULT",
        allow_fp8_storage=mode == 0,
    )
    # The low-precision true-divide API returns FP32 for FP8 inputs.
    # An explicit output, including div_, still controls the storage dtype.
    if result in FP8_STORAGE_DTYPES:
        compute = result = torch.float32
    if result == torch.bool:
        raise NotImplementedError("rounded division is not implemented for Bool")
    output = pointwise_output((A, B), result, out, resize=resize)
    if (
        _METAX
        and result == output.dtype
        and compute in _METAX_FLOAT_DTYPES
        and _metax_flat_divide(A, B, output, mode)
    ):
        return output
    if (
        runtime_device.vendor_name == "ascend"
        and compute == result == output.dtype == torch.float64
    ):
        tensor, scalar = (A, B) if isinstance(A, torch.Tensor) else (B, A)
        if (
            isinstance(tensor, torch.Tensor)
            and tensor.device.type == "npu"
            and isinstance(scalar, numbers.Real)
        ):
            from flag_gems.runtime.backend._ascend.div_fp64 import scalar_divide
            from flag_gems.runtime.backend._ascend.fmod_fp64 import (
                SIGNED_FP64_SOURCE_DTYPES,
            )

            if (
                tensor.dtype == torch.float64
                or tensor.dtype in SIGNED_FP64_SOURCE_DTYPES
            ):
                return scalar_divide(
                    tensor,
                    scalar,
                    output,
                    mode,
                    reverse=not isinstance(A, torch.Tensor),
                )
    if runtime_device.vendor_name == "ascend" and compute == torch.float32:
        A, B = narrow_ascend_weak_fp64_tensors(A, B, compute)
    # Ascend cannot lower libdevice fmod for this FP16 floor-division path.
    if (
        runtime_device.vendor_name == "ascend"
        and mode == 2
        and output.dtype == torch.float16
        and isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.dtype == B.dtype == torch.float16
    ):
        return _ascend_floor_divide_f16_tensors(A, B, out0=output)
    if (
        runtime_device.vendor_name == "ascend"
        and mode == 2
        and compute == torch.float32
        and result == output.dtype == torch.float16
        and isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.dtype != torch.float64
        and B.dtype != torch.float64
    ):
        # The specialized FP16/FP16 path assumes FP16 mantissas. Keep the
        # mixed inputs in opmath without invoking Ascend libdevice fmod.
        from flag_gems.runtime.backend._ascend.fmod_fp32 import floor_divide_f32_tensors

        return floor_divide_f32_tensors(A, B, out0=output)
    x, x_bits = scalar_payload(A, compute)
    y, y_bits = scalar_payload(B, compute)
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        func = real_div_tensor
    elif isinstance(A, torch.Tensor):
        func = real_div_tensor_scalar
    else:
        func = real_div_scalar_tensor
    return func(x, y, kernel_dtype(compute), x_bits, y_bits, mode, out0=output)


def _has_complex(A, B):
    return any(
        x.is_complex() if isinstance(x, torch.Tensor) else isinstance(x, complex)
        for x in (A, B)
    )


def _complex_divide(A, B, out=None):
    A, B = normalize_binary_devices(A, B, inplace=out is not None and out is A)
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return true_div_func(A, B, out0=out)
    if isinstance(A, torch.Tensor):
        return true_div_func_tensor_scalar(A, B, out0=out)
    return true_div_func_scalar_tensor(A, B, out0=out)


def true_divide(A, B):
    logger.debug("GEMS TRUE_DIVIDE")
    if not isinstance(A, torch.Tensor) and not isinstance(B, torch.Tensor):
        return torch.tensor(A / B)
    if _has_complex(A, B):
        return _complex_divide(A, B)
    return _real_divide(A, B, 0)


def true_divide_out(A, B, out):
    logger.debug("GEMS TRUE_DIVIDE_OUT")
    if not isinstance(A, torch.Tensor) and not isinstance(B, torch.Tensor):
        return torch.tensor(A / B) if out is None else out.fill_(A / B)
    if _has_complex(A, B):
        return _complex_divide(A, B, out)
    return _real_divide(A, B, 0, out, resize=True)


def true_divide_(A, B):
    logger.debug("GEMS TRUE_DIVIDE_")
    if _has_complex(A, B):
        return _complex_divide(A, B, A)
    return _real_divide(A, B, 0, A)


def trunc_divide(A, B):
    logger.debug("GEMS TRUNC_DIVIDE")
    if not isinstance(A, torch.Tensor) and not isinstance(B, torch.Tensor):
        return _trunc_divide_scalars(A, B)
    return _real_divide(A, B, 1)


def trunc_divide_(A, B):
    logger.debug("GEMS TRUNC_DIVIDE_")
    return _real_divide(A, B, 1, A)


def floor_divide(A, B):
    logger.debug("GEMS FLOOR_DIVIDE")
    if not isinstance(A, torch.Tensor) and not isinstance(B, torch.Tensor):
        return torch.tensor(A // B)
    return _real_divide(A, B, 2)


def floor_divide_(A, B):
    logger.debug("GEMS FLOOR_DIVIDE_")
    return _real_divide(A, B, 2, A)


def div_mode(A, B, rounding_mode=None):
    logger.debug("GEMS DIV_MODE")
    if rounding_mode is None:
        return true_divide(A, B)
    elif rounding_mode == "trunc":
        return trunc_divide(A, B)
    elif rounding_mode == "floor":
        return floor_divide(A, B)
    else:
        msg = f"div expected rounding_mode to be one of None, 'trunc', or 'floor' but found {rounding_mode}."
        raise ValueError(msg)


def div_mode_(A, B, rounding_mode=None):
    logger.debug("GEMS DIV_MODE_")
    if rounding_mode is None:
        return true_divide_(A, B)
    elif rounding_mode == "trunc":
        return trunc_divide_(A, B)
    elif rounding_mode == "floor":
        return floor_divide_(A, B)
    else:
        msg = f"div expected rounding_mode to be one of None, 'trunc', or 'floor' but found {rounding_mode}."
        raise ValueError(msg)
