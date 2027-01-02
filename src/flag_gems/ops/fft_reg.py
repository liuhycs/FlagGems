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

"""Register-resident radix-2 FFT kernels for power-of-two last dimensions.

Each program owns one row and keeps the whole length-N transform in
registers (iterative decimation-in-time Cooley-Tukey butterfly).  The
kernels are the fast path for ``aten::_fft_r2c`` / ``aten::_fft_c2r`` when
the transformed length is a power of two not larger than
``MAX_REG_FFT``; other lengths keep the direct-DFT kernels in the callers.
"""

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as _runtime_device
from flag_gems.runtime import torch_device_fn

MAX_REG_FFT = 4096

_TABLE_CACHE = {}


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fft_tables(n: int, device: torch.device):
    """Return ``(bitrev, twiddle_cos, twiddle_sin)`` for a length-n transform.

    ``twiddle_*`` concatenate the per-stage tables: stage ``s`` (block size
    ``2 ^ (s + 1)``, ``H = 2 ^ s``) starts at offset ``2 ^ s - 1`` and holds
    ``H`` entries ``exp(-2j*pi*j / 2 ^ (s + 1))`` for ``j in [0, H)``.
    """
    key = (n, device)
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    log_n = n.bit_length() - 1
    tw_r_vals = []
    tw_i_vals = []
    for s in range(log_n):
        half = 1 << s
        angles = [-2.0 * math.pi * j / (2 * half) for j in range(half)]
        tw_r_vals.extend(math.cos(angle) for angle in angles)
        tw_i_vals.extend(math.sin(angle) for angle in angles)
    bitrev_vals = [0]
    for _ in range(log_n):
        bitrev_vals = [2 * r for r in bitrev_vals] + [2 * r + 1 for r in bitrev_vals]
    bitrev = torch.tensor(bitrev_vals, device=device, dtype=torch.int32)
    tw_r = torch.tensor(tw_r_vals, device=device, dtype=torch.float32)
    tw_i = torch.tensor(tw_i_vals, device=device, dtype=torch.float32)
    _TABLE_CACHE[key] = (bitrev, tw_r, tw_i)
    return bitrev, tw_r, tw_i


@triton.jit
def _fft_stage(
    xr,
    xi,
    twr,
    twi,
    B: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    if USE_GATHER:
        # Index-based butterfly.  The Ascend backend miscompiles composed
        # 3-D trans/reshape/split butterfly stages, so it uses gathers over
        # the register vector instead of the layout-shuffling formulation.
        offs = tl.arange(0, N)
        bit = offs & H
        i0 = offs - bit
        i1 = i0 + H
        ar = tl.gather(xr, i0, axis=0)
        br = tl.gather(xr, i1, axis=0)
        ai = tl.gather(xi, i0, axis=0)
        bi = tl.gather(xi, i1, axis=0)
        j = offs & (H - 1)
        wr = tl.load(twr + j)
        wi = tl.load(twi + j)
        tr = br * wr - bi * wi
        ti = br * wi + bi * wr
        sign = tl.where(bit == 0, 1.0, -1.0)
        return ar + sign * tr, ai + sign * ti
    # Butterfly on blocks of 2H elements: (B, 2, H) -> split the two halves.
    xr3 = tl.trans(tl.reshape(xr, (B, 2, H)), 0, 2, 1)
    xi3 = tl.trans(tl.reshape(xi, (B, 2, H)), 0, 2, 1)
    ar, br = tl.split(xr3)
    ai, bi = tl.split(xi3)
    j = tl.arange(0, H)[None, :]
    wr = tl.load(twr + j)
    wi = tl.load(twi + j)
    tr = br * wr - bi * wi
    ti = br * wi + bi * wr
    yr = tl.trans(tl.join(ar + tr, ar - tr), 0, 2, 1)
    yi = tl.trans(tl.join(ai + ti, ai - ti), 0, 2, 1)
    return tl.reshape(yr, (N,)), tl.reshape(yi, (N,))


@triton.jit
def _r2c_reg_kernel(
    x_ptr,
    out_r,
    out_i,
    bitrev,
    twr,
    twi,
    row_stride,
    K,
    scale,
    N: tl.constexpr,
    LOG_N: tl.constexpr,
    ONESIDED: tl.constexpr,
    DBL: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    rev = tl.load(bitrev + offs)
    xr = tl.load(x_ptr + row * row_stride + rev).to(tl.float32)
    xi = tl.zeros([N], dtype=tl.float32)
    for s in tl.static_range(LOG_N):
        xr, xi = _fft_stage(
            xr,
            xi,
            twr + (1 << s) - 1,
            twi + (1 << s) - 1,
            N // (2 << s),
            1 << s,
            N,
            USE_GATHER,
        )
    xr = xr * scale
    xi = xi * scale
    if ONESIDED:
        kmask = offs < K
        if DBL > 0:
            dbl_mask = (offs >= 1) & (offs < DBL)
            xr = tl.where(dbl_mask, xr * 2.0, xr)
            xi = tl.where(dbl_mask, xi * 2.0, xi)
        xo = row * K + offs
        tl.store(out_r + xo, xr, mask=kmask)
        tl.store(out_i + xo, xi, mask=kmask)
    else:
        xo = row * N + offs
        tl.store(out_r + xo, xr)
        tl.store(out_i + xo, xi)


@triton.jit
def _c2c_reg_kernel(
    in_r,
    in_i,
    out_r,
    out_i,
    bitrev,
    twr,
    twi,
    in_stride,
    out_stride,
    scale,
    N: tl.constexpr,
    LOG_N: tl.constexpr,
    INVERSE: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    rev = tl.load(bitrev + offs)
    xr = tl.load(in_r + row * in_stride + rev).to(tl.float32)
    xi = tl.load(in_i + row * in_stride + rev).to(tl.float32)
    if INVERSE:
        xi = -xi
    for s in tl.static_range(LOG_N):
        xr, xi = _fft_stage(
            xr,
            xi,
            twr + (1 << s) - 1,
            twi + (1 << s) - 1,
            N // (2 << s),
            1 << s,
            N,
            USE_GATHER,
        )
    if INVERSE:
        xi = -xi
    xr = xr * scale
    xi = xi * scale
    xo = row * out_stride + offs
    tl.store(out_r + xo, xr)
    tl.store(out_i + xo, xi)


@triton.jit
def _c2r_reg_kernel(
    in_r,
    in_i,
    out_ptr,
    bitrev,
    twr,
    twi,
    in_stride,
    row_stride,
    scale,
    N_IN: tl.constexpr,
    N_OUT: tl.constexpr,
    LOG_N_OUT: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    """Inverse (unscaled) transform of a onesided spectrum, real output.

    The last-dimension input has ``N_IN`` onesided bins; the real output has
    ``N_OUT`` samples.  The full Hermitian spectrum is rebuilt in-register
    (bins 1..N_OUT/2-1 doubled via conjugation, missing bins zero) and the
    inverse transform is evaluated; the real part is stored scaled by
    ``scale``.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, N_OUT)
    # Natural-order index k for the lane that the DIT butterfly expects at
    # bit-reversed position: the kernel loads lane i at position bitrev[i],
    # so lane i must hold spectrum bin k = bitrev[i] ... instead, load the
    # spectrum in natural order and apply a bit-reversal permutation through
    # the butterfly's input index: x[i] = S[bitrev[i]].
    rev = tl.load(bitrev + offs)
    # k = rev: bins 0..N_IN-1 come from the input; bins above are conjugates
    # of N_OUT - k (which may themselves exceed N_IN and are then zero).
    k = rev
    half = N_OUT // 2
    mirror = N_OUT - k
    direct = k < N_IN
    conj = (k > half) & (mirror < N_IN) & (mirror >= 0)
    is_nyq = (N_OUT % 2 == 0) & (k == half)
    src = tl.where(direct, k, tl.where(conj, mirror, 0))
    valid_src = direct | conj | is_nyq
    vr = tl.load(in_r + row * in_stride + src, mask=valid_src, other=0.0).to(tl.float32)
    vi = tl.load(in_i + row * in_stride + src, mask=valid_src, other=0.0).to(tl.float32)
    # Hermitian reconstruction: DC and Nyquist are real (imag zeroed by the
    # caller's c2r contract, kept here for safety); conjugate mirrored bins.
    vi = tl.where(conj, -vi, vi)
    vi = tl.where(is_nyq, 0.0, vi)
    vr = tl.where(valid_src, vr, 0.0)
    # Inverse transform via the conjugate trick: IDFT(S) = conj(DFT(conj(S)))/N
    xi = -vi
    for s in tl.static_range(LOG_N_OUT):
        vr, xi = _fft_stage(
            vr,
            xi,
            twr + (1 << s) - 1,
            twi + (1 << s) - 1,
            N_OUT // (2 << s),
            1 << s,
            N_OUT,
            USE_GATHER,
        )
    xo = row * row_stride + offs
    tl.store(out_ptr + xo, (vr * scale), mask=offs < N_OUT)


def run_r2c(x: torch.Tensor, onesided: bool, scale: float, double_bins: int = 0):
    """Compute the r2c transform of ``x`` along the last dim (power of two)."""
    n = x.shape[-1]
    k = n // 2 + 1 if onesided else n
    shape = list(x.shape[:-1]) + [k]
    x2 = x.contiguous().reshape(-1, n)
    rows = x2.shape[0]
    if rows == 0 or k == 0:
        return torch.empty(shape, dtype=torch.complex64, device=x.device)
    out_r = torch.empty((rows, k), device=x.device, dtype=torch.float32)
    out_i = torch.empty((rows, k), device=x.device, dtype=torch.float32)
    bitrev, tw_r, tw_i = fft_tables(n, x.device)
    with torch_device_fn.device(x.device):
        _r2c_reg_kernel[(rows,)](
            x2,
            out_r,
            out_i,
            bitrev,
            tw_r,
            tw_i,
            x2.stride(0),
            k,
            scale,
            N=n,
            LOG_N=n.bit_length() - 1,
            ONESIDED=onesided,
            DBL=double_bins,
            USE_GATHER=_runtime_device.vendor_name == "ascend",
            num_warps=4,
        )
    return torch.view_as_complex(
        torch.cat((out_r.unsqueeze(-1), out_i.unsqueeze(-1)), dim=-1)
    ).reshape(shape)


def run_c2c(x: torch.Tensor, inverse: bool, scale: float):
    """Compute the c2c transform of complex ``x`` along the last dim."""
    n = x.shape[-1]
    shape = list(x.shape)
    x2 = x.contiguous().reshape(-1, n)
    rows = x2.shape[0]
    if rows == 0:
        return torch.empty(shape, dtype=torch.complex64, device=x.device)
    plane = torch.view_as_real(x2)
    in_r = plane[..., 0].contiguous()
    in_i = plane[..., 1].contiguous()
    out_r = torch.empty_like(in_r)
    out_i = torch.empty_like(in_i)
    bitrev, tw_r, tw_i = fft_tables(n, x.device)
    with torch_device_fn.device(x.device):
        _c2c_reg_kernel[(rows,)](
            in_r,
            in_i,
            out_r,
            out_i,
            bitrev,
            tw_r,
            tw_i,
            in_r.stride(0),
            out_r.stride(0),
            scale,
            N=n,
            LOG_N=n.bit_length() - 1,
            INVERSE=inverse,
            USE_GATHER=_runtime_device.vendor_name == "ascend",
            num_warps=4,
        )
    return torch.view_as_complex(
        torch.cat((out_r.unsqueeze(-1), out_i.unsqueeze(-1)), dim=-1)
    ).reshape(shape)


def run_c2r(x: torch.Tensor, out_len: int, scale: float, double_bins: int = 0):
    """Compute the c2r transform of the onesided complex ``x`` (last dim)."""
    n_in = x.shape[-1]
    shape = list(x.shape[:-1]) + [out_len]
    x2 = x.contiguous().reshape(-1, n_in)
    rows = x2.shape[0]
    if rows == 0 or out_len == 0:
        return torch.empty(shape, dtype=torch.float32, device=x.device)
    plane = torch.view_as_real(x2)
    in_r = plane[..., 0].contiguous()
    in_i = plane[..., 1].contiguous()
    out = torch.empty((rows, out_len), device=x.device, dtype=torch.float32)
    bitrev, tw_r, tw_i = fft_tables(out_len, x.device)
    with torch_device_fn.device(x.device):
        _c2r_reg_kernel[(rows,)](
            in_r,
            in_i,
            out,
            bitrev,
            tw_r,
            tw_i,
            in_r.stride(0),
            out.stride(0),
            scale,
            N_IN=n_in,
            N_OUT=out_len,
            LOG_N_OUT=out_len.bit_length() - 1,
            USE_GATHER=_runtime_device.vendor_name == "ascend",
            num_warps=4,
        )
    return out.reshape(shape)
