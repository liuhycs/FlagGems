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
MUSA libdevice compatibility patches for MThreads.

Applied when the ``_mthreads`` backend package is imported, i.e. before
``flag_gems.utils.triton_lang_helper`` binds ``tl_extra_shim``:

* ``div_rn`` / ``div_rz`` (fp32) lower to slow ``__mt_div_*`` externs
  (~17x slower than the hardware ``/`` on MTT S5000).  The replacements use
  a Newton-refined reciprocal with an fma correction so the quotient is
  correctly rounded, matching the libdevice result on normal values.
* ``add_rn`` gains an fp32 path (MUSA only provides the fp64 overload), so
  kernels such as ``atan`` backward compile again.
* ``isnan`` / ``isinf`` return ``bool`` like the CUDA libdevice instead of
  ``int32``; ``int32`` breaks boolean expressions such as ``~isnan(x)``.
"""

import triton
import triton.language as tl
from triton.language.extra.musa import libdevice as _libdevice

_ORIG_ISNAN = _libdevice.isnan
_ORIG_ISINF = _libdevice.isinf


@triton.jit
def _div_rn_f32(x, y):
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
def _div_rz_f32(x, y):
    q = _div_rn_f32(x, y)
    r = tl.math.fma(-q, y, x)
    overshoot = (r != 0) & (((r < 0) ^ (y < 0)) != (q < 0))
    q_finite = (q - q) == 0.0
    step = (q != 0) & q_finite & overshoot
    prev = (q.to(tl.int32, bitcast=True) - 1).to(tl.float32, bitcast=True)
    return tl.where(step, prev, q)


@triton.jit
def _div_rn(x, y):
    return _div_rn_f32(tl.cast(x, tl.float32), tl.cast(y, tl.float32))


@triton.jit
def _div_rz(x, y):
    return _div_rz_f32(tl.cast(x, tl.float32), tl.cast(y, tl.float32))


@triton.jit
def _add_rn(x, y):
    return x + y


@triton.jit
def _isnan(x):
    return _ORIG_ISNAN(tl.cast(x, tl.float32)) != 0


@triton.jit
def _isinf(x):
    return _ORIG_ISINF(tl.cast(x, tl.float32)) != 0


def _install():
    _libdevice.div_rn = _div_rn
    _libdevice.div_rz = _div_rz
    _libdevice.add_rn = _add_rn
    _libdevice.isnan = _isnan
    _libdevice.isinf = _isinf


_install()
