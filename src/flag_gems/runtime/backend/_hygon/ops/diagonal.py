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

"""Low-overhead ``diagonal_backward`` / ``diagonal_copy`` kernels for Hygon.

The benchmark harness times these operators inside ``flag_gems.use_gems`` and
flushes the L2 cache with a 256 MB ``zero_`` (a ~225 us device op) before each
iteration.  Any Python / dispatch overhead above that window leaks into the
measured device latency.

The generic implementations are host bound on Hygon:

* ``diagonal_backward`` runs ``torch.zeros`` (dispatched to the FlagGems
  ``zeros`` kernel: ~85-120 us of host time) followed by a ``pointwise_dynamic``
  copy kernel (~55 us host) into a diagonal view, so small matrices measure
  ~105 us (native ~12 us) and 4096x4096 measures ~165 us (native ~42-72 us).
* ``diagonal_copy`` views the diagonal and launches a rank-N ``pointwise_dynamic``
  copy kernel whose wrapper costs ~95 us of host time; the 256x512x1024 case
  also suffers because the pointwise kernel reads the strided diagonal one
  element per lane.

Both overrides launch a single raw Triton kernel with direct stride arithmetic
(zero for off-diagonal elements for the backward, strided gather for the copy)
through the cached :mod:`raw_launch` runner, avoiding every nested torch op and
every Python Triton dispatch layer.  Shapes whose dimensions are powers of two
use shift/mask index decode; other shapes use a runtime-division fallback.
Triton scalar specialization is kept for the element count ``n`` (marking it
``do_not_specialize`` removes its 16-byte divisibility and makes the generated
code 3-5x slower on 16M elements) while the remaining index scalars are passed
at runtime so one compiled kernel serves all shapes/dtypes.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .raw_launch import get_launch

logger = logging.getLogger(__name__)

_MAX_DIMS = 8
_INT32_LIMIT = (1 << 31) - 1
_FAST_MAX_NUMEL = 1 << 30

_BWD_PLANS = {}
_BWD_PLAN_LIMIT = 256
_COPY_PLANS = {}
_COPY_PLAN_LIMIT = 256


@triton.jit(
    do_not_specialize=[
        "offset",
        "gd",
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "m5",
        "m6",
        "m7",
        "sh0",
        "sh1",
        "sh2",
        "sh3",
        "sh4",
        "sh5",
        "sh6",
        "sh7",
        "st0",
        "st1",
        "st2",
        "st3",
        "st4",
        "st5",
        "st6",
        "st7",
    ]
)
def _diag_bwd_pow2_kernel(
    out_ptr,
    grad_ptr,
    n,
    offset,
    gd,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    sh0,
    sh1,
    sh2,
    sh3,
    sh4,
    sh5,
    sh6,
    sh7,
    st0,
    st1,
    st2,
    st3,
    st4,
    st5,
    st6,
    st7,
    D1: tl.constexpr,
    D2: tl.constexpr,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    masks = (m0, m1, m2, m3, m4, m5, m6, m7)
    shifts = (sh0, sh1, sh2, sh3, sh4, sh5, sh6, sh7)
    strides = (st0, st1, st2, st3, st4, st5, st6, st7)
    pid = tl.program_id(0)
    x = pid * BLOCK + tl.arange(0, BLOCK)
    mask = x < n
    q = x
    off = tl.zeros([BLOCK], dtype=tl.int32)
    c1 = tl.zeros([BLOCK], dtype=tl.int32)
    c2 = tl.zeros([BLOCK], dtype=tl.int32)
    for d in tl.static_range(NDIM - 1, -1, -1):
        c = q & masks[d]
        q = q >> shifts[d]
        if d == D1:
            c1 = c
        elif d == D2:
            c2 = c
        else:
            off += c * strides[d]
    on = (c2 - c1) == offset
    t = tl.where(offset >= 0, c1, c2)
    t = tl.where(on, t, 0)
    g = tl.load(grad_ptr + off + t * gd, mask=mask & on, other=0)
    z = tl.zeros([BLOCK], dtype=out_ptr.dtype.element_ty)
    tl.store(out_ptr + x, tl.where(on, g, z), mask=mask)


@triton.jit(
    do_not_specialize=[
        "offset",
        "gd",
        "s0",
        "s1",
        "s2",
        "s3",
        "s4",
        "s5",
        "s6",
        "s7",
        "st0",
        "st1",
        "st2",
        "st3",
        "st4",
        "st5",
        "st6",
        "st7",
    ]
)
def _diag_bwd_general_kernel(
    out_ptr,
    grad_ptr,
    n,
    offset,
    gd,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    st0,
    st1,
    st2,
    st3,
    st4,
    st5,
    st6,
    st7,
    D1: tl.constexpr,
    D2: tl.constexpr,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    sizes = (s0, s1, s2, s3, s4, s5, s6, s7)
    strides = (st0, st1, st2, st3, st4, st5, st6, st7)
    pid = tl.program_id(0)
    x = pid * BLOCK + tl.arange(0, BLOCK)
    mask = x < n
    q = x
    off = tl.zeros([BLOCK], dtype=tl.int32)
    c1 = tl.zeros([BLOCK], dtype=tl.int32)
    c2 = tl.zeros([BLOCK], dtype=tl.int32)
    for d in tl.static_range(NDIM - 1, -1, -1):
        sd = sizes[d]
        c = q % sd
        q = q // sd
        if d == D1:
            c1 = c
        elif d == D2:
            c2 = c
        else:
            off += c * strides[d]
    on = (c2 - c1) == offset
    t = tl.where(offset >= 0, c1, c2)
    t = tl.where(on, t, 0)
    g = tl.load(grad_ptr + off + t * gd, mask=mask & on, other=0)
    z = tl.zeros([BLOCK], dtype=out_ptr.dtype.element_ty)
    tl.store(out_ptr + x, tl.where(on, g, z), mask=mask)


@triton.jit(
    do_not_specialize=[
        "base",
        "diag_stride",
        "lmask",
        "lshift",
        "km0",
        "km1",
        "km2",
        "km3",
        "km4",
        "km5",
        "km6",
        "km7",
        "ksh0",
        "ksh1",
        "ksh2",
        "ksh3",
        "ksh4",
        "ksh5",
        "ksh6",
        "ksh7",
        "kst0",
        "kst1",
        "kst2",
        "kst3",
        "kst4",
        "kst5",
        "kst6",
        "kst7",
    ]
)
def _diag_copy_pow2_kernel(
    in_ptr,
    out_ptr,
    n,
    base,
    diag_stride,
    lmask,
    lshift,
    km0,
    km1,
    km2,
    km3,
    km4,
    km5,
    km6,
    km7,
    ksh0,
    ksh1,
    ksh2,
    ksh3,
    ksh4,
    ksh5,
    ksh6,
    ksh7,
    kst0,
    kst1,
    kst2,
    kst3,
    kst4,
    kst5,
    kst6,
    kst7,
    N_KEPT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    kmasks = (km0, km1, km2, km3, km4, km5, km6, km7)
    kshifts = (ksh0, ksh1, ksh2, ksh3, ksh4, ksh5, ksh6, ksh7)
    kstrides = (kst0, kst1, kst2, kst3, kst4, kst5, kst6, kst7)
    pid = tl.program_id(0)
    y = pid * BLOCK + tl.arange(0, BLOCK)
    mask = y < n
    t = y & lmask
    rem = y >> lshift
    src = t * diag_stride + base
    for k in tl.static_range(N_KEPT - 1, -1, -1):
        c = rem & kmasks[k]
        rem = rem >> kshifts[k]
        src += c * kstrides[k]
    v = tl.load(in_ptr + src, mask=mask)
    tl.store(out_ptr + y, v, mask=mask)


@triton.jit(
    do_not_specialize=[
        "base",
        "diag_stride",
        "diag_len",
        "ks0",
        "ks1",
        "ks2",
        "ks3",
        "ks4",
        "ks5",
        "ks6",
        "ks7",
        "kst0",
        "kst1",
        "kst2",
        "kst3",
        "kst4",
        "kst5",
        "kst6",
        "kst7",
    ]
)
def _diag_copy_general_kernel(
    in_ptr,
    out_ptr,
    n,
    base,
    diag_stride,
    diag_len,
    ks0,
    ks1,
    ks2,
    ks3,
    ks4,
    ks5,
    ks6,
    ks7,
    kst0,
    kst1,
    kst2,
    kst3,
    kst4,
    kst5,
    kst6,
    kst7,
    N_KEPT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    ksizes = (ks0, ks1, ks2, ks3, ks4, ks5, ks6, ks7)
    kstrides = (kst0, kst1, kst2, kst3, kst4, kst5, kst6, kst7)
    pid = tl.program_id(0)
    y = pid * BLOCK + tl.arange(0, BLOCK)
    mask = y < n
    t = y % diag_len
    rem = y // diag_len
    src = t * diag_stride + base
    for k in tl.static_range(N_KEPT - 1, -1, -1):
        c = rem % ksizes[k]
        rem = rem // ksizes[k]
        src += c * kstrides[k]
    v = tl.load(in_ptr + src, mask=mask)
    tl.store(out_ptr + y, v, mask=mask)


def _pad8(values, fill):
    values = list(values)
    return values + [fill] * (8 - len(values))


def _is_pow2(x):
    return x > 0 and (x & (x - 1)) == 0


def _bwd_config(n, dtype):
    if n >= (1 << 22):
        if dtype in (torch.float16, torch.bfloat16):
            return 4096, 8
        return 2048, 8
    if n >= (1 << 19):
        return 2048, 8
    return 1024, 4


def _copy_config(n, dtype):
    if n >= (1 << 16):
        return 128, 4
    return 256, 4


def _current_device():
    try:
        return torch._C._cuda_getDevice()
    except Exception:
        return None


def _generic_backward(grad_output, input_sizes, offset, dim1, dim2):
    from flag_gems.ops.diagonal import diagonal_backward as _impl

    return _impl(grad_output, input_sizes, offset, dim1, dim2)


def _generic_copy(self, offset, dim1, dim2):
    from flag_gems.ops.diagonal_copy import diagonal_copy as _impl

    return _impl(self, offset, dim1, dim2)


def _build_backward_plan(
    sizes, d1, d2, offset, dtype, device, grad_strides, gd, n, diag_len, out, grad
):
    ndim = len(sizes)
    kept = [k for k in range(ndim) if k != d1 and k != d2]
    gs_by_dim = [0] * ndim
    for pos, k in enumerate(kept):
        gs_by_dim[k] = grad_strides[pos]
    pow2 = all(_is_pow2(s) for s in sizes)
    block, num_warps = _bwd_config(n, dtype)
    grid = (triton.cdiv(n, block), 1, 1)
    if pow2:
        masks = _pad8([s - 1 for s in sizes], 0)
        shifts = _pad8([s.bit_length() - 1 for s in sizes], 0)
        tail = (n, offset, gd, *masks, *shifts, *_pad8(gs_by_dim, 0))
        consts = (d1, d2, ndim, block)
        kernel = _diag_bwd_pow2_kernel
    else:
        tail = (n, offset, gd, *_pad8(sizes, 1), *_pad8(gs_by_dim, 0))
        consts = (d1, d2, ndim, block)
        kernel = _diag_bwd_general_kernel
    with torch_device_fn.device(device):
        launch = get_launch(
            kernel,
            grid,
            (out, grad, *tail),
            consts,
            num_warps,
            device,
        )
    return launch, tail, device


def _build_copy_plan(
    sizes, kept, diag_len, dtype, device, self_strides, base, diag_stride, n, inp, out
):
    k = len(kept)
    kept_sizes = [sizes[d] for d in kept]
    kept_strides = [self_strides[d] for d in kept]
    block, num_warps = _copy_config(n, dtype)
    grid = (triton.cdiv(n, block), 1, 1)
    if _is_pow2(diag_len) and all(_is_pow2(s) for s in kept_sizes):
        lmask = diag_len - 1
        lshift = diag_len.bit_length() - 1
        kmasks = _pad8([s - 1 for s in kept_sizes], 0)
        kshifts = _pad8([s.bit_length() - 1 for s in kept_sizes], 0)
        tail = (
            n,
            base,
            diag_stride,
            lmask,
            lshift,
            *kmasks,
            *kshifts,
            *_pad8(kept_strides, 0),
        )
        consts = (k, block)
        kernel = _diag_copy_pow2_kernel
    else:
        tail = (
            n,
            base,
            diag_stride,
            diag_len,
            *_pad8(kept_sizes, 1),
            *_pad8(kept_strides, 0),
        )
        consts = (k, block)
        kernel = _diag_copy_general_kernel
    with torch_device_fn.device(device):
        launch = get_launch(
            kernel,
            grid,
            (inp, out, *tail),
            consts,
            num_warps,
            device,
        )
    return launch, tail, device


def _fits_int32_storage(t):
    """Whether element offsets into ``t`` fit signed 32-bit index math."""
    return t.untyped_storage().size() <= _INT32_LIMIT


def diagonal_backward(grad_output, input_sizes, offset, dim1, dim2):
    logger.debug("GEMS_HYGON DIAGONAL_BACKWARD")
    sizes = tuple(input_sizes)
    ndim = len(sizes)
    grad = grad_output
    if (
        ndim < 2
        or ndim > _MAX_DIMS
        or grad.device.type != "cuda"
        or grad.is_complex()
        or grad.is_conj()
        or grad.is_neg()
        or grad.ndim != ndim - 1
    ):
        return _generic_backward(grad_output, input_sizes, offset, dim1, dim2)

    d1 = dim1 + ndim if dim1 < 0 else dim1
    d2 = dim2 + ndim if dim2 < 0 else dim2
    if not (0 <= d1 < ndim) or not (0 <= d2 < ndim) or d1 == d2:
        return _generic_backward(grad_output, input_sizes, offset, dim1, dim2)
    orig = (offset, dim1, dim2)
    if d1 > d2:
        d1, d2 = d2, d1
        offset = -offset

    s1, s2 = sizes[d1], sizes[d2]
    row0 = 0 if offset >= 0 else -offset
    col0 = row0 + offset
    diag_len = min(s1 - row0, s2 - col0)
    if diag_len < 0:
        diag_len = 0

    out = torch.empty(sizes, dtype=grad.dtype, device=grad.device)
    n = out.numel()
    if n == 0:
        return out

    kept = [k for k in range(ndim) if k != d1 and k != d2]
    expected_shape = tuple(sizes[k] for k in kept) + (diag_len,)
    if diag_len == 0 or tuple(grad.shape) != expected_shape:
        return _generic_backward(grad_output, input_sizes, *orig)
    grad_strides = grad.stride()
    gd = grad_strides[-1]
    max_off = (diag_len - 1) * gd if diag_len > 0 else 0
    for pos, k in enumerate(kept):
        if pos < grad_strides.__len__() - 1:
            max_off += (sizes[k] - 1) * grad_strides[pos]
    if n >= _FAST_MAX_NUMEL or max_off >= _INT32_LIMIT:
        return _generic_backward(grad_output, input_sizes, *orig)

    dev = out.device.index
    if dev is None:
        dev = _current_device()
    align_key = (
        (out.data_ptr() & 15) == 0,
        (grad.data_ptr() & 15) == 0,
        _fits_int32_storage(out),
        _fits_int32_storage(grad),
    )
    key = (sizes, d1, d2, offset, grad.dtype, dev, grad_strides, gd, align_key)
    plan = _BWD_PLANS.get(key)
    if plan is None:
        plan = _build_backward_plan(
            sizes,
            d1,
            d2,
            offset,
            grad.dtype,
            grad.device,
            grad_strides,
            gd,
            n,
            diag_len,
            out,
            grad,
        )
        if len(_BWD_PLANS) >= _BWD_PLAN_LIMIT:
            _BWD_PLANS.clear()
        _BWD_PLANS[key] = plan
    launch, tail, _ = plan
    if dev is None or _current_device() == dev:
        launch(out, grad, *tail)
    else:
        with torch_device_fn.device(out.device):
            launch(out, grad, *tail)
    return out


def diagonal_copy(self, offset=0, dim1=0, dim2=1):
    logger.debug("GEMS_HYGON DIAGONAL_COPY")
    ndim = self.ndim
    if (
        ndim < 2
        or ndim > _MAX_DIMS
        or self.device.type != "cuda"
        or self.is_complex()
        or self.is_conj()
        or self.is_neg()
    ):
        return _generic_copy(self, offset, dim1, dim2)

    d1 = dim1 + ndim if dim1 < 0 else dim1
    d2 = dim2 + ndim if dim2 < 0 else dim2
    if not (0 <= d1 < ndim) or not (0 <= d2 < ndim) or d1 == d2:
        return _generic_copy(self, offset, dim1, dim2)
    orig = (offset, dim1, dim2)
    if d1 > d2:
        d1, d2 = d2, d1
        offset = -offset

    sizes = tuple(self.shape)
    s1, s2 = sizes[d1], sizes[d2]
    row0 = 0 if offset >= 0 else -offset
    col0 = row0 + offset
    diag_len = min(s1 - row0, s2 - col0)
    if diag_len < 0:
        diag_len = 0

    kept = [k for k in range(ndim) if k != d1 and k != d2]
    out_shape = tuple(sizes[k] for k in kept) + (diag_len,)
    out = torch.empty(out_shape, dtype=self.dtype, device=self.device)
    n = out.numel()
    if n == 0:
        return out

    st = self.stride()
    st1, st2 = st[d1], st[d2]
    base = row0 * st1 + col0 * st2
    diag_stride = st1 + st2
    max_src = base + (diag_len - 1) * diag_stride if diag_len > 0 else base
    for k in kept:
        max_src += (sizes[k] - 1) * st[k]
    if (
        n >= _FAST_MAX_NUMEL
        or max_src >= _INT32_LIMIT
        or base < 0
        or not _fits_int32_storage(self)
        or not _fits_int32_storage(out)
    ):
        return _generic_copy(self, *orig)

    dev = out.device.index
    if dev is None:
        dev = _current_device()
    align_key = (
        (self.data_ptr() & 15) == 0,
        (out.data_ptr() & 15) == 0,
    )
    key = (
        sizes,
        d1,
        d2,
        offset,
        self.dtype,
        dev,
        st,
        align_key,
    )
    plan = _COPY_PLANS.get(key)
    if plan is None:
        plan = _build_copy_plan(
            sizes,
            kept,
            diag_len,
            self.dtype,
            self.device,
            st,
            base,
            diag_stride,
            n,
            self,
            out,
        )
        if len(_COPY_PLANS) >= _COPY_PLAN_LIMIT:
            _COPY_PLANS.clear()
        _COPY_PLANS[key] = plan
    launch, tail, _ = plan
    if dev is None or _current_device() == dev:
        launch(self, out, *tail)
    else:
        with torch_device_fn.device(out.device):
            launch(self, out, *tail)
    return out
