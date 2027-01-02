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

"""MTHREADS specialization of ``index_put`` / ``index_put_`` / ``_index_put_impl_``.

The generic implementation clones through the strided ``indexing_kernels``
path (16 ms for a 512^3 fp16 tensor) and scatters through a generated logical
kernel.  On MTT S5000 this override adds compact Triton kernels for the common
contiguous "point" (all leading axes indexed by integer tensors) and "row"
(single integer index tensor on axis 0) patterns where the result is dense in
the input layout.  Everything else (boolean masks, mixed None slices, negative
axis indices, non-contiguous inputs, unsupported dtypes, autograd) delegates
to the generic FlagGems implementation, preserving its semantics.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_put import _index_put_impl_ as _common_impl
from flag_gems.ops.index_put import index_put as _common_put
from flag_gems.ops.index_put import index_put_ as _common_put_
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_INDEX_DTYPES = (torch.int32, torch.int64)
_FAST_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int32,
    torch.int64,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
)
_LOW_PRECISION = (torch.float16, torch.bfloat16)
_PAIR_LIMIT = 256

# ---------------------------------------------------------------------------
# Native kernel capture (taken at import time, before FlagGems registers its
# own PrivateUse1 kernels, so delegation cannot recurse into FlagGems).
# ---------------------------------------------------------------------------
_NATIVE_KEYS = None
_NATIVE_IMPL = None
if hasattr(torch.library, "get_kernel") and hasattr(torch._C, "DispatchKey"):
    if hasattr(torch._C.DispatchKey, "PrivateUse1"):
        try:
            _NATIVE_KEYS = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)
            _NATIVE_IMPL = torch.library.get_kernel(
                torch.ops.aten._index_put_impl_.default, "PrivateUse1"
            )
        except Exception as exc:  # pragma: no cover - older torch builds
            logger.debug("Cannot capture native _index_put_impl_ kernel: %s", exc)
            _NATIVE_IMPL = None
_NATIVE_COPY = None
if _NATIVE_KEYS is not None:
    try:
        _NATIVE_COPY = torch.library.get_kernel(
            torch.ops.aten.copy_.default, "PrivateUse1"
        )
    except Exception:  # pragma: no cover - older torch builds
        _NATIVE_COPY = None


def _fast_clone(tensor):
    """Contiguous clone via the captured vendor copy kernel when possible."""
    if _NATIVE_COPY is not None and _is_dense_contiguous_layout(tensor):
        out = torch.empty_strided(
            tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device
        )
        _NATIVE_COPY.call_boxed(_NATIVE_KEYS, out, tensor, False)
        return out
    return tensor.clone()


def _native_point_put(out, inds, values, accumulate):
    """Invoke the vendor kernel for a contiguous point update if exact.

    Used only for low-precision ``accumulate=True`` with many updates, where
    the vendor kernel's atomic accumulation matches the tolerance contract
    and its latency is the baseline.  Returns True on success.
    """
    if _NATIVE_IMPL is None or out.device.type != "musa":
        return False
    if not out.is_contiguous():
        return False
    if out.dtype not in (*_LOW_PRECISION, torch.float32):
        return False
    if not isinstance(values, torch.Tensor) or values.device != out.device:
        return False
    if values.dtype != out.dtype or values.numel() != inds[0].numel():
        return False
    if len(inds) != out.ndim:
        return False
    if any(
        not isinstance(t, torch.Tensor)
        or t.device != out.device
        or t.dtype not in _INDEX_DTYPES
        for t in inds
    ):
        return False
    try:
        _NATIVE_IMPL.call_boxed(
            _NATIVE_KEYS, out, list(inds), values, accumulate, False
        )
        return True
    except Exception as exc:
        logger.debug("native point index_put fallback: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _wrap(v, d):
    return tl.where(v < 0, v + d, v)


@triton.jit
def _decode_point(
    i0,
    i1,
    i2,
    i3,
    s0,
    s1,
    s2,
    s3,
    d0,
    d1,
    d2,
    d3,
    is0_0,
    is0_1,
    is1_0,
    is1_1,
    is2_0,
    is2_1,
    is3_0,
    is3_1,
    idx,
    mask,
    D1,
    R: tl.constexpr,
    K: tl.constexpr,
):
    if R == 1:
        c0 = idx
        c1 = idx * 0
    else:
        c0 = idx // D1
        c1 = idx - c0 * D1
    ok = mask
    dst = tl.zeros([idx.shape[0]], dtype=tl.int64)
    if K >= 1:
        v = tl.load(i0 + c0 * is0_0 + c1 * is0_1, mask, 0).to(tl.int64)
        v = _wrap(v, d0)
        ok = ok & (v >= 0) & (v < d0)
        dst += v * s0
    if K >= 2:
        v = tl.load(i1 + c0 * is1_0 + c1 * is1_1, mask, 0).to(tl.int64)
        v = _wrap(v, d1)
        ok = ok & (v >= 0) & (v < d1)
        dst += v * s1
    if K >= 3:
        v = tl.load(i2 + c0 * is2_0 + c1 * is2_1, mask, 0).to(tl.int64)
        v = _wrap(v, d2)
        ok = ok & (v >= 0) & (v < d2)
        dst += v * s2
    if K >= 4:
        v = tl.load(i3 + c0 * is3_0 + c1 * is3_1, mask, 0).to(tl.int64)
        v = _wrap(v, d3)
        ok = ok & (v >= 0) & (v < d3)
        dst += v * s3
    return dst, ok


@triton.jit
def _point_kernel(
    out_ptr,
    val_ptr,
    i0,
    i1,
    i2,
    i3,
    s0,
    s1,
    s2,
    s3,
    d0,
    d1,
    d2,
    d3,
    is0_0,
    is0_1,
    is1_0,
    is1_1,
    is2_0,
    is2_1,
    is3_0,
    is3_1,
    vs0,
    vs1,
    D1,
    M,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
    ACC: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < M
    dst, ok = _decode_point(
        i0,
        i1,
        i2,
        i3,
        s0,
        s1,
        s2,
        s3,
        d0,
        d1,
        d2,
        d3,
        is0_0,
        is0_1,
        is1_0,
        is1_1,
        is2_0,
        is2_1,
        is3_0,
        is3_1,
        off,
        m,
        D1,
        R,
        K,
    )
    if R == 1:
        c0 = off
        c1 = off * 0
    else:
        c0 = off // D1
        c1 = off - c0 * D1
    val = tl.load(val_ptr + c0 * vs0 + c1 * vs1, m, 0.0)
    if ACC:
        tl.atomic_add(out_ptr + dst, val, mask=ok, sem="relaxed")
    else:
        tl.store(out_ptr + dst, val, mask=ok)


@triton.jit
def _row_kernel(
    out_ptr,
    val_ptr,
    i0,
    i1,
    i2,
    i3,
    s0,
    s1,
    s2,
    s3,
    d0,
    d1,
    d2,
    d3,
    is0_0,
    is0_1,
    is1_0,
    is1_1,
    is2_0,
    is2_1,
    is3_0,
    is3_1,
    vs0,
    vs1,
    D1,
    t0,
    t1,
    vts0,
    vts1,
    tail_numel,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
    TAIL_RANK: tl.constexpr,
    ACC: tl.constexpr,
    SEL_SCALAR: tl.constexpr,
):
    tile = tl.program_id(0)
    p = tl.program_id(1)
    if SEL_SCALAR:
        c0 = p * 0
        c1 = p * 0
    elif R == 1:
        c0 = p
        c1 = p * 0
    else:
        c0 = p // D1
        c1 = p - c0 * D1
    dst = tl.zeros((), dtype=tl.int64)
    ok = tl.full((), True, dtype=tl.int1)
    if K >= 1:
        v = tl.load(i0 + c0 * is0_0 + c1 * is0_1).to(tl.int64)
        v = _wrap(v, d0)
        ok = ok & (v >= 0) & (v < d0)
        dst += v * s0
    if K >= 2:
        v = tl.load(i1 + c0 * is1_0 + c1 * is1_1).to(tl.int64)
        v = _wrap(v, d1)
        ok = ok & (v >= 0) & (v < d1)
        dst += v * s1
    if K >= 3:
        v = tl.load(i2 + c0 * is2_0 + c1 * is2_1).to(tl.int64)
        v = _wrap(v, d2)
        ok = ok & (v >= 0) & (v < d2)
        dst += v * s2
    if K >= 4:
        v = tl.load(i3 + c0 * is3_0 + c1 * is3_1).to(tl.int64)
        v = _wrap(v, d3)
        ok = ok & (v >= 0) & (v < d3)
        dst += v * s3
    t = tile * BLOCK + tl.arange(0, BLOCK)
    mt = t < tail_numel
    if TAIL_RANK == 0:
        val = tl.load(val_ptr + c0 * vs0 + c1 * vs1)
        tl.store(out_ptr + dst, val, mask=ok)
    elif TAIL_RANK == 1:
        val = tl.load(val_ptr + c0 * vs0 + c1 * vs1 + t * vts0, mask=mt, other=0.0)
        okv = mt & ok
        if ACC:
            tl.atomic_add(out_ptr + dst + t, val, mask=okv, sem="relaxed")
        else:
            tl.store(out_ptr + dst + t, val, mask=okv)
    else:
        tc0 = t // t1
        tc1 = t - tc0 * t1
        val = tl.load(
            val_ptr + c0 * vs0 + c1 * vs1 + tc0 * vts0 + tc1 * vts1,
            mask=mt,
            other=0.0,
        )
        okv = mt & ok
        if ACC:
            tl.atomic_add(out_ptr + dst + t, val, mask=okv, sem="relaxed")
        else:
            tl.store(out_ptr + dst + t, val, mask=okv)


@triton.jit
def _pair_accum_kernel(
    out_ptr,
    val_ptr,
    i0,
    i1,
    i2,
    i3,
    s0,
    s1,
    s2,
    s3,
    d0,
    d1,
    d2,
    d3,
    is0_0,
    is0_1,
    is1_0,
    is1_1,
    is2_0,
    is2_1,
    is3_0,
    is3_1,
    vs0,
    vs1,
    D1,
    M,
    TILE_I: tl.constexpr,
    M_PAD: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
):
    """Exact fp32 accumulation of point updates in groups of TILE_I.

    Each program computes, for every target in its own TILE_I slice, the sum
    of all M update values that map to the same target (including duplicates),
    then loads the destination, adds in fp32 and stores once.  Groups of equal
    targets are written by a single lane (the smallest source index) so no
    atomics are required.
    """
    pid = tl.program_id(0)
    ioff = pid * TILE_I + tl.arange(0, TILE_I)
    im = ioff < M
    j = tl.arange(0, M_PAD)
    jm = j < M
    dst, ok = _decode_point(
        i0,
        i1,
        i2,
        i3,
        s0,
        s1,
        s2,
        s3,
        d0,
        d1,
        d2,
        d3,
        is0_0,
        is0_1,
        is1_0,
        is1_1,
        is2_0,
        is2_1,
        is3_0,
        is3_1,
        ioff,
        im,
        D1,
        R,
        K,
    )
    jdst, jok = _decode_point(
        i0,
        i1,
        i2,
        i3,
        s0,
        s1,
        s2,
        s3,
        d0,
        d1,
        d2,
        d3,
        is0_0,
        is0_1,
        is1_0,
        is1_1,
        is2_0,
        is2_1,
        is3_0,
        is3_1,
        j,
        jm,
        D1,
        R,
        K,
    )
    if R == 1:
        jc0 = j
        jc1 = j * 0
    else:
        jc0 = j // D1
        jc1 = j - jc0 * D1
    jvals = tl.load(val_ptr + jc0 * vs0 + jc1 * vs1, jm, 0.0).to(tl.float32)
    eq = (dst[:, None] == jdst[None, :]) & ok[:, None] & jok[None, :]
    sums = tl.sum(tl.where(eq, jvals[None, :], 0.0), axis=1)
    first = tl.min(tl.where(eq, j[None, :], M_PAD), axis=1)
    write = ok & (ioff == first)
    old = tl.load(out_ptr + dst, mask=write, other=0.0).to(tl.float32)
    tl.store(out_ptr + dst, (old + sums).to(out_ptr.dtype.element_ty), mask=write)


@triton.jit
def _hash_accum_kernel(
    out_ptr,
    val_ptr,
    keys_ptr,
    sums_ptr,
    touched_ptr,
    i0,
    i1,
    i2,
    i3,
    s0,
    s1,
    s2,
    s3,
    d0,
    d1,
    d2,
    d3,
    is0_0,
    is0_1,
    is1_0,
    is1_1,
    is2_0,
    is2_1,
    is3_0,
    is3_1,
    vs0,
    vs1,
    D1,
    M,
    MASK: tl.constexpr,
    PADBASE: tl.constexpr,
    MAXP: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < M
    dst, ok = _decode_point(
        i0,
        i1,
        i2,
        i3,
        s0,
        s1,
        s2,
        s3,
        d0,
        d1,
        d2,
        d3,
        is0_0,
        is0_1,
        is1_0,
        is1_1,
        is2_0,
        is2_1,
        is3_0,
        is3_1,
        off,
        m,
        D1,
        R,
        K,
    )
    if R == 1:
        c0 = off
        c1 = off * 0
    else:
        c0 = off // D1
        c1 = off - c0 * D1
    val = tl.load(val_ptr + c0 * vs0 + c1 * vs1, m, 0.0).to(tl.float32)
    key = tl.where(ok, dst + 1, 0)
    slot = (key.to(tl.uint32) * 0x9E3779B1).to(tl.int32) & MASK
    slot = tl.where(ok, slot, PADBASE + tl.arange(0, BLOCK))
    active = ok
    owner = tl.zeros([BLOCK], dtype=tl.int32)
    it = 0
    while (it < MAXP) & (tl.max(active.to(tl.int32), 0) != 0):
        prev = tl.atomic_cas(
            keys_ptr + slot, tl.zeros([BLOCK], dtype=tl.int64), key, sem="relaxed"
        )
        hit = (prev == 0) | (prev == key)
        owner = tl.where(active & (prev == 0), 1, owner)
        active = active & ~hit
        slot = tl.where(active, (slot + 1) & MASK, slot)
        it += 1
    tl.atomic_add(sums_ptr + slot, val, mask=ok, sem="relaxed")
    has = owner != 0
    cnt = tl.sum(has.to(tl.int32), 0)
    pos = tl.cumsum(has.to(tl.int32), 0)
    base = tl.atomic_add(touched_ptr, cnt, sem="relaxed")
    tl.store(touched_ptr + 1 + base + pos - 1, slot, mask=has)


@triton.jit
def _hash_apply_kernel(
    out_ptr,
    keys_ptr,
    sums_ptr,
    touched_ptr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    cnt = tl.load(touched_ptr)
    m = i < cnt
    slot = tl.load(touched_ptr + 1 + i, m, 0)
    key = tl.load(keys_ptr + slot, m, 0)
    addr = key - 1
    old = tl.load(out_ptr + addr, m, 0.0).to(tl.float32)
    s = tl.load(sums_ptr + slot, m, 0.0)
    tl.store(out_ptr + addr, (old + s).to(out_ptr.dtype.element_ty), mask=m)


# ---------------------------------------------------------------------------
# Host-side planning helpers
# ---------------------------------------------------------------------------
def _is_dense_contiguous_layout(tensor):
    """Whether every non-singleton dim is unit-strided in C order."""
    ndim = tensor.ndim
    if ndim == 0:
        return True
    shape = tensor.shape
    strides = tensor.stride()
    expected = 1
    for dim in range(ndim - 1, -1, -1):
        size = shape[dim]
        if size != 1:
            if strides[dim] != expected:
                return False
            expected *= size
    return True


def _resolve_point_plan_from_tensors(inp, indices, values):
    shapes = [t.shape for t in indices]
    if len(shapes) == 1:
        shape = shapes[0]
    else:
        try:
            shape = torch.broadcast_shapes(*shapes)
        except RuntimeError:
            return None
    if len(shape) > 2 or len(shape) == 0:
        return None
    if (shape[0] if len(shape) == 1 else shape[0] * shape[1]) == 0:
        return None
    tensors = [t if t.shape == shape else t.expand(shape) for t in indices]
    try:
        vals = values if values.shape == shape else values.expand(shape)
    except RuntimeError:
        return None
    return ("point", tensors, vals, shape)


def _resolve_row_plan_from_index(inp, index, values):
    if index.ndim > 2 or index.numel() == 0:
        return None
    sel_shape = tuple(index.shape)
    tail_shape = tuple(inp.shape[1:])
    if len(tail_shape) > 2 or len(sel_shape) + len(tail_shape) > 4:
        return None
    try:
        vals = values.expand(sel_shape + tail_shape)
    except RuntimeError:
        return None
    return ("row", index, vals, sel_shape, tail_shape)


def _resolve_point_plan(inp, indices, values):
    """Compatibility helper used by tests: full point update planning."""
    if (
        not isinstance(inp, torch.Tensor)
        or inp.device.type != "musa"
        or inp.dtype not in _FAST_DTYPES
        or not isinstance(values, torch.Tensor)
        or values.device != inp.device
        or values.dtype != inp.dtype
        or not indices
        or len(indices) != inp.ndim
        or inp.ndim == 0
        or inp.ndim > 4
    ):
        return None
    for index in indices:
        if (
            not isinstance(index, torch.Tensor)
            or index.dtype not in _INDEX_DTYPES
            or index.device != inp.device
        ):
            return None
    if not _is_dense_contiguous_layout(inp):
        return None
    return _resolve_point_plan_from_tensors(inp, list(indices), values)


def _resolve_row_plan(inp, indices, values):
    """Compatibility helper used by tests: row update planning."""
    if (
        not isinstance(inp, torch.Tensor)
        or inp.device.type != "musa"
        or inp.dtype not in _FAST_DTYPES
        or not isinstance(values, torch.Tensor)
        or values.device != inp.device
        or values.dtype != inp.dtype
        or not indices
        or inp.ndim == 0
        or inp.ndim > 4
        or indices[0] is None
        or any(rest is not None for rest in indices[1:])
        or len(indices) > inp.ndim
    ):
        return None
    index = indices[0]
    if (
        not isinstance(index, torch.Tensor)
        or index.dtype not in _INDEX_DTYPES
        or index.device != inp.device
    ):
        return None
    if not _is_dense_contiguous_layout(inp):
        return None
    return _resolve_row_plan_from_index(inp, index, values)


def _point_args(out, tensors, values, sel_shape):
    k = len(tensors)
    R = len(sel_shape)
    D1 = sel_shape[1] if R == 2 else 1
    ii = list(tensors) + [tensors[0]] * (4 - k)
    is0 = []
    for t in ii:
        if t.ndim <= 1:
            is0.extend([t.stride(0) if t.ndim else 0, 0])
        else:
            is0.extend([t.stride(0), t.stride(1)])
    vs0 = values.stride(0) if R >= 1 else 0
    vs1 = values.stride(1) if R >= 2 else 0
    M = math.prod(sel_shape)
    sizes = list(out.shape) + [1] * (4 - out.ndim)
    out_strides = list(out.stride()) + [1] * (4 - out.ndim)
    return ii, out_strides, sizes, is0, vs0, vs1, D1, M, R, k


def _launch_point(out, tensors, values, sel_shape, accumulate):
    ii, out_strides, sizes, is0, vs0, vs1, D1, M, R, k = _point_args(
        out, tensors, values, sel_shape
    )
    block = 256 if M > 1024 else max(32, triton.next_power_of_2(M))
    grid = (triton.cdiv(M, block),)
    with torch_device_fn.device(out.device):
        _point_kernel[grid](
            out,
            values,
            *ii,
            *out_strides,
            *sizes,
            *is0,
            vs0,
            vs1,
            D1,
            M,
            BLOCK=block,
            R=R,
            K=k,
            ACC=accumulate,
            num_warps=4,
        )


def _launch_pair_accum(out, tensors, values, sel_shape):
    ii, out_strides, sizes, is0, vs0, vs1, D1, M, R, k = _point_args(
        out, tensors, values, sel_shape
    )
    m_pad = max(16, triton.next_power_of_2(M))
    tile_i = 1
    grid = (triton.cdiv(M, tile_i),)
    with torch_device_fn.device(out.device):
        _pair_accum_kernel[grid](
            out,
            values,
            *ii,
            *out_strides,
            *sizes,
            *is0,
            vs0,
            vs1,
            D1,
            M,
            TILE_I=tile_i,
            M_PAD=m_pad,
            R=R,
            K=k,
            num_warps=4,
        )


def _launch_hash_accum(out, tensors, values, sel_shape):
    ii, out_strides, sizes, is0, vs0, vs1, D1, M, R, k = _point_args(
        out, tensors, values, sel_shape
    )
    s = 1 << max(10, (4 * M - 1).bit_length())
    pad = 1024
    device = out.device
    keys = torch.zeros(s + pad, dtype=torch.int64, device=device)
    sums = torch.zeros(s + pad, dtype=torch.float32, device=device)
    touched = torch.zeros(M + 1, dtype=torch.int32, device=device)
    block = 128
    grid = (triton.cdiv(M, block),)
    with torch_device_fn.device(device):
        _hash_accum_kernel[grid](
            out,
            values,
            keys,
            sums,
            touched,
            *ii,
            *out_strides,
            *sizes,
            *is0,
            vs0,
            vs1,
            D1,
            M,
            MASK=s - 1,
            PADBASE=s,
            MAXP=32,
            BLOCK=block,
            R=R,
            K=k,
            num_warps=4,
        )
        _hash_apply_kernel[(triton.cdiv(M, 128),)](
            out, keys, sums, touched, BLOCK=128, num_warps=4
        )


def _row_is_scalar_index(index):
    return index.ndim == 0 or (index.ndim == 1 and index.numel() == 1)


def _row_sel_dims(index):
    if _row_is_scalar_index(index):
        return (1,)
    return tuple(index.shape)


def _launch_row(out, index, values, sel_shape, tail_shape, accumulate):
    R = len(sel_shape)
    tail_rank = len(tail_shape)
    D1 = sel_shape[1] if R == 2 else 1
    M = math.prod(sel_shape)
    tail_numel = math.prod(tail_shape) if tail_rank else 1
    result_strides = out.stride()
    # Kernel slots: s0 = index axis stride; s1..s3 = tail strides.
    s0 = result_strides[0]
    tail_strides = list(result_strides[1:]) + [0] * (3 - tail_rank)
    sizes = [out.size(0)] + [1] * 3
    for j in range(tail_rank):
        sizes[1 + j] = tail_shape[j]
    vs0 = values.stride(0) if values.ndim >= 1 else 0
    vs1 = values.stride(1) if values.ndim >= 2 else 0
    if tail_rank == 0:
        t0, t1, vts0, vts1 = 1, 1, 0, 0
    elif tail_rank == 1:
        t0, t1 = tail_shape[0], 1
        vts0, vts1 = values.stride(R), 0
    else:
        t0, t1 = tail_shape[0], tail_shape[1]
        vts0, vts1 = values.stride(R), values.stride(R + 1)
    # Index tensor strides over selection dims (padded to 2).
    if index.ndim == 0:
        is0 = [0, 0]
    elif index.ndim == 1:
        is0 = [index.stride(0) if not _row_is_scalar_index(index) else 0, 0]
    else:
        is0 = [index.stride(0), index.stride(1)]
    is0 = is0 + [0] * 6
    ii = [index, index, index, index]
    if tail_numel == 1:
        block = 32
    elif tail_numel <= 2048:
        block = max(32, triton.next_power_of_2(tail_numel))
    else:
        block = 2048
    tiles = triton.cdiv(tail_numel, block)
    grid = (tiles, M)
    with torch_device_fn.device(out.device):
        _row_kernel[grid](
            out,
            values,
            *ii,
            s0,
            *tail_strides,
            *sizes,
            *is0,
            vs0,
            vs1,
            D1,
            t0,
            t1,
            vts0,
            vts1,
            tail_numel,
            BLOCK=block,
            R=R,
            K=1,
            TAIL_RANK=tail_rank,
            ACC=accumulate,
            SEL_SCALAR=_row_is_scalar_index(index),
            num_warps=2 if tail_rank == 2 and tail_numel > 2048 else 4,
        )


def _needs_autograd(inp, values):
    return (
        torch.is_grad_enabled()
        and isinstance(inp, torch.Tensor)
        and isinstance(values, torch.Tensor)
        and (inp.requires_grad or values.requires_grad)
    )


def _try_fast_forward(inp, indices, values, accumulate, inplace):
    """Attempt the dense point/row Triton fast paths.  Returns (ok, result)."""
    if inp.device.type != "musa" or values.numel() == 0:
        return False, None
    ndim = inp.ndim
    n_idx = len(indices)
    # Fast common case: every leading axis indexed by an integer tensor.
    if n_idx == ndim and ndim:
        all_tensor = True
        for index in indices:
            if (
                not isinstance(index, torch.Tensor)
                or index.dtype not in _INDEX_DTYPES
                or index.device != inp.device
                or index.is_neg()
                or index.is_conj()
            ):
                all_tensor = False
                break
        if (
            all_tensor
            and inp.dtype in _FAST_DTYPES
            and values.device == inp.device
            and values.dtype == inp.dtype
            and not (
                values.is_neg() or values.is_conj() or inp.is_neg() or inp.is_conj()
            )
            and _is_dense_contiguous_layout(inp)
        ):
            plan = _resolve_point_plan_from_tensors(inp, indices, values)
            if plan is not None:
                _, tensors, vals, sel_shape = plan
                M = sel_shape[0] if len(sel_shape) == 1 else sel_shape[0] * sel_shape[1]
                if M < (1 << 31):
                    if inplace:
                        if torch._debug_has_internal_overlap(inp) == 1:
                            return False, None
                        out = inp
                    else:
                        out = _fast_clone(inp)
                    if accumulate and inp.dtype in _LOW_PRECISION:
                        if M <= _PAIR_LIMIT:
                            _launch_pair_accum(out, tensors, vals, sel_shape)
                        elif M <= (1 << 20):
                            _launch_hash_accum(out, tensors, vals, sel_shape)
                        else:
                            return False, None
                    else:
                        _launch_point(out, tensors, vals, sel_shape, accumulate)
                    return True, out
    # Row fast path: one integer index tensor on the leading axis.
    if (
        n_idx
        and n_idx <= ndim
        and isinstance(indices[0], torch.Tensor)
        and indices[0].dtype in _INDEX_DTYPES
        and indices[0].device == inp.device
        and not indices[0].is_neg()
        and not indices[0].is_conj()
        and inp.dtype in _FAST_DTYPES
        and values.device == inp.device
        and values.dtype == inp.dtype
        and not (values.is_neg() or values.is_conj() or inp.is_neg() or inp.is_conj())
        and ndim <= 4
        and ndim > 0
        and not (accumulate and inp.dtype in _LOW_PRECISION)
        and _is_dense_contiguous_layout(inp)
    ):
        all_none = True
        for rest in indices[1:]:
            if rest is not None:
                all_none = False
                break
        if all_none:
            plan = _resolve_row_plan_from_index(inp, indices[0], values)
            if plan is not None:
                _, index, vals, sel_shape, tail_shape = plan
                if math.prod(tail_shape) * math.prod(sel_shape) < (1 << 31):
                    if inplace:
                        if torch._debug_has_internal_overlap(inp) == 1:
                            return False, None
                        out = inp
                    else:
                        out = _fast_clone(inp)
                    _launch_row(out, index, vals, sel_shape, tail_shape, accumulate)
                    return True, out
    return False, None


def _has_alias_with(inp, operands):
    for other in operands:
        if not isinstance(other, torch.Tensor):
            continue
        if other is inp or torch._C._is_alias_of(inp, other):
            return True
    return False


def _fast_inplace_guard(inp, indices, values):
    if inp.device.type != "musa":
        return False
    if inp.is_neg() or inp.is_conj():
        return False
    if not isinstance(values, torch.Tensor):
        return False
    if values.device != inp.device or values.dtype != inp.dtype:
        return False
    if _has_alias_with(inp, [values, *indices]):
        return False
    return True


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_MTHREADS INDEX_PUT")
    if (
        not _needs_autograd(inp, values)
        and isinstance(inp, torch.Tensor)
        and isinstance(values, torch.Tensor)
        and values.device == inp.device
    ):
        ok, out = _try_fast_forward(
            inp, list(indices), values, accumulate, inplace=False
        )
        if ok:
            return out
    return _common_put(inp, indices, values, accumulate)


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_MTHREADS INDEX_PUT_")
    if isinstance(inp, torch.Tensor):
        indices = list(indices)
        if _fast_inplace_guard(inp, indices, values):
            ok, out = _try_fast_forward(inp, indices, values, accumulate, inplace=True)
            if ok:
                return out
    return _common_put_(inp, indices, values, accumulate)


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS_MTHREADS _INDEX_PUT_IMPL_")
    if isinstance(inp, torch.Tensor):
        indices = list(indices)
        if _fast_inplace_guard(inp, indices, values):
            ok, out = _try_fast_forward(inp, indices, values, accumulate, inplace=True)
            if ok:
                return out
    return _common_impl(inp, indices, values, accumulate, unsafe)
