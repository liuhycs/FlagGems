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

import torch
import triton
import triton.language as tl

from flag_gems.ops.clone import _allocate_preserve_format, _launch_copy
from flag_gems.ops.index_put import (
    VendorIndexPutImplBackwardFunction,
    _index_put_needs_autograd,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing_kernels import copy_strided

logger = logging.getLogger(__name__)

_DENSE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int32,
    torch.int64,
)
_SPARSE_ACCUM_DTYPES = (torch.float16, torch.bfloat16)


def _fast_clone(inp):
    """Copy ``inp`` to preserve-format storage with the vectorized kernel.

    ``copy_strided`` launches a generic coordinate kernel that is ~5x slower
    than the vectorized copy on C550 for large contiguous tensors.
    """
    out = _allocate_preserve_format(inp)
    if inp.is_contiguous() or torch.ops.aten.is_non_overlapping_and_dense(inp):
        _launch_copy(inp, out)
    else:
        copy_strided(inp, out)
    return out


@triton.jit(debug=True)
def _metax_index_put_dense(
    X,
    Index,
    V,
    COUNT,
    WIDTH: tl.constexpr,
    SHAPE: tl.constexpr,
    INDEX_SHAPE: tl.constexpr,
    INDEX_STRIDES: tl.constexpr,
    VALUE_SHAPE: tl.constexpr,
    VALUE_STRIDES: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    i = pos // WIDTH
    index_coordinates = ()
    for axis in tl.static_range(len(INDEX_SHAPE) - 1, -1, -1):
        index_coordinates = (i % INDEX_SHAPE[axis],) + index_coordinates
        i //= INDEX_SHAPE[axis]
    valid = pos < COUNT
    dst = tl.full((BLOCK,), 0, pos.dtype)
    for axis in tl.static_range(len(Index)):
        idx_offset = tl.full((BLOCK,), 0, tl.int64)
        for j in tl.static_range(len(INDEX_SHAPE)):
            idx_offset += index_coordinates[j] * INDEX_STRIDES[axis][j]
        idx = tl.load(Index[axis] + idx_offset, pos < COUNT, 0)
        if WIDE:
            idx = idx.to(tl.int64)
        idx = tl.where(idx < 0, idx + SHAPE[axis], idx)
        valid &= (idx >= 0) & (idx < SHAPE[axis])
        tl.device_assert(
            (pos >= COUNT) | ((idx >= 0) & (idx < SHAPE[axis])), "index out of bounds"
        )
        dst = dst * SHAPE[axis] + idx.to(pos.dtype)
    value_offset = tl.full((BLOCK,), 0, tl.int64)
    remaining = pos
    for axis in tl.static_range(len(VALUE_SHAPE) - 1, -1, -1):
        value_offset += (remaining % VALUE_SHAPE[axis]) * VALUE_STRIDES[axis]
        remaining //= VALUE_SHAPE[axis]
    value = tl.load(V + value_offset, valid, 0)
    out = X + dst * WIDTH + pos % WIDTH
    if ACCUMULATE:
        tl.atomic_add(out, value, valid, sem="relaxed")
    else:
        tl.store(out, value, valid)


@triton.jit(debug=True, do_not_specialize=["COUNT", "SLOTS"])
def _metax_index_put_sparse_accum(
    V,
    IDX0,
    IDX1,
    IDX2,
    TAGS,
    TABLE,
    NIDX: tl.constexpr,
    WIDTH: tl.constexpr,
    SHAPE: tl.constexpr,
    INDEX_SHAPE: tl.constexpr,
    INDEX_STRIDES: tl.constexpr,
    VALUE_SHAPE: tl.constexpr,
    VALUE_STRIDES: tl.constexpr,
    COUNT,
    SLOTS,
    BLOCK: tl.constexpr,
):
    """Accumulate narrow dtypes in fp32 without a full-tensor fp32 copy.

    Each selected destination element owns one open-addressing hash-table
    slot. Workers claim their slot with a 32-bit atomic CAS and add their
    value to the fp32 table entry with an atomic add; a writeback kernel
    then adds each unique entry into the destination. This keeps the fp32
    accumulation precision while touching only the selected elements.
    """
    pid = tl.program_id(0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    i = pos // WIDTH
    coords = ()
    for axis in tl.static_range(len(INDEX_SHAPE) - 1, -1, -1):
        coords = (i % INDEX_SHAPE[axis],) + coords
        i //= INDEX_SHAPE[axis]
    valid = pos < COUNT
    dst = tl.full((BLOCK,), 0, pos.dtype)
    for axis in tl.static_range(3):
        if axis < NIDX:
            off = tl.zeros((BLOCK,), tl.int64)
            for j in tl.static_range(len(INDEX_SHAPE)):
                off += coords[j] * INDEX_STRIDES[axis][j]
            if axis == 0:
                idx = tl.load(IDX0 + off, pos < COUNT, 0).to(tl.int64)
            elif axis == 1:
                idx = tl.load(IDX1 + off, pos < COUNT, 0).to(tl.int64)
            else:
                idx = tl.load(IDX2 + off, pos < COUNT, 0).to(tl.int64)
            idx = tl.where(idx < 0, idx + SHAPE[axis], idx)
            valid &= (idx >= 0) & (idx < SHAPE[axis])
            tl.device_assert(
                (pos >= COUNT) | ((idx >= 0) & (idx < SHAPE[axis])),
                "index out of bounds",
            )
            dst = dst * SHAPE[axis] + idx.to(pos.dtype)
    value_offset = tl.full((BLOCK,), 0, tl.int64)
    remaining = pos
    for axis in tl.static_range(len(VALUE_SHAPE) - 1, -1, -1):
        value_offset += (remaining % VALUE_SHAPE[axis]) * VALUE_STRIDES[axis]
        remaining //= VALUE_SHAPE[axis]
    value = tl.load(V + value_offset, valid, 0).to(tl.float32)
    xoff = dst.to(tl.int64) * WIDTH + (pos % WIDTH).to(tl.int64)
    key = (xoff + 1).to(tl.int32)
    slot = ((key.to(tl.int64) * 2654435761) & (SLOTS - 1)).to(tl.int32)
    found = ~valid
    while tl.sum((~found).to(tl.int32), 0) > 0:
        active = ~found
        # Inactive lanes probe the sentinel slot at SLOTS so they never modify
        # a live entry.
        probe_slot = tl.where(active, slot, SLOTS)
        old = tl.atomic_cas(TAGS + probe_slot, tl.zeros((BLOCK,), tl.int32), key)
        claimed = active & ((old == 0) | (old == key))
        found = found | claimed
        slot = tl.where(found, slot, (slot + 1) & (SLOTS - 1))
    tl.atomic_add(TABLE + slot, value, mask=valid, sem="relaxed")


@triton.jit
def _metax_index_put_sparse_writeback(X, TABLE, TAGS, SLOTS, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = (i < SLOTS) & (tl.load(TAGS + i, i < SLOTS, 0) != 0)
    xoff = tl.load(TAGS + i, m, 0).to(tl.int64) - 1
    val = tl.load(TABLE + i, m, 0)
    orig = tl.load(X + xoff, m, 0).to(tl.float32)
    tl.store(X + xoff, (orig + val).to(X.dtype.element_ty), m)


def _dense_plan(inp, indices, values, accumulate):
    if not isinstance(values, torch.Tensor) or not indices:
        return None
    n_index = len(indices)
    if not (
        0 < n_index <= inp.ndim
        and inp.is_contiguous()
        and not inp.is_neg()
        and not values.is_neg()
        and values.device == inp.device
        and values.dtype == inp.dtype
        and inp.dtype in _DENSE_DTYPES
        and all(
            isinstance(i, torch.Tensor)
            and not i.is_neg()
            and i.dtype in (torch.int64, torch.int32)
            and i.device == inp.device
            for i in indices
        )
    ):
        return None
    input_shape = inp.shape
    tail_shape = input_shape[n_index:]
    try:
        index_shape = torch.broadcast_shapes(*(i.shape for i in indices))
        indices = tuple(i.broadcast_to(index_shape) for i in indices)
        target = (*index_shape, *tail_shape)
        values = values.broadcast_to(target)
    except RuntimeError:
        return None
    count = values.numel()
    if not count or not inp.numel():
        return None
    if accumulate and inp.dtype in _SPARSE_ACCUM_DTYPES:
        if not _sparse_size_ok(inp, count):
            return None
    width = math.prod(tail_shape)
    index_strides = tuple(i.stride() for i in indices)
    value_strides = values.stride()
    wide = max(inp.numel(), count) >= 2**31
    if not wide:
        for shape, strides in zip(
            (index_shape,) * n_index + (target,),
            (*index_strides, value_strides),
        ):
            end = 0
            for size, stride in zip(shape, strides):
                end += (size - 1) * stride
            if end >= 2**31:
                wide = True
                break
    return {
        "indices": indices,
        "values": values,
        "count": count,
        "width": width,
        "shape": tuple(input_shape[:n_index]),
        "index_shape": index_shape,
        "index_strides": index_strides,
        "value_shape": target,
        "value_strides": value_strides,
        "wide": wide,
    }


def _sparse_size_ok(inp, count):
    return count < (1 << 23) and inp.numel() < 2**31 and count > 0


def _launch_dense(out, plan, accumulate, block, num_warps):
    with torch_device_fn.device(out.device):
        _metax_index_put_dense[(triton.cdiv(plan["count"], block),)](
            out,
            plan["indices"],
            plan["values"],
            plan["count"],
            plan["width"],
            plan["shape"],
            plan["index_shape"],
            plan["index_strides"],
            plan["value_shape"],
            plan["value_strides"],
            accumulate,
            block,
            plan["wide"],
            num_warps=num_warps,
        )


def _sparse_accumulate(inp, plan):
    count = plan["count"]
    slots = 1
    while slots < 2 * count:
        slots *= 2
    idx = plan["indices"]
    idx = tuple(idx) + (idx[0],) * (3 - len(idx))
    tags = torch.zeros(slots + 1, dtype=torch.int32, device=inp.device)
    table = torch.zeros(slots + 1, dtype=torch.float32, device=inp.device)
    with torch_device_fn.device(inp.device):
        _metax_index_put_sparse_accum[(triton.cdiv(count, 256),)](
            plan["values"],
            idx[0],
            idx[1],
            idx[2],
            tags,
            table,
            len(plan["indices"]),
            plan["width"],
            plan["shape"],
            plan["index_shape"],
            plan["index_strides"],
            plan["value_shape"],
            plan["value_strides"],
            count,
            slots,
            256,
            num_warps=4,
        )
        _metax_index_put_sparse_writeback[(triton.cdiv(slots, 1024),)](
            inp, table, tags, slots, BLOCK=1024
        )
    return inp


def _apply_dense(out, plan, accumulate):
    if accumulate and out.dtype in _SPARSE_ACCUM_DTYPES:
        return _sparse_accumulate(out, plan)
    if accumulate:
        block, num_warps = 128, 2
    else:
        block = 1024 if plan["count"] >= 16384 else 128
        num_warps = 1 if plan["count"] >= 16384 else 4
    _launch_dense(out, plan, accumulate, block, num_warps)
    return out


def _dense_forward(inp, indices, values, accumulate):
    plan = _dense_plan(inp, indices, values, accumulate)
    if plan is None:
        return None
    return _apply_dense(_fast_clone(inp), plan, accumulate)


def _metax_forward(inp, indices, values, accumulate):
    indices = list(indices)
    dense = _dense_forward(inp, indices, values, accumulate)
    if dense is not None:
        return dense
    from flag_gems.ops.index_put import _index_put_common_forward

    return _index_put_common_forward(inp, indices, values, accumulate)


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_METAX INDEX_PUT")
    if _index_put_needs_autograd(inp, values):
        return VendorIndexPutImplBackwardFunction.apply(
            inp, list(indices), values, accumulate, _metax_forward
        )
    return _metax_forward(inp, indices, values, accumulate)


def _metax_inplace(inp, indices, values, accumulate):
    from flag_gems.ops.index_put import _index_put_prepared, _prepare

    plan = _dense_plan(inp, indices, values, accumulate)
    if plan is not None:
        return _apply_dense(inp, plan, accumulate)
    view, axes, tensors, vals = _prepare(inp, indices, values, accumulate)
    return _index_put_prepared(inp, view, axes, tensors, vals, accumulate)


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_METAX INDEX_PUT_")
    from flag_gems.ops.index_put import _check_index_put_write_operands

    indices = list(indices)
    _check_index_put_write_operands(inp, indices, values, accumulate)
    return _metax_inplace(inp, indices, values, accumulate)


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS_METAX _INDEX_PUT_IMPL_")
    return index_put_(inp, indices, values, accumulate)
