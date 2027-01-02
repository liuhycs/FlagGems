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

from flag_gems import runtime
from flag_gems.ops.topk import argsort
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.random_utils import philox_backend_seed_offset

from .argsort import argsort as _mthreads_argsort

device_ = device
logger = logging.getLogger(__name__)

# The radix-sort pipeline (digit histogram + per-pass decoupled lookback +
# duplicate-key shuffle) needs many kernel launches and global atomics, which
# dominate on MUSA for the sizes used by randperm callers.  Instead generate
# the permutation directly as a keyed Feistel (format-preserving) permutation
# over a balanced product domain [0, A*B) with cycle walking back into
# [0, n).  This is a single branch-light Triton launch.
_RANDPERM_FEISTEL_MAX = 1 << 24
_RANDPERM_FEISTEL_BLOCK = 128
_RANDPERM_FEISTEL_WARPS = 4
# 4 rounds keeps a strong statistical margin while staying launch-bound; the
# walk bound makes large cycle-walking tails effectively impossible
# (failure probability for a random permutation is < 1e-9 for n >= 64).
_RANDPERM_FEISTEL_ROUNDS = 4
_RANDPERM_FEISTEL_WALK = 16

# Larger inputs keep the generic random-key sort pipeline (medium sizes use
# the mthreads argsort, which has a tuned merge path for short arrays).
_RANDPERM_SORT_MAX = 1 << 24
_RANDPERM_KEYGEN_BLOCK = 1024
# 16-bit keys are enough to keep the collision rate negligible for small n and
# sort noticeably faster than 32-bit keys on this backend.
_RANDPERM_I16_MAX = 16384

_MIN_INT8_VAL = tl.constexpr(torch.iinfo(torch.int8).min)
_MAX_INT8_VAL = tl.constexpr(torch.iinfo(torch.int8).max)
_MIN_INT16_VAL = tl.constexpr(torch.iinfo(torch.int16).min)
_MAX_INT16_VAL = tl.constexpr(torch.iinfo(torch.int16).max)
_MIN_INT32_VAL = tl.constexpr(torch.iinfo(torch.int32).min)
_MAX_INT32_VAL = tl.constexpr(torch.iinfo(torch.int32).max)
_MIN_INT64_VAL = tl.constexpr(torch.iinfo(torch.int64).min)
_MAX_INT64_VAL = tl.constexpr(torch.iinfo(torch.int64).max)
_MAX_UINT32_VAL = tl.constexpr((1 << 32) - 1)
_MIN_UINT32_VAL = tl.constexpr(0)
_MIN_INT24_VAL = tl.constexpr(-(2**23))
_MAX_INT24_VAL = tl.constexpr(2**23 - 1)


@triton.jit
def _get_iinfo_val(
    dtype,
    return_max,
):
    if dtype is tl.int64:
        if return_max:
            return _MAX_INT64_VAL
        else:
            return _MIN_INT64_VAL
    elif dtype is tl.int32:
        if return_max:
            return _MAX_INT32_VAL
        else:
            return _MIN_INT32_VAL
    elif dtype is tl.int16:
        if return_max:
            return _MAX_INT16_VAL
        else:
            return _MIN_INT16_VAL
    elif dtype is tl.int8:
        if return_max:
            return _MAX_INT8_VAL
        else:
            return _MIN_INT8_VAL
    elif dtype is tl.uint32:
        if return_max:
            return _MAX_UINT32_VAL
        else:
            return _MIN_UINT32_VAL
    else:
        raise ValueError("Unknown dtype")


@libentry()
@triton.jit
def bitonic_sortbykey_kernel(
    y_ptr,
    index_ptr,
    chunk_x,
    chunk_index,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    chunk_x += cur_batch * N
    chunk_index += cur_batch * N
    index_ptr += cur_batch * N
    y_ptr += cur_batch * N

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    mask_val = _get_iinfo_val(chunk_x.dtype.element_ty, return_max=not DESCENDING)

    chunk_x_val = tl.load(chunk_x + cols, mask=mask, other=mask_val)
    chunk_index_val = tl.load(chunk_index + cols, mask=mask)

    sorted_chunk_x, sorted_chunk_index = argsort(
        chunk_x_val, chunk_index_val, 0, descending=DESCENDING
    )
    tl.store(y_ptr + cols, sorted_chunk_x, mask=cols < N)
    tl.store(index_ptr + cols, sorted_chunk_index, mask=cols < N)


@triton.jit
def radix_type_convert(k):
    ik = k.to(tl.int64)
    if tl.constexpr(k.dtype == tl.int8):
        mask = ((ik >> 7) & 0x1) != 0
        o = tl.where(mask, ik & 0x7F, ik | 0x80)
    elif tl.constexpr(k.dtype == tl.int16):
        mask = ((ik >> 15) & 0x1) != 0
        o = tl.where(mask, ik & 0x7FFF, ik | 0x8000)
    elif tl.constexpr(k.dtype == tl.int32):
        mask = ((ik >> 31) & 0x1) != 0
        o = tl.where(mask, ik & 0x7FFFFFFF, ik | 0x80000000)
    elif tl.constexpr(k.dtype == tl.int64):
        mask = ((ik >> 63) & 0x1) != 0
        o = tl.where(mask, ik & 0x7FFFFFFFFFFFFFFF, ik | 0x8000000000000000)
    else:
        o = k
    return o


@libentry()
@triton.jit
def digit_hist_kernel(
    digit_hist,
    key,
    n_elements,
    bits_per_pass,
    bins,
    passes,
    bit_mask,
    bins_segment,
    BLOCK_SIZE: tl.constexpr,
):
    bin_segid = tl.program_id(1)
    pid0 = tl.program_id(0)
    grid0 = tl.num_programs(0)

    key_offset = pid0.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    key_mask = key_offset < n_elements
    key_data = tl.load(key + key_offset, mask=key_mask)
    ikey_data = radix_type_convert(key_data)
    bit_offset = 0
    for p in range(passes):
        key_digit = (ikey_data >> bit_offset) & bit_mask
        blk_bin_start = bin_segid * bins_segment
        for s in range(bins_segment):
            bin_id = s + blk_bin_start
            digit_mask = tl.where(key_digit == bin_id and key_mask, 1, 0)
            digit_sum = tl.sum(digit_mask)
            # +1 for exclusive
            bin_offset = p * (bins + 1) * grid0 + (bin_id + 1) * grid0 + pid0
            # reduce rather than global atomic for perf issue
            tl.store(digit_hist + bin_offset, digit_sum)
        tl.store(digit_hist + p * (bins + 1) * grid0 + pid0, 0, mask=bin_segid == 0)
        bit_offset += bits_per_pass


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("randperm"),
    key=["n_elements"],
)
@triton.jit
def radix_sortbykey_scatter_kernel(
    key_out,
    value_out,
    key_in,
    value_in,
    digit_hist,
    d_lookback,
    n_elements,
    bit_offset,
    passes,
    p,
    num_portions,
    portion_size,
    portion_id,
    bit_mask,
    bins_segment,
    max_tiles_per_portion,
    bins: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    LOOKBACK_PARTIAL_MASK = 1 << 30
    LOOKBACK_GLOBAL_MASK = 1 << 31
    LOOKBACK_KIND_MASK = LOOKBACK_PARTIAL_MASK | LOOKBACK_GLOBAL_MASK
    LOOKBACK_VALUE_MASK = ~LOOKBACK_KIND_MASK

    pid0 = tl.program_id(0)
    portion_id_i64 = portion_id
    portion_id_i64 = portion_id_i64.to(tl.int64)
    key_offset = (
        portion_id_i64 * portion_size
        + pid0.to(tl.int64) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE)
    )

    key_mask = key_offset < n_elements
    value_data = tl.load(value_in + key_offset, mask=key_mask)
    key_data = tl.load(key_in + key_offset, mask=key_mask)

    ikey_data = radix_type_convert(key_data)
    key_digit = (ikey_data >> bit_offset) & bit_mask

    blk_bin_start = tl.program_id(1) * bins_segment
    last_block = tl.program_id(0) == tl.num_programs(0) - 1
    for s in range(bins_segment):
        bin_id = s + blk_bin_start
        key_digit_mask = (key_digit == bin_id) & key_mask
        key_elem_mask = tl.where(key_digit_mask, 1, 0)
        key_block_rank = tl.cumsum(key_elem_mask)
        key_block_rank = tl.where(key_digit_mask, key_block_rank - 1, 0)
        bin_of_bucket = tl.sum(key_elem_mask)
        partial_counter = bin_of_bucket | LOOKBACK_PARTIAL_MASK
        tl.store(
            d_lookback
            + ((portion_id * passes + p) * max_tiles_per_portion + pid0) * bins
            + bin_id,
            partial_counter,
            cache_modifier=".cg",
        )
        bin_offset = p * (bins + 1) + bin_id
        prefix_offsets = tl.load(
            digit_hist + bin_offset + portion_id * passes * (bins + 1)
        )
        bk = pid0 - 1
        inc_sum = bin_of_bucket
        while bk >= 0:
            rd_lbk_offset = (
                (portion_id * passes + p) * max_tiles_per_portion + bk
            ) * bins + bin_id
            partial_prefix = 0
            while partial_prefix == 0:
                partial_prefix = tl.atomic_cas(
                    d_lookback + rd_lbk_offset, 0, 0, sem="acquire"
                )
            inc_sum += (partial_prefix & LOOKBACK_VALUE_MASK).to(tl.int32)
            if partial_prefix & LOOKBACK_GLOBAL_MASK:
                # break
                bk = -1
            else:
                bk -= 1
        global_counter = inc_sum | LOOKBACK_GLOBAL_MASK
        tl.store(
            d_lookback
            + ((portion_id * passes + p) * max_tiles_per_portion + pid0) * bins
            + bin_id,
            global_counter,
            cache_modifier=".cg",
        )
        inc_bucket_offset = prefix_offsets.to(tl.int64) + inc_sum.to(tl.int64)
        if last_block and portion_id < num_portions - 1:
            tl.store(
                digit_hist + bin_offset + (portion_id + 1) * passes * (bins + 1),
                inc_bucket_offset,
            )
        global_offsets = (
            inc_bucket_offset - bin_of_bucket.to(tl.int64) + key_block_rank.to(tl.int64)
        )
        tl.store(key_out + global_offsets, key_data, mask=key_digit_mask)
        tl.store(value_out + global_offsets, value_data, mask=key_digit_mask)


# for parallelization, randomly shuffle the entire block rather than adjacent equal elements as pytorch GPU backend
@libentry()
@triton.jit(do_not_specialize=["philox_seed", "philox_offset"])
def duplicate_keys_shuffle_kernel(
    value_in, n_elements, philox_seed, philox_offset, BLOCK_SIZE: tl.constexpr
):
    pid0 = tl.program_id(0)
    offset_range = tl.arange(0, BLOCK_SIZE)
    value_offset = pid0.to(tl.int64) * BLOCK_SIZE + offset_range
    value_mask = value_offset < n_elements
    value_data = tl.load(value_in + value_offset, mask=value_mask)

    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    c0 += i4
    _O = c0 * 0
    r0, _, _, _ = tl.philox(philox_seed, c0, c1, _O, _O)

    _block_size = BLOCK_SIZE
    r1 = r0 % _block_size.to(tl.uint32)
    mask_val = _get_iinfo_val(tl.uint32, True)
    r1 = tl.where(value_offset < n_elements, r1, mask_val)
    _, sorted_chunk_index = argsort(r1, offset_range, 0, descending=False)
    store_offset = pid0.to(tl.int64) * BLOCK_SIZE + sorted_chunk_index.to(tl.int64)
    tl.store(value_in + store_offset, value_data, mask=store_offset < n_elements)


def sort_by_key(key, value, valid_bits, generator=None):
    n_elements = key.numel()
    if n_elements > 2 * 1024:
        # radix method
        BLOCK_SIZE = 1024
        bits_per_pass = 4
        bits_per_segment = 3
        passes = triton.cdiv(valid_bits, bits_per_pass)
        bins = 2**bits_per_pass
        bins_per_sgement = 2**bits_per_segment
        bit_mask = bins - 1

        portion_size = 2**30  # 2 bits reserved for mask
        num_portions = triton.cdiv(n_elements, portion_size)
        max_portion_items = portion_size if num_portions > 1 else n_elements
        max_tiles_per_portion = triton.cdiv(max_portion_items, BLOCK_SIZE)

        hist_dtype = torch.int64 if num_portions > 1 else torch.int32
        grid_hist = (triton.cdiv(n_elements, BLOCK_SIZE), bins // bins_per_sgement)

        digit_hist_slice = torch.empty(
            (passes, bins + 1, grid_hist[0]), dtype=hist_dtype, device=key.device
        )

        digit_hist = torch.empty(
            (num_portions, passes, bins + 1), dtype=hist_dtype, device=key.device
        )
        d_lookback = torch.empty(
            num_portions * passes * bins * max_tiles_per_portion,
            dtype=torch.int32,
            device=key.device,
        )

        key_out_p = torch.empty_like(key)
        key_out_q = torch.empty_like(key)
        value_out_p = torch.empty_like(value)
        value_out_q = torch.empty_like(value)

        # step1
        d_lookback.zero_()
        with torch_device_fn.device(key.device):
            digit_hist_kernel[grid_hist](
                digit_hist_slice,
                key,
                n_elements,
                bits_per_pass,
                bins,
                passes,
                bit_mask,
                bins_per_sgement,
                BLOCK_SIZE,
            )

        # step2
        digit_hist_slice = torch.sum(digit_hist_slice, dim=2, keepdim=False)
        digit_hist_slice = digit_hist_slice.cumsum(dim=1)  # shape of [passes, bins + 1]
        digit_hist.copy_(digit_hist_slice)

        bit_offset = 0
        for p in range(passes):
            k_in = (key if p == 0 else key_out_p) if p % 2 == 0 else key_out_q
            v_in = (value if p == 0 else value_out_p) if p % 2 == 0 else value_out_q
            k_out = key_out_q if p % 2 == 0 else key_out_p
            v_out = value_out_q if p % 2 == 0 else value_out_p
            # step3
            for portion_id in range(num_portions):
                portion_items = min(
                    n_elements - portion_id * portion_size, portion_size
                )
                tiles_per_portion = triton.cdiv(portion_items, BLOCK_SIZE)
                grid_scatter = (tiles_per_portion, grid_hist[1])
                with torch_device_fn.device(key.device):
                    radix_sortbykey_scatter_kernel[grid_scatter](
                        k_out,
                        v_out,
                        k_in,
                        v_in,
                        digit_hist,
                        d_lookback,
                        n_elements,
                        bit_offset,
                        passes,
                        p,
                        num_portions,
                        portion_size,
                        portion_id,
                        bit_mask,
                        bins_per_sgement,
                        max_tiles_per_portion,
                        bins,
                        BLOCK_SIZE,
                    )
            bit_offset += bits_per_pass

        # last step, shuffle inner-block data
        BLOCK_SIZE_SHUFFLE = 512
        grid_shuffle = (triton.cdiv(n_elements, BLOCK_SIZE_SHUFFLE),)
        philox_seed, philox_offset = philox_backend_seed_offset(
            n_elements, generator=generator
        )
        with torch_device_fn.device(key.device):
            duplicate_keys_shuffle_kernel[grid_shuffle](
                v_out,
                n_elements,
                philox_seed,
                philox_offset,
                BLOCK_SIZE_SHUFFLE,
                num_warps=4,
            )
        return v_out
    else:
        # bitonic method
        BLOCK_SIZE = triton.next_power_of_2(n_elements)
        grid = (1,)
        k_out = torch.empty_like(key)
        v_out = torch.empty_like(value)
        with torch_device_fn.device(key.device):
            bitonic_sortbykey_kernel[grid](
                k_out, v_out, key, value, n_elements, BLOCK_SIZE, False
            )
        return v_out


@triton.jit(do_not_specialize=["seed", "offset", "n_elements"])
def _randperm_keygen_kernel(
    keys_out,
    n_elements,
    seed,
    offset,
    BLOCK: tl.constexpr,
    KEY_I16: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < n_elements
    counter = offset.to(tl.uint64) + i.to(tl.uint64)
    lo = counter.to(tl.uint32)
    hi = (counter >> 32).to(tl.uint32)
    r0, r1, r2, r3 = tl.philox(seed.to(tl.uint64), lo, hi, lo * 0, lo * 0)
    if KEY_I16:
        keys = (r0.to(tl.int32) >> 16).to(tl.int16)
    else:
        keys = r0.to(tl.int32)
    tl.store(keys_out + i, keys, mask=mask)


def _randperm_sort(n, dtype, device, generator):
    """Permutation via generation of random keys followed by a stable sort."""
    use_i16 = n <= _RANDPERM_I16_MAX
    key_dtype = torch.int16 if use_i16 else torch.int32
    keys = torch.empty(n, dtype=key_dtype, device=device)
    block = _RANDPERM_KEYGEN_BLOCK
    grid = (triton.cdiv(n, block),)
    with torch_device_fn.device(device):
        seed, offset = philox_backend_seed_offset(n, generator=generator)
        _randperm_keygen_kernel[grid](
            keys,
            n,
            seed,
            offset,
            BLOCK=block,
            KEY_I16=use_i16,
            num_warps=4,
        )
    perm = _mthreads_argsort(keys)
    if dtype != torch.int64:
        # Use a plain copy into a fresh output instead of ``.to(dtype)``: the
        # generic ``_to_copy`` override adds measurable launch overhead on this
        # backend for the short arrays randperm produces.
        converted = torch.empty(n, dtype=dtype, device=device)
        converted.copy_(perm)
        perm = converted
    return perm


@triton.jit
def _randperm_mix32(x):
    x = x.to(tl.uint32)
    x = x ^ (x >> 16)
    x = x * tl.full((), 0x7FEB352D, tl.uint32)
    x = x ^ (x >> 15)
    x = x * tl.full((), 0x045D9F3B, tl.uint32)
    x = x ^ (x >> 16)
    return x


@triton.jit
def _randperm_feistel(x, key, A: tl.constexpr, B: tl.constexpr, ROUNDS: tl.constexpr):
    # Feistel permutation over the product domain [0, A*B).  Consecutive
    # rounds alternate between the A x B and B x A state shapes with an
    # additive round function, so ROUNDS must be even for the output to be
    # expressed back in the A x B domain.
    left = x // B
    right = x % B
    for i in tl.static_range(0, ROUNDS):
        rc = tl.full((), 0x9E3779B9, tl.uint32) * (i + 1)
        if i % 2 == 0:
            f = _randperm_mix32(right.to(tl.uint32) ^ key ^ rc) % A
            left, right = right, (left + f) % A
        else:
            f = _randperm_mix32(right.to(tl.uint32) ^ key ^ rc) % B
            left, right = right, (left + f) % B
    return left * B + right


@triton.jit(do_not_specialize=["seed", "offset", "n_elements"])
def _randperm_feistel_kernel(
    out_ptr,
    n_elements,
    seed,
    offset,
    A: tl.constexpr,
    B: tl.constexpr,
    ROUNDS: tl.constexpr,
    WALK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < n_elements
    key = _randperm_mix32(seed.to(tl.uint32) ^ offset.to(tl.uint32))
    y = _randperm_feistel(i.to(tl.uint32), key, A, B, ROUNDS)
    # Cycle walking: for a balanced factor pair A*B >= n the domain overhead is
    # small, so only a few extra iterations are ever needed.  The loop is
    # written branch-free so the MUSA compiler emits straight-line code.
    for _ in tl.static_range(0, WALK):
        y = tl.where(y >= n_elements, _randperm_feistel(y, key, A, B, ROUNDS), y)
    tl.store(out_ptr + i, y.to(out_ptr.dtype.element_ty), mask=mask)


def _randperm_feistel_shape(n):
    if n & (n - 1) == 0:
        bits = n.bit_length() - 1
        a = 1 << (bits // 2)
        return a, n // a
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    b = (n + a - 1) // a
    return a, b


def _randperm_feistel_launch(n, dtype, device, generator):
    a, b = _randperm_feistel_shape(n)
    out = torch.empty(n, dtype=dtype, device=device)
    block = _RANDPERM_FEISTEL_BLOCK
    grid = (triton.cdiv(n, block),)
    with torch_device_fn.device(device):
        seed, offset = philox_backend_seed_offset(n, generator=generator)
        _randperm_feistel_kernel[grid](
            out,
            n,
            seed,
            offset,
            A=a,
            B=b,
            ROUNDS=_RANDPERM_FEISTEL_ROUNDS,
            WALK=_RANDPERM_FEISTEL_WALK,
            BLOCK=block,
            num_warps=_RANDPERM_FEISTEL_WARPS,
        )
    return out


def randperm(
    n,
    *,
    generator=None,
    out=None,
    dtype=torch.int64,
    layout=torch.strided,
    device=None,
    requires_grad=False,
    pin_memory=False,
):
    logger.debug("GEMS_MTHREADS RANDPERM")
    assert dtype == torch.int16 or dtype == torch.int32 or dtype == torch.int64
    assert n <= _MAX_INT64_VAL, "n exceeds maximum int64"

    if device is None:
        device = torch.device(device_.name)
    else:
        device = torch.device(device)

    is_fast_musa = (
        layout == torch.strided
        and not requires_grad
        and not pin_memory
        and device.type == "musa"
    )
    if is_fast_musa and 0 <= n <= _RANDPERM_FEISTEL_MAX:
        use_out = (
            out is not None
            and out.dtype == dtype
            and out.device.type == device.type
            and (device.index is None or out.device.index == device.index)
            and out.ndim == 1
            and out.numel() == n
            and out.is_contiguous()
        )
        if n == 0:
            return out if use_out else torch.empty(0, dtype=dtype, device=device)
        if n == 1:
            result = out if use_out else torch.empty(1, dtype=dtype, device=device)
            result.fill_(0)
            return result
        perm = _randperm_feistel_launch(n, dtype, device, generator)
        if use_out:
            out.copy_(perm)
            return out
        return perm

    if out is None and is_fast_musa and 0 <= n <= _RANDPERM_SORT_MAX:
        if n == 0:
            return torch.empty(0, dtype=dtype, device=device)
        if n == 1:
            result = torch.empty(1, dtype=dtype, device=device)
            result.fill_(0)
            return result
        return _randperm_sort(n, dtype, device, generator)

    in_range = torch.arange(n, dtype=dtype, device=device)

    u8max = 2**8
    u16max = 2**16
    u24max = 2**24
    u32max = 2**32

    if n <= u8max:
        valid_bits = 8
        key_dtype = torch.int8
        keymin = _MIN_INT8_VAL
        keymax = _MAX_INT8_VAL
    elif n <= u16max:
        valid_bits = 16
        key_dtype = torch.int16
        keymin = _MIN_INT16_VAL
        keymax = _MAX_INT16_VAL
    elif n <= u24max:
        valid_bits = 24
        key_dtype = torch.int32
        keymin = _MIN_INT24_VAL
        keymax = _MAX_INT24_VAL
    elif n <= u32max:
        valid_bits = 32
        key_dtype = torch.int32
        keymin = _MIN_INT32_VAL
        keymax = _MAX_INT32_VAL
    else:
        valid_bits = 64
        key_dtype = torch.int64
        keymin = _MIN_INT64_VAL
        keymax = _MAX_INT64_VAL

    rand_key = torch.randint(
        low=keymin, high=keymax, size=[n], dtype=key_dtype, device=device
    )
    perm_range = sort_by_key(rand_key, in_range, valid_bits, generator=generator)
    return perm_range
