# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``_convert_indices_from_csr_to_coo``.

The generic kernel decodes every stored entry with a global-memory bisection
(one scalar load per step per entry) and also computes the batch coordinate
with runtime int64 division/modulo.  On Ascend those scalar loads dominate:
4096 entries per batch over 1024 batches took ~50 ms.

This override loads the whole row-pointer vector for a batch into a register
tile once per program and resolves the row of each entry with an in-register
``tl.gather`` bisection (the row pointers are already sorted, and the gather
replaces the dependent scalar load chain).  Leading batch dims use pure
multiplication/addresses; the row and column output planes are written
contiguously.

Inputs whose total entry count is large enough that the float32 gather key
would lose integer precision fall back to the generic implementation.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_ALLOWED_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
# The row-pointer vector is held in fp32 for tl.gather (integer dtypes are
# rejected by the Ascend gather); every pointer value must stay exact.
_FP32_EXACT_LIMIT = 1 << 24
_MAX_GRID_Y = 65535


def _generic():
    return importlib.import_module("flag_gems.ops.convert_indices_from_csr_to_coo")


@libentry()
@triton.jit(
    do_not_specialize=[
        "n_rows",
        "nnz",
        "total",
        "nd",
        "crow_ls",
        "col_ls",
        "crow_bs",
        "col_bs",
    ]
)
def _csr2coo_bisect_kernel(
    crow_ptr,
    col_ptr,
    out_ptr,
    n_rows,
    nnz,
    total,
    nd,
    crow_ls,
    col_ls,
    crow_bs,
    col_bs,
    ext_ptr,
    bdiv_ptr,
    crow_strides_ptr,
    col_strides_ptr,
    STEP_LOG: tl.constexpr,
    OUT_INT32: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid_p = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK)
    p = pid_p * BLOCK + lanes
    m = p < nnz
    out_dtype = out_ptr.dtype.element_ty
    base_out = b * nnz
    crow_base = tl.zeros((), dtype=tl.int64)
    col_base = tl.zeros((), dtype=tl.int64)
    p64 = p.to(tl.int64)
    if nd == 1:
        crow_base = b * crow_bs
        col_base = b * col_bs
        if OUT_INT32:
            tl.store(out_ptr + base_out + p64, b.to(tl.int32).to(out_dtype), mask=m)
        else:
            tl.store(out_ptr + base_out + p64, b.to(out_dtype), mask=m)
    elif nd > 1:
        for k in range(nd):
            coord = (b // tl.load(bdiv_ptr + k).to(tl.int64)) % tl.load(ext_ptr + k).to(
                tl.int64
            )
            crow_base += coord * tl.load(crow_strides_ptr + k).to(tl.int64)
            col_base += coord * tl.load(col_strides_ptr + k).to(tl.int64)
            if OUT_INT32:
                coord = coord.to(tl.int32)
            tl.store(out_ptr + k * total + base_out + p64, coord.to(out_dtype), mask=m)
    # Ascend masked loads may still touch the computed address, so clamp the
    # index into the valid row-pointer range before loading.
    cp = tl.arange(0, ROWS)
    cp_safe = tl.minimum(cp, n_rows).to(tl.int64)
    crow_f = tl.load(
        crow_ptr + crow_base + cp_safe * crow_ls, mask=cp <= n_rows, other=0
    ).to(tl.float32)
    lo = tl.zeros((BLOCK,), tl.int32)
    hi = tl.zeros((BLOCK,), tl.int32) + n_rows
    p32 = p.to(tl.float32)
    for _ in tl.static_range(STEP_LOG):
        mid = (lo + hi) >> 1
        active = m & (lo < hi)
        midc = tl.where(active, mid, 0)
        mv = tl.gather(crow_f, midc, axis=0)
        c = active & (mv <= p32)
        lo = tl.where(c, mid + 1, lo)
        hi = tl.where(c, hi, mid)
    row = (lo - 1).to(tl.int64)
    p_safe = tl.minimum(p64, nnz - 1)
    colv = tl.load(col_ptr + col_base + p_safe * col_ls, mask=m, other=0).to(tl.int64)
    if TRANSPOSE:
        a = colv
        bb = row
    else:
        a = row
        bb = colv
    if OUT_INT32:
        a = a.to(tl.int32)
        bb = bb.to(tl.int32)
    tl.store(out_ptr + nd * total + base_out + p64, a.to(out_dtype), mask=m)
    tl.store(out_ptr + (nd + 1) * total + base_out + p64, bb.to(out_dtype), mask=m)


def _pick_block(n_rows, nnz, n_batch):
    rows = triton.next_power_of_2(max(n_rows + 1, 8))
    tile = max(rows, 64)
    if n_batch > 1:
        tile = max(tile, 1024)
        if nnz * n_batch > 1 << 20:
            tile = max(tile, 4096)
    block = triton.next_power_of_2(min(tile, max(nnz, 32)))
    return max(block, rows), rows


def _launch(crow, col, out_int32, transpose, out):
    nd = crow.dim() - 1
    crow_shape = crow.shape
    for k in range(nd):
        if crow_shape[k] != col.shape[k]:
            raise RuntimeError(
                "The size of tensor a (%d) must match the size of tensor b (%d) "
                "at non-singleton dimension %d" % (crow_shape[k], col.shape[k], k)
            )
    n_rows = int(crow_shape[-1]) - 1
    nnz = int(col.shape[-1])
    n_batch = 1
    for d in crow_shape[:nd]:
        n_batch *= int(d)
    total = n_batch * nnz

    out_dtype = torch.int32 if out_int32 else torch.int64
    if out is None:
        out = torch.empty((nd + 2, total), dtype=out_dtype, device=crow.device)
    else:
        if out.dtype != out_dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {out_dtype}, but got {out.dtype}"
            )
        if tuple(out.shape) != (nd + 2, total):
            out.resize_((nd + 2, total))

    if total == 0:
        return out

    if (
        crow.dtype not in _ALLOWED_DTYPES
        or col.dtype not in _ALLOWED_DTYPES
        or nnz >= _FP32_EXACT_LIMIT
        or n_rows >= _FP32_EXACT_LIMIT
        or n_batch > _MAX_GRID_Y
        or not out.is_contiguous()
    ):
        return _generic()._launch(crow, col, out_int32, transpose, out)

    if nd == 0:
        ext_t = torch.zeros(0, dtype=torch.int64, device=crow.device)
        bdiv_t = ext_t
        cs_t = ext_t
        cl_t = ext_t
    else:
        ext = [int(crow_shape[d]) for d in range(nd)]
        bdiv = [1] * nd
        for k in range(nd - 2, -1, -1):
            bdiv[k] = bdiv[k + 1] * ext[k + 1]
        ext_t = torch.tensor(ext, dtype=torch.int64, device=crow.device)
        bdiv_t = torch.tensor(bdiv, dtype=torch.int64, device=crow.device)
        cs_t = torch.tensor(
            [crow.stride(k) for k in range(nd)], dtype=torch.int64, device=crow.device
        )
        cl_t = torch.tensor(
            [col.stride(k) for k in range(nd)], dtype=torch.int64, device=crow.device
        )

    block, rows = _pick_block(n_rows, nnz, n_batch)
    grid = (triton.cdiv(nnz, block), n_batch)
    step_log = max(1, n_rows.bit_length())
    with torch_device_fn.device(crow.device):
        _csr2coo_bisect_kernel[grid](
            crow,
            col,
            out,
            n_rows,
            nnz,
            total,
            nd,
            crow.stride(-1),
            col.stride(-1),
            crow.stride(0) if nd >= 1 else 0,
            col.stride(0) if nd >= 1 else 0,
            ext_t,
            bdiv_t,
            cs_t,
            cl_t,
            STEP_LOG=step_log,
            OUT_INT32=out_int32,
            TRANSPOSE=transpose,
            BLOCK=block,
            ROWS=rows,
        )
    return out


def _convert_indices_from_csr_to_coo(
    crow_indices, col_indices, *, out_int32=False, transpose=False, out=None
):
    logger.debug("GEMS_ASCEND _CONVERT_INDICES_FROM_CSR_TO_COO")
    if not isinstance(out_int32, bool):
        raise TypeError(f"out_int32 must be a bool, got {type(out_int32).__name__}")
    if not isinstance(transpose, bool):
        raise TypeError(f"transpose must be a bool, got {type(transpose).__name__}")
    crow = crow_indices
    col = col_indices
    for name, t in (("crow_indices", crow), ("col_indices", col)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(
                f"_convert_indices_from_csr_to_coo: {name} must be a Tensor, "
                f"got {type(t).__name__}"
            )
        if t.dtype not in _ALLOWED_DTYPES:
            raise NotImplementedError(
                '"convert_indices_from_csr_to_coo_cuda" not implemented for '
                f"'{str(t.dtype).replace('torch.', '')}'"
            )
    if crow.dim() == 0 or col.dim() == 0:
        raise IndexError("Dimension specified as -1 but tensor has no dimensions")
    if crow.dim() != col.dim():
        raise RuntimeError(
            "crow_indices and col_indices are supposed to have the same "
            "dimensionality, but got %d and %d dimensional tensors, "
            "respectively." % (crow.dim(), col.dim())
        )
    return _launch(crow, col, out_int32, transpose, out)


def _convert_indices_from_csr_to_coo_out(
    crow_indices, col_indices, *, out_int32=False, transpose=False, out
):
    logger.debug("GEMS_ASCEND _CONVERT_INDICES_FROM_CSR_TO_COO_OUT")
    if not isinstance(out, torch.Tensor):
        raise TypeError(
            "_convert_indices_from_csr_to_coo.out: out must be a Tensor, got "
            f"{type(out).__name__}"
        )
    return _convert_indices_from_csr_to_coo(
        crow_indices,
        col_indices,
        out_int32=out_int32,
        transpose=transpose,
        out=out,
    )
