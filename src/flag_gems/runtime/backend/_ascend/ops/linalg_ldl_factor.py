# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``linalg_ldl_factor``.

The generic implementation runs a scalar while-loop in a single program and
issues one scalar load/store per matrix element and per elimination step, so a
64x64 factor takes milliseconds.  This override keeps the whole (symmetrised)
matrix in a register tile and performs each elimination step as a vectorised
rank-1 update, reading row ``k`` (which equals column ``k`` of the symmetric
working matrix) with a single ``tl.gather``.  Both the symmetrisation and the
factorisation run in one kernel.

The kernel matches the generic semantics: ``LD`` holds ``D`` on the diagonal,
``L`` strictly below the diagonal, and zeros above it; ``pivots`` are the
1-based identity pivots (no pivoting).  Shapes with ``n > 64`` or inputs the
generic path rejects keep the generic implementation.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_MAX_MATRIX_SIZE = 64


def _generic():
    return importlib.import_module("flag_gems.ops.linalg_ldl_factor")


@libentry()
@triton.jit(
    do_not_specialize=["sa0", "sld0"],
)
def _ldl_factor_kernel(
    A,
    LD,
    pivots,
    sa0,
    sld0,
    N: tl.constexpr,
    N2: tl.constexpr,
    EVEN: tl.constexpr,
):
    b = tl.program_id(0)
    rows = tl.arange(0, N2)
    cols = tl.arange(0, N2)
    A_in = A + b * sa0
    if EVEN:
        m1 = tl.load(A_in + rows[:, None] * N + cols[None, :])
        m2 = tl.load(A_in + cols[None, :] * N + rows[:, None])
    else:
        rmask = (rows < N)[:, None] & (cols < N)[None, :]
        m1 = tl.load(A_in + rows[:, None] * N + cols[None, :], mask=rmask, other=0.0)
        m2 = tl.load(A_in + cols[None, :] * N + rows[:, None], mask=rmask, other=0.0)
    M = (m1.to(tl.float32) + m2.to(tl.float32)) * 0.5
    nmax = N2 * N2 - 1
    D = tl.zeros((N2,), dtype=tl.float32)
    idxrow = (rows * N2).to(tl.int32)
    for k in range(0, N):
        # The working matrix stays symmetric, so row k serves as column k.
        rowk = tl.gather(
            tl.reshape(M, [N2 * N2]), tl.minimum(idxrow + k, nmax).to(tl.int32), axis=0
        )
        d = tl.sum(tl.where(rows == k, rowk, 0.0), axis=0)
        inv = tl.where(d != 0.0, 1.0 / d, 0.0)
        D = tl.where(rows == k, d, D)
        rowfac = tl.where(rows == k, 1.0, rowk * inv)
        # Columns left of k are already finished; do not touch them (their
        # stored L values are needed for the trailing columns).
        v = tl.where(cols > k, rowk, tl.where(cols == k, d - 1.0, 0.0))
        M = M - (rowfac[:, None] * v[None, :])
    out = tl.where(rows[:, None] > cols[None, :], M, 0.0) + tl.where(
        rows[:, None] == cols[None, :], D[:, None], 0.0
    )
    LD_b = LD + b * sld0
    if EVEN:
        tl.store(LD_b + rows[:, None] * N + cols[None, :], out.to(LD.dtype.element_ty))
        tl.store(pivots + b * N + rows, rows + 1)
    else:
        rmask = (rows < N)[:, None] & (cols < N)[None, :]
        tl.store(
            LD_b + rows[:, None] * N + cols[None, :],
            out.to(LD.dtype.element_ty),
            mask=rmask,
        )
        tl.store(pivots + b * N + rows, rows + 1, mask=rows < N)


def ldl_factor(A, *, hermitian=False):
    if (
        A.dim() < 2
        or A.shape[-2] != A.shape[-1]
        or A.dtype != torch.float32
        or A.shape[-1] > _MAX_MATRIX_SIZE
        or not A.is_contiguous()
    ):
        return _generic().ldl_factor(A, hermitian=hermitian)

    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    if n == 0:
        return _generic().ldl_factor(A, hermitian=hermitian)

    batch_size = 1
    for dim in batch_shape:
        batch_size *= dim
    A_flat = A.reshape(batch_size, n, n)
    LD = torch.empty_like(A_flat)
    pivots = torch.empty((batch_size, n), dtype=torch.int32, device=A.device)
    n2 = max(16, triton.next_power_of_2(n))
    with torch_device_fn.device(A.device):
        _ldl_factor_kernel[(batch_size,)](
            A_flat,
            LD,
            pivots,
            A_flat.stride(0),
            LD.stride(0),
            N=n,
            N2=n2,
            EVEN=(n == n2),
        )
    return LD.reshape(A.shape), pivots.reshape(batch_shape + (n,))
