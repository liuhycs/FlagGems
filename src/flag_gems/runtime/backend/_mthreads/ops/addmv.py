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

"""MUSA specialization for ``addmv``.

The generic implementation autotunes a 2D ``BLOCK_N x BLOCK_M`` accumulator
over a config space whose smallest row tile is 128 wide, so small and medium
matrices run with too few CTAs.  This override keeps one register accumulator
per output row (``BLOCK_M`` rows per program), streams the reduction in
``BLOCK_K`` tiles and splits the reduction across programs (split-K) when the
matrix is large enough that a single pass under-fills the machine.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.addmv import AddmvFunction
from flag_gems.ops.addmv import _addmv_impl as _generic_impl
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Split the K reduction when the matrix has at least this many bytes and the
# row count alone would launch too few CTAs to saturate the device.
_SPLIT_K_MIN_BYTES = 8 * 1024 * 1024


@triton.jit
def _addmv_row_kernel(
    out_ptr,
    self_ptr,
    mat_ptr,
    vec_ptr,
    M,
    K,
    beta,
    alpha,
    stride_self,
    stride_m,
    stride_k,
    stride_v,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    for start_k in range(0, K, BLOCK_K):
        kk = start_k + offs_k
        mask_k = kk < K
        vec_vals = tl.load(vec_ptr + kk * stride_v, mask=mask_k, other=0.0).to(
            tl.float32
        )
        mat_vals = tl.load(
            mat_ptr + offs_m[:, None] * stride_m + kk[None, :] * stride_k,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(mat_vals * vec_vals[None, :], axis=1)
    if beta != 0.0:
        self_vals = tl.load(self_ptr + offs_m * stride_self, mask=mask_m, other=0.0)
        acc = beta * self_vals + alpha * acc
    else:
        acc = alpha * acc
    tl.store(out_ptr + offs_m, acc, mask=mask_m)


@triton.jit
def _addmv_split_kernel(
    mat_ptr,
    vec_ptr,
    partials_ptr,
    M,
    K,
    stride_m,
    stride_k,
    stride_v,
    NUM_SPLITS,
    SPLIT_K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    k0 = pid_k * SPLIT_K
    offs_k = tl.arange(0, BLOCK_K)
    for kk in range(0, SPLIT_K, BLOCK_K):
        k = k0 + kk + offs_k
        mask_k = k < K
        vec_vals = tl.load(vec_ptr + k * stride_v, mask=mask_k, other=0.0).to(
            tl.float32
        )
        mat_vals = tl.load(
            mat_ptr + offs_m[:, None] * stride_m + k[None, :] * stride_k,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(mat_vals * vec_vals[None, :], axis=1)
    tl.store(
        partials_ptr + (pid_m * NUM_SPLITS + pid_k) * BLOCK_M + tl.arange(0, BLOCK_M),
        acc,
        mask=mask_m,
    )


@triton.jit
def _addmv_reduce_kernel(
    out_ptr,
    self_ptr,
    partials_ptr,
    M,
    beta,
    alpha,
    stride_self,
    NUM_SPLITS,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for s in range(NUM_SPLITS):
        acc += tl.load(
            partials_ptr + (pid * NUM_SPLITS + s) * BLOCK_M + tl.arange(0, BLOCK_M),
            mask=mask_m,
            other=0.0,
        )
    if beta != 0.0:
        self_vals = tl.load(self_ptr + offs_m * stride_self, mask=mask_m, other=0.0)
        acc = beta * self_vals + alpha * acc
    else:
        acc = alpha * acc
    tl.store(out_ptr + offs_m, acc, mask=mask_m)


def _launch_row_kernel(out, self_t, mat, vec, beta, alpha, block_m, block_k, warps):
    m, k = mat.shape
    stride_self = self_t.stride(0) if self_t.ndim > 0 else 0
    with torch_device_fn.device(mat.device):
        _addmv_row_kernel[(triton.cdiv(m, block_m),)](
            out,
            self_t,
            mat,
            vec,
            m,
            k,
            beta,
            alpha,
            stride_self,
            mat.stride(0),
            mat.stride(1),
            vec.stride(0),
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            num_warps=warps,
            num_stages=2,
        )


def _launch_split_k(
    out, self_t, mat, vec, beta, alpha, block_m, block_k, warps, num_splits
):
    m, k = mat.shape
    row_blocks = triton.cdiv(m, block_m)
    split_k = triton.cdiv(k, num_splits)
    partials = torch.empty(
        (row_blocks * num_splits * block_m,), dtype=torch.float32, device=out.device
    )
    stride_self = self_t.stride(0) if self_t.ndim > 0 else 0
    with torch_device_fn.device(mat.device):
        _addmv_split_kernel[(row_blocks, num_splits)](
            mat,
            vec,
            partials,
            m,
            k,
            mat.stride(0),
            mat.stride(1),
            vec.stride(0),
            num_splits,
            split_k,
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            num_warps=warps,
            num_stages=3,
        )
        _addmv_reduce_kernel[(row_blocks,)](
            out,
            self_t,
            partials,
            m,
            beta,
            alpha,
            stride_self,
            num_splits,
            BLOCK_M=block_m,
            num_warps=4,
        )


def _addmv_dispatch(self_t, mat, vec, out, beta, alpha):
    m, k = mat.shape
    itemsize = mat.element_size()
    total_bytes = m * k * itemsize

    # A long reduction over few rows leaves most of the device idle; split the
    # K dimension into partial sums and combine them in a second kernel.
    if total_bytes >= _SPLIT_K_MIN_BYTES and k >= 16384 and m <= 2048:
        block_m = 4
        block_k = 1024
        num_warps = 8 if itemsize == 4 else 4
        num_splits = max(4, min(32, triton.cdiv(k, 4096)))
        _launch_split_k(
            out,
            self_t,
            mat,
            vec,
            beta,
            alpha,
            block_m,
            block_k,
            num_warps,
            num_splits,
        )
        return

    if k <= 128:
        block_m, block_k, num_warps = 8, 64, 8
    elif total_bytes >= 16 * 1024 * 1024:
        block_m, block_k, num_warps = (8, 256, 4) if itemsize == 4 else (16, 256, 8)
    else:
        block_m = 4
        block_k = min(triton.next_power_of_2(k), 1024)
        num_warps = 8
    _launch_row_kernel(out, self_t, mat, vec, beta, alpha, block_m, block_k, num_warps)


def _can_use_musa_addmv(self_t, mat, vec):
    if not (
        isinstance(self_t, torch.Tensor)
        and isinstance(mat, torch.Tensor)
        and isinstance(vec, torch.Tensor)
    ):
        return False
    if (
        self_t.device.type != "musa"
        or mat.device != self_t.device
        or vec.device != self_t.device
    ):
        return False
    if (
        self_t.dtype not in _SUPPORTED_DTYPES
        or mat.dtype != self_t.dtype
        or vec.dtype != self_t.dtype
    ):
        return False
    if mat.ndim != 2 or vec.ndim != 1:
        return False
    m, k = mat.shape
    if vec.shape[0] != k:
        return False
    if self_t.ndim == 0:
        return True
    if self_t.ndim == 1 and self_t.shape[0] in (m, 1):
        return True
    return False


def _prepare_addmv(self_t, mat, vec, beta, alpha):
    if isinstance(beta, torch.Tensor):
        beta = beta.item()
    if isinstance(alpha, torch.Tensor):
        alpha = alpha.item()
    beta = float(beta)
    alpha = float(alpha)
    mat_c = mat if (mat.stride(1) == 1 or mat.shape[1] <= 1) else mat.contiguous()
    vec_c = vec if (vec.numel() <= 1 or vec.stride(0) == 1) else vec.contiguous()
    if self_t.ndim == 0:
        self_c = self_t.reshape(1)
    elif self_t.stride(0) != 1 and self_t.numel() > 1:
        self_c = self_t.contiguous()
    else:
        self_c = self_t
    return self_c, mat_c, vec_c, beta, alpha


def addmv(self_t, mat, vec, *, beta=1, alpha=1):
    logger.debug("GEMS_MTHREADS ADDMV")
    if torch.is_grad_enabled() and (
        self_t.requires_grad or mat.requires_grad or vec.requires_grad
    ):
        return AddmvFunction.apply(self_t, mat, vec, beta, alpha)
    if not _can_use_musa_addmv(self_t, mat, vec):
        return _generic_impl(self_t, mat, vec, beta, alpha)
    self_c, mat_c, vec_c, beta, alpha = _prepare_addmv(self_t, mat, vec, beta, alpha)
    out = torch.empty((mat_c.shape[0],), device=mat_c.device, dtype=mat_c.dtype)
    self_b = self_c if self_c.shape == out.shape else self_c.expand(out.shape)
    _addmv_dispatch(self_b, mat_c, vec_c, out, beta, alpha)
    return out


# Re-export the specialized row kernel helpers for the in-place override.
def _addmv_fast(self_t, mat, vec, beta, alpha):
    """Run the MUSA addmv kernel writing the result into ``self_t``."""
    self_c, mat_c, vec_c, beta, alpha = _prepare_addmv(self_t, mat, vec, beta, alpha)
    self_b = (
        self_c
        if self_c.shape == (mat_c.shape[0],)
        else self_c.expand((mat_c.shape[0],))
    )
    _addmv_dispatch(self_b, mat_c, vec_c, self_c, beta, alpha)
    return self_t


__all__ = ["addmv"]
