# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend override for ``_upsample_nearest_exact3d``.

The generic kernel maps every output element to its source with an integer
division per element and loads it as a scattered gather, which is ~20-100x
slower than the native kernel on Ascend.  When each spatial axis is an exact
integer repeat (``out == in * ratio``, the common nearest-exact case), the
source index is just ``o // ratio`` and each input element is copied to a
contiguous block of output positions.  This override reads a ``(BD, BH, BW)``
input tile once and writes the ``(BD, BH, BW * RW)`` output rows with
contiguous stores, interleaving the width repeats in registers.

Shapes without an exact integer ratio, with non-positive scales, or with
channels that need broadcasting fall back to the generic kernel.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._upsample_nearest_exact3d import (
    _compute_out_size,
    _extract_io_and_params,
    _parse_scale_3d,
    _parse_size_3d,
)
from flag_gems.ops._upsample_nearest_exact3d import (
    _prepare_out_tensor as _generic_prepare_out_tensor,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _upsample_nearest_exact3d_repeat_kernel(
    in_ptr,
    out_ptr,
    NC,
    C,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    sN_in,
    sC_in,
    sD_in,
    sH_in,
    sW_in,
    sN_out,
    sC_out,
    sD_out,
    sH_out,
    sW_out,
    RD: tl.constexpr,
    RH: tl.constexpr,
    RW: tl.constexpr,
    BD: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_oh = tl.cdiv(OH, BH)
    n_od = tl.cdiv(OD, BD)
    per_plane = n_od * n_oh
    total = NC * per_plane
    od_offs = tl.arange(0, BD)
    oh_offs = tl.arange(0, BH)
    w_offs = tl.arange(0, BW)
    for tile in range(pid, total, nprog):
        nc = tile // per_plane
        rem = tile - nc * per_plane
        od0 = (rem // n_oh) * BD
        oh0 = (rem % n_oh) * BH
        n = nc // C
        c = nc - n * C
        od_ids = od0 + od_offs
        oh_ids = oh0 + oh_offs
        od_ok = od_ids < OD
        oh_ok = oh_ids < OH
        idv = od_ids // RD
        ihv = oh_ids // RH
        w_valid = w_offs < IW
        x = tl.load(
            in_ptr
            + (n * sN_in + c * sC_in)
            + idv[:, None, None] * sD_in
            + ihv[None, :, None] * sH_in
            + w_offs[None, None, :] * sW_in,
            mask=od_ok[:, None, None] & oh_ok[None, :, None] & w_valid[None, None, :],
            other=0.0,
        )
        if RW == 1:
            xo = x
            ow_ids = tl.arange(0, BW)
        elif RW == 2:
            xo = tl.reshape(tl.join(x, x), [BD, BH, BW * 2])
            ow_ids = tl.arange(0, BW * 2)
        elif RW == 4:
            x2 = tl.join(x, x)
            xo = tl.reshape(tl.join(x2, x2), [BD, BH, BW * 4])
            ow_ids = tl.arange(0, BW * 4)
        else:
            xo = x
            ow_ids = tl.arange(0, BW)
        omask = (
            od_ok[:, None, None] & oh_ok[None, :, None] & (ow_ids[None, None, :] < OW)
        )
        tl.store(
            out_ptr
            + (n * sN_out + c * sC_out)
            + od_ids[:, None, None] * sD_out
            + oh_ids[None, :, None] * sH_out
            + ow_ids[None, None, :] * sW_out,
            xo,
            mask=omask,
        )


def _repeat_fast_path(input, out, output_size, scale):
    if output_size is None or (scale is not None and any(v is not None for v in scale)):
        return False
    if input.ndim != 5 or input.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        return False
    if not input.is_contiguous() or not out.is_contiguous():
        return False
    _, C, ID, IH, IW = input.shape
    OD, OH, OW = out.shape[-3:]
    if min(ID, IH, IW, OD, OH, OW) <= 0:
        return False
    if OD % ID or OH % IH or OW % IW:
        return False
    rd, rh, rw = OD // ID, OH // IH, OW // IW
    if rw not in (1, 2, 4):
        return False
    BW = triton.next_power_of_2(IW)
    if BW > 128:
        return False
    # Choose a tile so that a block holds at most ~2K output elements.
    out_per_row = BW * rw
    BH = max(1, min(triton.next_power_of_2(OH), 2048 // out_per_row))
    BD = max(1, min(triton.next_power_of_2(OD), 64 // BH))
    NC = input.shape[0] * C
    n_od = triton.cdiv(OD, BD)
    n_oh = triton.cdiv(OH, BH)
    total = NC * n_od * n_oh
    grid = (min(total, 48),)
    with torch_device_fn.device(input.device):
        _upsample_nearest_exact3d_repeat_kernel[grid](
            input,
            out,
            NC,
            C,
            ID,
            IH,
            IW,
            OD,
            OH,
            OW,
            *input.stride(),
            *out.stride(),
            rd,
            rh,
            rw,
            BD,
            BH,
            BW,
        )
    return True


def _upsample_nearest_exact3d(*args, **kwargs):
    logger.debug("GEMS_ASCEND _UPSAMPLE_NEAREST_EXACT3D")
    in_t, _, out_dhw, scale_dhw = _extract_io_and_params(args, kwargs, expect_out=False)
    out_t = _generic_prepare_out_tensor(in_t, out_dhw, scale_dhw)
    if out_t.numel() == 0:
        return out_t
    if _repeat_fast_path(in_t, out_t, out_dhw, scale_dhw):
        return out_t
    from flag_gems.ops._upsample_nearest_exact3d import (
        _launch_upsample_nearest_exact3d_kernel,
    )

    return _launch_upsample_nearest_exact3d_kernel(
        in_t, out_t, output_size=out_dhw, scale=scale_dhw
    )


def _upsample_nearest_exact3d_vec(*args, **kwargs):
    return _upsample_nearest_exact3d(*args, **kwargs)
