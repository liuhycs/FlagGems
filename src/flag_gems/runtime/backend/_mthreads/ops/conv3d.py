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

"""MTHREADS override of :func:`flag_gems.ops.conv3d`.

The generic Triton ``conv3d`` autotunes a 20-configuration search space for
every distinct shape/stride/padding key. On MUSA each new key recompiles all
candidates (2-36 s per key), so the accuracy suite spends tens of minutes
compiling before reaching its timeout, and the selected kernel is still
4-20x slower than the vendor muDNN implementation on fp16/bf16 shapes.

This override dispatches supported MUSA 3D convolutions to the native
PrivateUse1 kernel that ``torch_musa`` registers for
``aten::convolution_overrideable`` -- the kernel ``torch.nn.functional.conv3d``
already reaches. The kernel handle is captured at import time, before
``flag_gems.enable()`` installs its own aten override, and invoked via
``call_boxed``, which bypasses the dispatcher entirely; therefore it cannot
recurse into FlagGems when FlagGems is enabled. Unsupported devices, dtypes and
layouts fall back to the generic FlagGems implementation.
"""

import logging

import torch

from flag_gems.ops.conv3d import conv3d as default_conv3d
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

# Moore Threads hardware does not support fp64.
_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}

_ZERO_OUTPUT_PADDING = (0, 0, 0)

try:
    _NATIVE_CONV3D = torch.library.get_kernel(
        "aten::convolution_overrideable", "PrivateUse1"
    )
    _NATIVE_KEYS = torch._C.DispatchKeySet(torch._C.DispatchKey.PrivateUse1)
except (AttributeError, KeyError, RuntimeError, ValueError):
    _NATIVE_CONV3D = None
    _NATIVE_KEYS = None


def _int3(value, name):
    if isinstance(value, (tuple, list)):
        if len(value) == 3:
            return (int(value[0]), int(value[1]), int(value[2]))
        if len(value) == 1:
            return (int(value[0]),) * 3
        raise RuntimeError(
            f"expected {name} to be a single int or a 3-tuple, got {value!r}"
        )
    return (int(value),) * 3


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS_MTHREADS CONV3D")

    if (
        _NATIVE_CONV3D is None
        or not isinstance(input, torch.Tensor)
        or not isinstance(weight, torch.Tensor)
        or input.device.type != "musa"
        or input.ndim != 5
        or weight.ndim != 5
        or input.dtype not in _SUPPORTED_DTYPES
        or weight.dtype != input.dtype
        or weight.device != input.device
        or (
            bias is not None
            and (
                not isinstance(bias, torch.Tensor)
                or bias.ndim != 1
                or bias.dtype != input.dtype
                or bias.device != input.device
            )
        )
    ):
        return default_conv3d(input, weight, bias, stride, padding, dilation, groups)

    groups = int(groups)
    if weight.shape[1] * groups != input.shape[1]:
        return default_conv3d(input, weight, bias, stride, padding, dilation, groups)

    # muDNN rejects non-contiguous weight/bias operands while ATen's conv3d
    # normalizes them first; do the same only when needed.
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    same_crops = None
    if isinstance(padding, str):
        mode = padding.lower()
        if mode == "valid":
            padding = (0, 0, 0)
        elif mode == "same":
            if type(stride) is not int:
                stride = _int3(stride, "stride")
            else:
                stride = (stride, stride, stride)
            if stride != (1, 1, 1):
                raise RuntimeError(
                    "padding='same' is not supported for strided convolutions"
                )
            if type(dilation) is not int:
                dilation = _int3(dilation, "dilation")
            else:
                dilation = (dilation, dilation, dilation)
            # Symmetric ceil padding followed by cropping the first output
            # element on each axis where dilation*(kernel-1) is odd reproduces
            # PyTorch's asymmetric "same" padding.
            totals = [d * (k - 1) for k, d in zip(weight.shape[2:], dilation)]
            padding = tuple((total + 1) // 2 for total in totals)
            same_crops = tuple(total & 1 for total in totals)
        else:
            raise ValueError(
                f"Unsupported padding string: {padding}, only 'valid'/'same' "
                "are allowed."
            )
    else:
        if type(padding) is not int:
            padding = _int3(padding, "padding")
        else:
            padding = (padding, padding, padding)

    if type(stride) is not int:
        stride = _int3(stride, "stride")
    else:
        stride = (stride, stride, stride)
    if type(dilation) is not int:
        dilation = _int3(dilation, "dilation")
    else:
        dilation = (dilation, dilation, dilation)

    if input.numel() == 0 or weight.numel() == 0:
        n, _, d_in, h_in, w_in = input.shape
        kd, kh, kw = weight.shape[2:]
        sd, sh, sw = stride
        pd, ph, pw = padding
        dd, dh, dw = dilation
        od = (d_in + 2 * pd - dd * (kd - 1) - 1) // sd + 1
        oh = (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        ow = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        return torch.empty(
            (n, weight.shape[0], od, oh, ow),
            device=input.device,
            dtype=input.dtype,
        )

    with torch_device_fn.device(input.device):
        output = _NATIVE_CONV3D.call_boxed(
            _NATIVE_KEYS,
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            False,
            _ZERO_OUTPUT_PADDING,
            groups,
        )

    if same_crops is not None:
        cd, ch, cw = same_crops
        if cd or ch or cw:
            output = output[..., cd:, ch:, cw:]
    return output
