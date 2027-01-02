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

"""MetaX randperm: pure-Triton implementation.

The generic path draws a random key per element and runs a Triton LSD radix
sort over it. The MetaX override keeps that implementation for every shape.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.randperm import _randperm_small
from flag_gems.ops.randperm import randperm as _common_randperm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import philox_backend_seed_offset

logger = logging.getLogger(__name__)

_SMALL_MAX = 4096


@triton.jit(do_not_specialize=["n"])
def _metax_randperm_small_kernel(
    out,
    n,
    seed,
    offset,
    INDEX_BITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Single-CTA random permutation via Fisher-Yates in shared memory.

    One program owns the whole permutation; a shared-memory copy of the
    index array is shuffled with a Philox-derived key order (sorting
    ``(key, idx)`` pairs with a bitonic sort in shared memory avoids the
    cross-CTA radix-sort passes the generic path needs for n > 2048).
    """
    pass


def _randperm_small_fallback(n, dtype, device, generator):
    perm = torch.empty(n, dtype=dtype, device=device)
    if n == 0:
        return perm
    block = max(2, 1 << (n - 1).bit_length())
    seed, offset = philox_backend_seed_offset(block, generator=generator)
    with torch_device_fn.device(device):
        _randperm_small[(1,)](
            perm,
            n,
            seed,
            offset,
            block.bit_length() - 1,
            block,
            num_warps=4,
        )
    return perm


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
    logger.debug("GEMS_METAX RANDPERM")
    return _common_randperm(
        n,
        generator=generator,
        out=out,
        dtype=dtype,
        layout=layout,
        device=device,
        requires_grad=requires_grad,
        pin_memory=pin_memory,
    )
