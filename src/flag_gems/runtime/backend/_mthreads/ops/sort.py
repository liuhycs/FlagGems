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

from flag_gems.ops.sort import index_autograd
from flag_gems.utils.sort_impl import (
    RADIX_DUAL_INPLACE,
    SORT_KEY_MUSA,
    SortImplOptions,
    sort_stable_impl,
)
from flag_gems.utils.sort_utils import SortTuning

from .argsort import _argsort_merge_entry as _mthreads_argsort_merge_entry

logger = logging.getLogger(__name__)

MTHREADS_SORT_TUNING = SortTuning(
    fp32_merge_min_n=1024,
    row_warps_64=8,
    row_warps_256=8,
    row_warps_512=8,
    row_warps_1024=8,
    row_warps_small_narrow=8,
    row_warps_few_narrow=8,
    row_warps_few_wide=8,
    row_warps_many_narrow=8,
    row_warps_many_wide=8,
    radix16_block=512,
    radix16_large_n=131072,
    radix16_large_block=1024,
    radix16_warps=4,
    radix16_scatter_warps=8,
    radix16_passes=2,
    radix32_block=1024,
    radix32_warps=4,
    radix32_scatter_warps=8,
    radix32_passes=4,
    radix32_min_n=65536,
    radix32_max_rows=63,
)
# The 1-warp row sorts leave most of a wave idle; 8 warps is faster for
# every measured shape and never slower for the wide multi-row cases.
MTHREADS_SORT_OPTIONS = SortImplOptions(
    log_name="MTHREADS",
    key_mode=SORT_KEY_MUSA,
    bitonic_64=False,
    radix16_strategy=RADIX_DUAL_INPLACE,
    radix32_strategy=RADIX_DUAL_INPLACE,
    enable_f32_merge=True,
)
# ``enable_f32_merge`` turns a 32-bit sort into three launches (key pack +
# argsort merge + gather) instead of one packed-row kernel. For a single long
# row (the common 1-D case, incl. ``unique``'s internal sort) the packed path
# is at least as fast at every measured length; the f32-key merge still wins
# for many wide rows, so keep it for those.
MTHREADS_SORT_OPTIONS_SMALL = SortImplOptions(
    log_name="MTHREADS",
    key_mode=SORT_KEY_MUSA,
    bitonic_64=False,
    radix16_strategy=RADIX_DUAL_INPLACE,
    radix32_strategy=RADIX_DUAL_INPLACE,
    enable_f32_merge=False,
)


def _sort_impl(inp, dim=-1, descending=False, stable=False):
    # A single row is one long run: avoid the three-launch f32-merge path.
    # 2-byte types never take it (f32 merge is gated to 4-byte values).
    options = MTHREADS_SORT_OPTIONS
    if inp.element_size() == 4 and inp.ndim <= 1:
        options = MTHREADS_SORT_OPTIONS_SMALL
    return sort_stable_impl(
        inp,
        stable=stable,
        dim=dim,
        descending=descending,
        tuning=MTHREADS_SORT_TUNING,
        options=options,
        f32_merge_argsort_entry=_mthreads_argsort_merge_entry,
    )


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_MTHREADS SORT")
    return index_autograd(
        "sort", _sort_impl, [inp], {"dim": dim, "descending": descending}
    )


def sort_stable(inp, *, stable=True, dim=-1, descending=False):
    logger.debug("GEMS_MTHREADS SORT_STABLE")
    return index_autograd(
        "sort",
        _sort_impl,
        [inp],
        {"stable": stable, "dim": dim, "descending": descending},
    )
