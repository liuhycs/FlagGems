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
"""MUSA specialization for in-place ``addmv_``.

The in-place update shares the tuning heuristics of the out-of-place
``addmv`` kernel: the accumulator kernel writes the result directly into
``self`` so no temporary output tensor is allocated or copied back.
"""

import logging

import torch

from flag_gems.ops.addmv_ import addmv_ as default_addmv_
from flag_gems.runtime.backend._mthreads.ops.addmv import (
    _addmv_fast,
    _can_use_musa_addmv,
)

logger = logging.getLogger(__name__)


def addmv_(self, mat, vec, *, beta=1, alpha=1):
    logger.debug("GEMS_MTHREADS ADDMV_")
    if (
        not _can_use_musa_addmv(self, mat, vec)
        or self.ndim != 1
        or (self.numel() > 1 and self.stride(0) != 1)
    ):
        return default_addmv_(self, mat, vec, beta=beta, alpha=alpha)
    if torch.is_grad_enabled() and (
        self.requires_grad or mat.requires_grad or vec.requires_grad
    ):
        return default_addmv_(self, mat, vec, beta=beta, alpha=alpha)
    return _addmv_fast(self, mat, vec, beta, alpha)
