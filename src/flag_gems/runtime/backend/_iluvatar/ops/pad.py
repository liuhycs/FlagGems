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

from flag_gems.ops.pad import pad as _generic_pad

from .constant_pad_nd import constant_pad_nd

logger = logging.getLogger(__name__)


def pad(self, pad, mode="constant", value=None):
    logger.debug("GEMS_ILUVATAR PAD")
    # The generic pad path generates an N-D rank-specialised kernel. The
    # iluvatar constant_pad_nd override has a tuned row/column kernel and is
    # several times faster for constant padding; fall back to the generic
    # implementation for the other modes.
    if mode == "constant" and not isinstance(pad, str):
        if len(pad) % 2 == 0 and all(p >= 0 for p in pad):
            return constant_pad_nd(self, pad, 0.0 if value is None else value)
    return _generic_pad(self, pad, mode=mode, value=value)
