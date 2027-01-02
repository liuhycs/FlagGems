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

"""Low-overhead raw Triton launchers for Hygon operator overrides.

Under ``flag_gems.use_gems`` every Python-level wrapper (``libentry`` etc.)
adds ~20-30 us of host dispatch per launch, which dominates small-operator
latency in ``do_bench``.  ``_RawLaunch`` compiles a kernel once with
``warmup=True`` (so prototype arguments are never executed) and then invokes
the compiled runner directly.
"""

import torch
import triton

from flag_gems.runtime import torch_device_fn

_RAW_CACHE = {}
_RAW_CACHE_LIMIT = 1024


def _tensor_key(t):
    if not isinstance(t, torch.Tensor):
        return None
    return (
        t.dtype,
        t.data_ptr() % 16 == 0,
        t.untyped_storage().size() <= (1 << 31) - 1,
    )


def _jit_of(kernel):
    fn = kernel
    while not isinstance(fn, triton.runtime.JITFunction):
        fn = getattr(fn, "fn", None)
        if fn is None:
            raise TypeError(f"{kernel!r} is not a Triton kernel")
    return fn


class RawLaunch:
    """Invoke a Triton kernel's raw launcher directly.

    All runtime (tensor/scalar) arguments must be passed positionally before
    the constexpr tail, which is fixed for the lifetime of the object.  The
    compiled ``CompiledKernel.run`` entry is called without Triton's Python
    wrapper layer (which re-resolves the stream and launch metadata on every
    call and costs several microseconds per launch).
    """

    __slots__ = (
        "_run",
        "_function",
        "_packed_metadata",
        "_grid",
        "_driver",
        "_dist_params",
        "consts",
    )

    def __init__(self, kernel, grid, runtime_proto, consts, num_warps):
        from triton.runtime import driver as triton_driver
        from triton.runtime.jit import DistributedRtContext

        jit = _jit_of(kernel)
        ck = jit.run(
            *runtime_proto,
            *consts,
            grid=grid,
            warmup=True,
            num_warps=num_warps,
        )
        if ck is None:
            raise RuntimeError(f"failed to compile {jit.__name__}")
        ck._init_handles()
        self._run = ck.run
        self._function = ck.function
        self._packed_metadata = ck.packed_metadata
        self._grid = grid
        self._driver = triton_driver.active
        # Triton's JIT path prepends two distributed-runtime pointers when the
        # lite distributed context is active; mirror that for the raw runner.
        dist_ctx = DistributedRtContext()
        self._dist_params = (
            (dist_ctx.comm_ptr, dist_ctx.mem_ptr) if dist_ctx.is_lite_mode else ()
        )
        self.consts = consts

    def __call__(self, *args):
        stream = self._driver.get_current_stream(self._driver.get_current_device())
        from triton import knobs

        enter_hook = knobs.runtime.launch_enter_hook
        if enter_hook is None:
            self._run(
                self._grid[0],
                self._grid[1],
                self._grid[2],
                stream,
                self._function,
                self._packed_metadata,
                None,
                None,
                None,
                *self._dist_params,
                *args,
                *self.consts,
            )
        else:
            # Slow path: honour active launch hooks (e.g. debugging/profiling).
            self._run(
                self._grid[0],
                self._grid[1],
                self._grid[2],
                stream,
                self._function,
                self._packed_metadata,
                None,
                enter_hook,
                knobs.runtime.launch_exit_hook,
                *self._dist_params,
                *args,
                *self.consts,
            )


def get_launch(kernel, grid, runtime_proto, consts, num_warps, device):
    """Return a cached :class:`RawLaunch` for ``kernel``.

    The cache key covers every value that affects Triton specialization:
    constexprs, launch options, the tensor dtypes/alignment/2GB-buffer-ops
    flags, and scalar specialization class (equal-to-1 and multiple-of-16).
    """
    scalar_spec = tuple(
        (type(a), (a == 1), (isinstance(a, int) and a % 16 == 0))
        for a in runtime_proto
        if not isinstance(a, torch.Tensor)
    )
    key = (
        kernel,
        grid,
        num_warps,
        consts,
        tuple(_tensor_key(a) for a in runtime_proto),
        scalar_spec,
    )
    launch = _RAW_CACHE.get(key)
    if launch is None:
        with torch_device_fn.device(device):
            launch = RawLaunch(kernel, grid, runtime_proto, consts, num_warps)
        if len(_RAW_CACHE) >= _RAW_CACHE_LIMIT:
            _RAW_CACHE.clear()
        _RAW_CACHE[key] = launch
    return launch


def launch_once(kernel, grid, runtime, consts, num_warps=4):
    device = runtime[0].device
    launch = get_launch(kernel, grid, runtime, consts, num_warps, device)
    with torch_device_fn.device(device):
        launch(*runtime)
