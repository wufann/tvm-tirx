# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""ROCm kernel launch and compile settings for device-entry frontends (e.g. TIRx-lite).

The AMDGPU path lowers a kernel's thread structure through ordinary ``launch_thread``
regions (blockIdx.x/y/z, threadIdx.x), so these are plain descriptions: a frontend opens
the regions from ``LaunchConfig`` and applies ``KernelAttributes`` as function attributes
(``rocm.llvm_fn_attrs``) and target options (``llvm-options``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

WAVE_SIZE = 64
MAX_WORKGROUP_SIZE = 1024


def _static_int(value):
    try:
        return int(value)
    except TypeError:
        return None


@dataclass(frozen=True)
class LaunchConfig:
    """Grid (1-3 dimensions, static or symbolic extents) and a 1-D workgroup of whole waves."""

    grid: tuple
    block: int

    def __post_init__(self):
        grid = self.grid if isinstance(self.grid, tuple | list) else (self.grid,)
        if not 1 <= len(grid) <= 3:
            raise ValueError(f"grid must have 1 to 3 dimensions, got {len(grid)}")
        object.__setattr__(self, "grid", tuple(grid))
        block = _static_int(self.block)
        if block is None or block % WAVE_SIZE or not WAVE_SIZE <= block <= MAX_WORKGROUP_SIZE:
            raise ValueError(
                f"block must be a static multiple of {WAVE_SIZE} between {WAVE_SIZE} and "
                f"{MAX_WORKGROUP_SIZE}, got {self.block!r}"
            )
        object.__setattr__(self, "block", block)

    @property
    def waves(self) -> int:
        """Waves per workgroup."""
        return self.block // WAVE_SIZE


@dataclass(frozen=True)
class KernelAttributes:
    """Per-kernel AMDGPU code-generation settings.

    ``agpr_accumulators`` keeps MFMA accumulators in AGPRs, which needs both the function
    attribute ``amdgpu-agpr-alloc`` and the backend option ``-amdgpu-mfma-vgpr-form=0``;
    with only one of them LLVM picks the VGPR form and copies accumulators every iteration.
    ``llvm_fn_attrs`` adds raw LLVM function attributes and ``llvm_options`` raw backend
    options (``"name=value"``) applied for the duration of the build. ``noalias`` marks the
    kernel's tensor parameters as not aliasing each other.
    """

    agpr_accumulators: bool = False
    noalias: bool = True
    agpr_alloc: int | None = None
    waves_per_eu: int | tuple[int, int] | None = None
    llvm_fn_attrs: Mapping[str, str] = field(default_factory=dict)
    llvm_options: tuple[str, ...] = ()

    def function_attrs(self) -> dict[str, str]:
        """The ``rocm.llvm_fn_attrs`` dictionary these settings imply."""
        attrs = {}
        agpr_alloc = self.agpr_alloc
        if agpr_alloc is None and self.agpr_accumulators:
            agpr_alloc = 256
        if agpr_alloc is not None:
            attrs["amdgpu-agpr-alloc"] = str(agpr_alloc)
        if self.waves_per_eu is not None:
            lo, hi = (
                self.waves_per_eu
                if isinstance(self.waves_per_eu, tuple)
                else (self.waves_per_eu, self.waves_per_eu)
            )
            attrs["amdgpu-waves-per-eu"] = f"{lo},{hi}"
        attrs.update({str(k): str(v) for k, v in self.llvm_fn_attrs.items()})
        return attrs

    def target_llvm_options(self) -> list[str]:
        """The target ``llvm-options`` these settings imply."""
        options = ["amdgpu-mfma-vgpr-form=0"] if self.agpr_accumulators else []
        return options + [opt for opt in self.llvm_options if opt not in options]


__all__ = ["MAX_WORKGROUP_SIZE", "WAVE_SIZE", "KernelAttributes", "LaunchConfig"]
