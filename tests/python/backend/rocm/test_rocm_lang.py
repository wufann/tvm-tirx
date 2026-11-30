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

"""ROCm launch settings and CDNA language helpers (no GPU needed)."""

# The parser consumes named IR bindings that Python sees as unused.
# ruff: noqa: F841

import pytest

from tvm_tirx.backend.rocm.amdgcn import SG, waitcnt_imm
from tvm_tirx.backend.rocm.lang import LdsRing, alternate, interleave, spread
from tvm_tirx.backend.rocm.launch import KernelAttributes, LaunchConfig
from tvm_tirx.script import tirx as T


def test_launch_config_validation():
    cfg = LaunchConfig(grid=(4, 2), block=256)
    assert cfg.grid == (4, 2) and cfg.waves == 4
    assert LaunchConfig(grid=8, block=64).grid == (8,)
    for block in (32, 96, 2048):
        with pytest.raises(ValueError, match="multiple of 64"):
            LaunchConfig(grid=1, block=block)
    with pytest.raises(ValueError, match="1 to 3"):
        LaunchConfig(grid=(1, 1, 1, 1), block=64)


def test_kernel_attributes():
    attrs = KernelAttributes(agpr_accumulators=True, waves_per_eu=1, llvm_options=("x=1",))
    assert attrs.function_attrs() == {"amdgpu-agpr-alloc": "256", "amdgpu-waves-per-eu": "1,1"}
    assert attrs.target_llvm_options() == ["amdgpu-mfma-vgpr-form=0", "x=1"]
    assert KernelAttributes().function_attrs() == {}
    assert KernelAttributes(agpr_alloc=128, llvm_fn_attrs={"a": 1}).function_attrs() == {
        "amdgpu-agpr-alloc": "128",
        "a": "1",
    }


def test_lds_ring_accounting():
    ring = LdsRing(["s0", "s1", "s2"])
    ring.issued(0, 4)
    ring.issued(1, 4)
    ring.other_loads(2)
    assert ring.outstanding_after(0) == 6
    assert ring.outstanding_after(1) == 2
    assert ring.slot(4) == "s1"
    with pytest.raises(ValueError, match="never issued"):
        ring.outstanding_after(2)


def test_lds_ring_rejects_overwriting_a_slot_in_use():
    ring = LdsRing(["s0", "s1"])
    ring.issued(0, 1)
    ring.issued(1, 1)  # slot 1 was never used: fine before any acquire
    with pytest.raises(ValueError, match="overwrite stage 0"):
        ring.issued(2, 1)  # slot 0 still holds stage 0, not acquired past yet


def test_spread_alternate():
    assert spread(10, 4) == [3, 3, 2, 2]
    assert alternate([1, 1], [2, 2, 2]) == [1, 2, 1, 2, 2]


def test_ring_and_interleave_emit_expected_waits():
    """acquire() waits only for the loads issued after its stage; interleave emits groups."""

    @T.function
    def func(A: T.Tensor((4096,), "int32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                S0 = T.alloc_tensor(ty_args=[T.Tensor((256,), "int32", scope="shared")])
                S1 = T.alloc_tensor(ty_args=[T.Tensor((256,), "int32", scope="shared")])
                S2 = T.alloc_tensor(ty_args=[T.Tensor((256,), "int32", scope="shared")])
                ring = LdsRing([S0, S1, S2])
                # stages are trace-time integers (the parser would turn a for-loop into TIR)
                T.amdgcn.buffer_load_lds(
                    T.address_of(A[0]), 16384, T.address_of(ring.slot(0)[0]), lane * 16, 0
                )
                ring.issued(0, 1)
                T.amdgcn.buffer_load_lds(
                    T.address_of(A[0]), 16384, T.address_of(ring.slot(1)[0]), lane * 16, 1024
                )
                ring.issued(1, 1)
                ring.acquire(0)  # stage 1's load may stay in flight: vmcnt(1)
                interleave(4, [SG.DS_READ, SG.VMEM_READ], lead=(SG.DS_READ, 2))

    text = func.script()
    assert str(waitcnt_imm(vmcnt=1)) in text, text
    assert text.count("sched.group.barrier") == 5, text
