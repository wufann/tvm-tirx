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
from tvm_tirx.backend.rocm.lang import LdsRing, PingPong, alternate, interleave, spread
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


def _trace(body):
    """Run ``body`` inside a minimal TVMScript function so the ring can emit its waits."""
    from tvm_tirx.script import ir_builder as IB
    from tvm_tirx.tirx.script import ir_builder as I

    with IB.IRBuilder() as ib:
        with I.function_():
            I.func_name_("probe")
            body()
    return ib.get().script()


def test_lds_ring_rejects_overwriting_a_slot_in_use():
    ring = LdsRing(["s0", "s1"])

    def body():
        ring.issued(0, 1)
        ring.issued(1, 1)  # slot 1 was never used
        ring.acquire(0)  # read of stage 0 in this epoch
        with pytest.raises(ValueError, match="overwrites stage 0"):
            ring.issued(2, 1)
        ring.sync()  # a barrier after the read
        ring.issued(2, 1)

    _trace(body)


def test_lds_ring_rejects_reading_before_a_covering_sync():
    ring = LdsRing(["s0", "s1"])

    def body():
        ring.issued(0, 1)
        with pytest.raises(ValueError, match="before a sync"):
            ring.read(0)
        ring.sync(0)
        assert ring.read(0) == "s0"
        ring.issued(1, 1)
        with pytest.raises(ValueError, match="before a sync"):
            ring.read(1)  # issued after the last covering sync

    _trace(body)


def test_lds_ring_regions_half_slot_refill():
    """Two regions per slot, refilled at two barriers per stage (1.5 stages of lookahead)."""
    slots = [{"a": f"s{i}a", "b": f"s{i}b"} for i in range(2)]
    ring = LdsRing(slots, regions=("a", "b"))
    vmcnts = []

    def body():
        for st in range(2):
            for r in "ab":
                ring.issued(st, 2, r)
        ring.sync((0, "a"))
        vmcnts.append(ring.outstanding_after(0, "a"))
        assert ring.read(0, "a") == "s0a"
        for k in range(4):
            vmcnts.append(ring.outstanding_after(k, "b"))
            ring.sync((k, "b"))  # Y_k: (k, a) read before this barrier
            ring.issued(k + 2, 2, "a")
            ring.read(k, "b")
            vmcnts.append(ring.outstanding_after(k + 1, "a"))
            ring.sync((k + 1, "a"))  # X_k: (k, b) read before this barrier
            ring.issued(k + 2, 2, "b")
            ring.read(k + 1, "a")
        with pytest.raises(ValueError, match="stage 4 region 'a'"):
            ring.issued(6, 2, "a")  # (4, a) was read after the last barrier

    text = _trace(body)
    # loads in flight behind each awaited region: stage 0 a has 0-b, 1-a, 1-b behind it, ...
    assert vmcnts[:5] == [6, 4, 4, 4, 4], vmcnts
    assert text.count("s.barrier") == 9, text
    with pytest.raises(ValueError, match="name one"):
        ring.issued(9, 1)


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


def test_pingpong_emits_offset_groups():
    """Group 1 passes one barrier before its first phase, group 0 one after its last."""
    from tvm_tirx import tirx

    wave = tirx.Var("wave", "int32")
    pp = PingPong(wave, num_waves=8)
    seen = []

    def program(group):
        seen.append(group)
        with pp.memory(lgkmcnt=0):
            pass
        with pp.compute():
            pass
        with pp.memory(vmcnt=2):
            pass
        with pp.compute():
            pass

    text = _trace(lambda: pp.run(program))
    assert seen == [0, 1]
    assert "wave // 4 == 0" in text, text
    then, other = text.split("else:")
    assert then.count("s.barrier") == 5 and other.count("s.barrier") == 5, text
    assert other.index("s.barrier") < other.index("s.waitcnt"), text  # lead barrier first
    assert text.count("s.setprio") == 8, text
    assert text.count("s.waitcnt") == 4, text


def test_pingpong_rejects_unpaired_barriers():
    from tvm_tirx import tirx

    pp = PingPong(tirx.Var("wave", "int32"), num_waves=4, prio=None)

    def uneven(group):
        with pp.memory():
            pass
        if group:
            with pp.compute():
                pass

    with pytest.raises(ValueError, match="phase sequences differ"):
        _trace(lambda: pp.run(uneven))
    with pytest.raises(ValueError, match="only valid inside"):
        with pp.memory():
            pass


def test_pingpong_shared_program():
    """per_group=False: one traced body for both groups between the lead / tail barriers."""
    from tvm_tirx import tirx

    wave = tirx.Var("wave", "int32")
    pp = PingPong(wave, num_waves=8)
    seen = []

    def program(group):
        seen.append(group)
        with pp.memory():
            pass
        with pp.compute():
            pass

    text = _trace(lambda: pp.run(program, per_group=False))
    assert len(seen) == 1 and not isinstance(seen[0], int)
    assert "else" not in text, text
    assert text.count("s.barrier") == 4 and text.count("s.setprio") == 2, text
    lead, tail = text.index("wave // 4 == 1"), text.index("wave // 4 == 0")
    assert lead < text.index("s.setprio") < tail, text
