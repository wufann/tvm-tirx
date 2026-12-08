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
"""T.amdgcn transposing LDS reads, atomics, fences and cache-scoped accesses on gfx950."""

import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.backend.rocm.amdgcn import CPOL
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env

TARGET = {"kind": "rocm", "mcpu": "gfx950"}
requires_gfx950 = pytest.mark.skipif(
    not env.has_rocm() or tvm_tirx.rocm(0).compute_version != "9.5",
    reason="need a gfx950 GPU",
)


def device_asm(compiled):
    return compiled.mod.imports[0].inspect_source("asm")


def compile_asm(func):
    return device_asm(tvm_tirx.compile(func, target=TARGET))


# ------------------------------------------------------------------ transposing reads

# name: (dialect function, element bits, elements per lane row, result dwords, row stride bytes)
TRANSPOSE = {
    "tr16": ("ds_read_tr16_b64", 16, 4, 2, 8),
    "tr8": ("ds_read_tr8_b64", 8, 8, 2, 8),
    "tr4": ("ds_read_tr4_b64", 4, 16, 2, 8),
    "tr6": ("ds_read_tr6_b96", 6, 16, 3, 16),
}


def transpose_model(rows, n):
    """Lane l, element e <- element (l mod n) of lane B + (16 / n) e + (l mod 16) // n."""
    out = np.zeros_like(rows)
    for lane in range(64):
        base = lane // 16 * 16
        for e in range(n):
            out[lane, e] = rows[base + (16 // n) * e + (lane % 16) // n, lane % n]
    return out


def pack(values, bits, nbytes):
    """Elements (little-endian bit stream) -> nbytes bytes."""
    stream = ((values[:, None] >> np.arange(bits)) & 1).astype(np.uint8).reshape(-1)
    stream = np.concatenate([stream, np.zeros(nbytes * 8 - stream.size, np.uint8)])
    return np.packbits(stream, bitorder="little")


def unpack(raw, bits, n):
    stream = np.unpackbits(raw.view(np.uint8), bitorder="little")[: n * bits]
    return stream.reshape(n, bits) @ (1 << np.arange(bits))


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("name", list(TRANSPOSE))
def test_transposing_lds_reads(name):
    fn, bits, n, nd, stride = TRANSPOSE[name]
    nwords = 64 * stride // 4
    read = getattr(T.amdgcn, fn)

    @T.function
    def func(src: T.Tensor((nwords,), "int32"), dst: T.Tensor((64 * nd,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                S = T.alloc_tensor(ty_args=[T.Tensor((nwords,), "int32", scope="shared")])
                for i in range(nwords // 64):
                    S[i * 64 + lane] = src[i * 64 + lane]
                T.amdgcn.s_waitcnt(lgkmcnt=0)
                T.amdgcn.s_barrier()
                v = T.alloc_tensor(ty_args=[T.Tensor((nd,), "int32", scope="local")])
                v[T.Ramp(0, 1, nd)] = T.reinterpret(
                    read(T.address_of(S[lane * (stride // 4)])), ty=f"int32x{nd}"
                )
                for i in range(nd):
                    dst[lane * nd + i] = v[i]

    f = tvm_tirx.compile(func, target=TARGET)
    insn = {"tr16": "b64_tr_b16", "tr8": "b64_tr_b8", "tr4": "b64_tr_b4", "tr6": "b96_tr_b6"}
    assert f"ds_read_{insn[name]}" in device_asm(f)
    rows = np.random.default_rng(0).integers(0, 1 << bits, (64, n))
    src = np.concatenate([pack(rows[lane], bits, stride) for lane in range(64)]).view(np.int32)
    dev = tvm_tirx.rocm(0)
    out = tvm_tirx.runtime.tensor(np.zeros(64 * nd, np.int32), dev)
    f(tvm_tirx.runtime.tensor(src, dev), out)
    got = np.stack([unpack(w, bits, n) for w in out.numpy().reshape(64, nd)])
    np.testing.assert_array_equal(got, transpose_model(rows, n))


# ------------------------------------------------------------------ atomics


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("scope", ["agent", "workgroup"])
def test_atomic_counter_and_cas(scope):
    """Every lane of 8 workgroups bumps one counter (global, or LDS at workgroup scope);
    the returned old values are a permutation. CAS: exactly one lane claims each slot."""
    nwg = 8 if scope == "agent" else 1
    use_global = scope == "agent"

    @T.function
    def func(
        counter: T.Tensor((1,), "int32"),
        olds: T.Tensor((nwg * 64,), "int32"),
        slots: T.Tensor((16,), "int32"),
        sum_: T.Tensor((1,), "float32"),
    ):
        with T.launch_thread("blockIdx.x", nwg) as b:
            with T.launch_thread("threadIdx.x", 64) as lane:
                L = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32", scope="shared")])
                r = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32", scope="local")])
                fr = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
                tid = b * 64 + lane
                if use_global:
                    olds[tid] = T.amdgcn.atomic("add", T.address_of(counter[0]), 1, scope=scope)
                else:
                    if lane == 0:
                        L[0] = 0
                    T.amdgcn.s_barrier()
                    olds[tid] = T.amdgcn.atomic("add", T.address_of(L[0]), 1, scope=scope)
                r[0] = T.amdgcn.atomic_cas(T.address_of(slots[tid % 16]), -1, tid, scope="agent")
                fr[0] = T.amdgcn.atomic(
                    "fadd", T.address_of(sum_[0]), T.float32(0.5), scope="agent"
                )

    f = tvm_tirx.compile(func, target=TARGET)
    asm = device_asm(f)
    assert "global_atomic_cmpswap" in asm and "atomic_add_f32" in asm
    dev = tvm_tirx.rocm(0)
    counter = tvm_tirx.runtime.tensor(np.zeros(1, np.int32), dev)
    olds = tvm_tirx.runtime.tensor(np.zeros(nwg * 64, np.int32), dev)
    slots = tvm_tirx.runtime.tensor(np.full(16, -1, np.int32), dev)
    total = tvm_tirx.runtime.tensor(np.zeros(1, np.float32), dev)
    f(counter, olds, slots, total)
    assert sorted(olds.numpy().tolist()) == list(range(nwg * 64))
    claimed = slots.numpy()
    assert all(c % 16 == i for i, c in enumerate(claimed))  # one lane of each residue won
    assert total.numpy()[0] == 0.5 * nwg * 64


@pytest.mark.gpu
@requires_gfx950
def test_last_arriver_merge_across_xcds():
    """Split partials merged by the last-arriving workgroup, without waiting. The splits of a
    group are consecutive workgroup ids, so they run on different XCDs: an agent-scope acq_rel
    ticket must publish the partials (buffer_wbl2 sc1) and invalidate stale lines (buffer_inv
    sc1). The last arriver also resets the ticket, so repeated calls stay correct."""
    groups, splits = 512, 8

    @T.function
    def func(
        inp: T.Tensor((groups * splits * 64,), "float32"),
        part: T.Tensor((groups * splits * 64,), "float32"),
        ticket: T.Tensor((groups,), "int32"),
        out: T.Tensor((groups * 64,), "float32"),
    ):
        with T.launch_thread("blockIdx.x", groups * splits) as b:
            with T.launch_thread("threadIdx.x", 64) as lane:  # one wave per workgroup
                g = b // splits
                part[b * 64 + lane] = inp[b * 64 + lane] * T.float32(2)
                old = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32", scope="local")])
                old[0] = 0
                if lane == 0:
                    old[0] = T.amdgcn.atomic(
                        "add", T.address_of(ticket[g]), 1, scope="agent", order="acq_rel"
                    )
                if T.amdgcn.readlane(old[0], 0) == splits - 1:
                    acc = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
                    acc[0] = T.float32(0)
                    for k in range(splits):
                        acc[0] = acc[0] + part[(g * splits + k) * 64 + lane]
                    out[g * 64 + lane] = acc[0]
                    if lane == 0:
                        T.amdgcn.store(T.address_of(ticket[g]), 0, scope="agent")

    f = tvm_tirx.compile(func, target=TARGET)
    asm = device_asm(f)
    assert "buffer_wbl2 sc1" in asm and "buffer_inv sc1" in asm
    dev = tvm_tirx.rocm(0)
    rng = np.random.default_rng(3)
    part = tvm_tirx.runtime.tensor(np.zeros(groups * splits * 64, np.float32), dev)
    ticket = tvm_tirx.runtime.tensor(np.zeros(groups, np.int32), dev)
    out = tvm_tirx.runtime.tensor(np.zeros(groups * 64, np.float32), dev)
    for _ in range(10):
        x = rng.standard_normal(groups * splits * 64).astype(np.float32)
        f(tvm_tirx.runtime.tensor(x, dev), part, ticket, out)
        expected = (2 * x).reshape(groups, splits, 64).sum(axis=1).reshape(-1)
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5, atol=1e-5)
        assert not ticket.numpy().any()


# ------------------------------------------------------------------ scopes and cache policy


def test_scoped_access_cache_bits():
    """Scoped loads / stores become atomic accesses with gfx950 scope bits; fences and
    buffer CPOL bits as documented."""

    @T.function
    def func(A: T.Tensor((256,), "int32"), B: T.Tensor((256,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                v = T.alloc_tensor(ty_args=[T.Tensor((4,), "int32", scope="local")])
                v[0] = T.amdgcn.load(T.address_of(A[lane]), "int32", scope="agent")
                v[1] = T.amdgcn.load(T.address_of(A[64 + lane]), "int32", scope="system")
                v[2] = T.amdgcn.load(T.address_of(A[128 + lane]), "int32", scope="workgroup")
                T.amdgcn.fence("release", "agent")
                T.amdgcn.store(T.address_of(B[lane]), v[0] + v[1] + v[2], scope="system")
                v[T.Ramp(0, 1, 4)] = T.amdgcn.buffer_load(
                    T.address_of(A[0]), 1024, lane * 16, ty="int32x4", aux=CPOL.SYSTEM
                )
                T.amdgcn.buffer_store(
                    T.address_of(B[0]), 1024, v[T.Ramp(0, 1, 4)], lane * 16, aux=CPOL.NT
                )

    lines = [line.strip() for line in compile_asm(func).splitlines()]

    def cpol(prefix):
        """Cache-policy tokens of each instruction starting with ``prefix``."""
        return sorted(
            " ".join(t for t in line.split() if t in ("sc0", "sc1", "nt"))
            for line in lines
            if line.startswith(prefix + " ")
        )

    assert cpol("global_load_dword") == ["sc0", "sc0 sc1", "sc1"]
    assert cpol("global_store_dword") == ["sc0 sc1"]
    assert "buffer_wbl2 sc1" in lines
    assert cpol("buffer_load_dwordx4") == ["sc0 sc1"]
    assert cpol("buffer_store_dwordx4") == ["nt"]


@pytest.mark.gpu
@requires_gfx950
def test_explicit_stores_to_dynamic_shape_tensors():
    """buffer_store / store into parameters with a symbolic shape: the device kernel re-declares
    those tensors, and the BF16 compute legalizer must keep the stores on the re-declared
    tensor (it used to leave the host's tensor variable there: "cannot find variable")."""
    n = T.dynamic("n", dtype="int32")

    @T.function
    def func(A: T.Tensor((n,), "float32"), B: T.Tensor((n,), "float32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                v = T.alloc_tensor(ty_args=[T.Tensor((2,), "float32", scope="local")])
                v[0] = T.float32(1) * lane
                v[1] = T.float32(2) * lane
                T.amdgcn.buffer_store(
                    T.address_of(A[0]), n * 4, v[T.Ramp(0, 1, 2)], lane * 8, aux=CPOL.SYSTEM
                )
                T.amdgcn.store(T.address_of(B[lane * 2]), v[T.Ramp(0, 1, 2)])

    f = tvm_tirx.compile(func, target=TARGET)
    dev = tvm_tirx.rocm(0)
    a = tvm_tirx.runtime.tensor(np.zeros(128, np.float32), dev)
    b = tvm_tirx.runtime.tensor(np.zeros(128, np.float32), dev)
    f(a, b)
    expected = np.stack([np.arange(64), 2 * np.arange(64)], axis=1).reshape(-1)
    np.testing.assert_array_equal(a.numpy(), expected)
    np.testing.assert_array_equal(b.numpy(), expected)


def test_shared_tensor_outside_launch_is_rejected():
    """A shared tensor allocated at the function root would reach the kernel as a pointer
    argument with no LDS behind it (I-012): compiling it is an error."""

    @T.function
    def func(A: T.Tensor((128,), "int32"), B: T.Tensor((128,), "int32")):
        S = T.alloc_tensor(ty_args=[T.Tensor((64,), "int32", scope="shared")])
        with T.launch_thread("blockIdx.x", 2) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                S[lane] = A[bx * 64 + lane]
                T.amdgcn.s_barrier()
                B[bx * 64 + lane] = S[63 - lane]

    with pytest.raises(Exception, match="allocated outside the kernel's launch regions"):
        compile_asm(func)


def test_scoped_access_rejects_16_bytes():
    @T.function
    def func(A: T.Tensor((256,), "int32"), B: T.Tensor((256,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                v = T.alloc_tensor(ty_args=[T.Tensor((4,), "int32", scope="local")])
                v[T.Ramp(0, 1, 4)] = T.amdgcn.load(
                    T.address_of(A[lane * 4]), "int32x4", scope="agent"
                )
                B[lane] = v[0]

    with pytest.raises(Exception, match="buffer_load / buffer_store with aux=CPOL"):
        compile_asm(func)


def test_memory_model_arguments_are_checked():
    from tvm_tirx.backend.rocm import amdgcn

    with pytest.raises(ValueError, match="order must be one of"):
        amdgcn.load(None, "int32", scope="agent", order="release")
    with pytest.raises(ValueError, match="needs a scope"):
        amdgcn.store(None, None, order="release")
    with pytest.raises(ValueError, match="atomic op must be one of"):
        amdgcn.atomic("mul", None, 1)
    with pytest.raises(ValueError, match="fence"):
        amdgcn.fence("relaxed")


if __name__ == "__main__":
    tvm_tirx.testing.main()
