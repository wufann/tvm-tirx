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
"""The T.amdgcn instruction table: namespace consistency, per-entry instruction coverage,
every MFMA entry against numpy, and the semantics tests the table points at."""

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.backend.rocm import amdgcn, gen_coverage, table
from tvm_tirx.backend.rocm.amdgcn import DPP, SG, swizzle_bitmask
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env

TARGET = {"kind": "rocm", "mcpu": "gfx950"}
TESTS_ROOT = Path(__file__).resolve().parents[1]
requires_rocm_llvm = pytest.mark.skipif(not env.has_rocm(), reason="need a ROCm build")
requires_gfx950 = pytest.mark.skipif(
    not env.has_rocm() or tvm_tirx.rocm(0).compute_version != "9.5",
    reason="need a gfx950 GPU",
)


def device_asm(compiled):
    return compiled.mod.imports[0].inspect_source("asm")


# --------------------------------------------------------------------- consistency


def test_namespace_is_the_table():
    """T.amdgcn exposes exactly the table's instructions and constants, and every public
    function of the dialect module is one of them."""
    names = {e.name for e in table.INSTRUCTIONS}
    assert len(names) == len(table.INSTRUCTIONS)
    module = sys.modules[amdgcn.mfma.__module__]  # tvm_tirx.backend.rocm.amdgcn is an alias
    public = {
        n
        for n, v in vars(module).items()
        if inspect.isfunction(v) and v.__module__ == module.__name__ and not n.startswith("_")
    }
    assert public == names | {c for c in table.CONSTANTS if inspect.isfunction(getattr(module, c))}
    for name in names | set(table.CONSTANTS):
        assert hasattr(T.amdgcn, name), name


def test_table_tests_exist():
    for e in table.INSTRUCTIONS:
        if not e.test:
            continue
        path, func = e.test.split("::")
        source = (TESTS_ROOT / path).read_text()
        assert re.search(rf"^def {func}\(", source, re.M), f"{e.name}: {e.test} not found"


def test_coverage_table_renders():
    text = gen_coverage.generate()
    for e in table.INSTRUCTIONS:
        assert f"`{e.name}`" in text
    for e in table.MFMA.values():
        assert e.mnemonic in text


# --------------------------------------------------------------------- coverage


def _matrix():
    # The bf16 MFMA keeps its own accumulator: a different MFMA opcode accumulating into the
    # same registers right after it needs extra wait states that this LLVM does not insert.
    @T.function
    def func(A: T.Tensor((256,), "int32"), C: T.Tensor((512,), "float32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                acc = T.alloc_tensor(ty_args=[T.Tensor((8,), "float32", scope="local")])
                acc[T.Ramp(4, 1, 4)] = T.amdgcn.mfma(
                    "16x16x32",
                    "bf16",
                    T.reinterpret(A[T.Ramp(lane * 4, 1, 4)], ty="int16x8"),
                    T.reinterpret(A[T.Ramp(lane * 4, 1, 4)], ty="int16x8"),
                    T.Broadcast(T.float32(0), 4),
                )
                acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma_scale(
                    "16x16x128",
                    A[T.Ramp(lane * 4, 1, 4)],
                    A[T.Ramp(lane * 4, 1, 4)],
                    T.Broadcast(T.float32(0), 4),
                    A[lane],
                    A[lane],
                )
                acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma_scale_acc(
                    "16x16x128",
                    A[T.Ramp(lane * 4, 1, 4)],
                    A[T.Ramp(lane * 4, 1, 4)],
                    acc[T.Ramp(0, 1, 4)],
                    A[lane],
                    A[lane],
                    wait=True,
                )
                C[T.Ramp(lane * 4, 1, 4)] = acc[T.Ramp(0, 1, 4)]
                C[T.Ramp(256 + lane * 4, 1, 4)] = acc[T.Ramp(4, 1, 4)]

    return func


def _memory():
    @T.function
    def func(A: T.Tensor((1024,), "int32"), B: T.Tensor((1024,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                S = T.alloc_tensor(ty_args=[T.Tensor((1024,), "int32", scope="shared")])
                v = T.alloc_tensor(ty_args=[T.Tensor((4,), "int32", scope="local")])
                T.amdgcn.global_load_lds(T.address_of(A[lane * 4]), T.address_of(S[0]), 16)
                T.amdgcn.buffer_load_lds(T.address_of(A[0]), 4096, T.address_of(S[256]), lane * 16)
                T.amdgcn.s_waitcnt(vmcnt=0)
                T.amdgcn.s_barrier()
                v[T.Ramp(0, 1, 4)] = T.amdgcn.load(T.address_of(A[lane * 4]), "int32x4")
                T.amdgcn.store(T.address_of(S[512 + lane * 4]), v[T.Ramp(0, 1, 4)])
                v[T.Ramp(0, 1, 4)] = T.amdgcn.buffer_load(
                    T.address_of(A[0]), 4096, lane * 16, ty="int32x4"
                )
                T.amdgcn.buffer_store(T.address_of(B[0]), 4096, v[T.Ramp(0, 1, 4)], lane * 16)
                v[0] = T.amdgcn.atomic("add", T.address_of(B[1000]), 1, order="acq_rel")
                v[1] = T.amdgcn.atomic_cas(T.address_of(B[1001]), 0, lane)
                T.amdgcn.fence("release", "agent")
                T.amdgcn.s_waitcnt(lgkmcnt=0)
                T.amdgcn.s_barrier()
                r = T.alloc_tensor(ty_args=[T.Tensor((2,), "int32", scope="local")])
                r[T.Ramp(0, 1, 2)] = T.reinterpret(
                    T.amdgcn.ds_read_tr16_b64(T.address_of(S[lane * 2])), ty="int32x2"
                )
                r[T.Ramp(0, 1, 2)] = r[T.Ramp(0, 1, 2)] + T.amdgcn.ds_read_tr8_b64(
                    T.address_of(S[lane * 2])
                )
                r[T.Ramp(0, 1, 2)] = r[T.Ramp(0, 1, 2)] + T.amdgcn.ds_read_tr4_b64(
                    T.address_of(S[lane * 2])
                )
                v[T.Ramp(0, 1, 3)] = T.amdgcn.ds_read_tr6_b96(T.address_of(S[lane * 4]))
                B[lane] = v[0] + v[1] + v[2] + v[3] + r[0] + r[1]

    return func


def _sync():
    @T.function
    def func(A: T.Tensor((256,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            # several waves: LLVM drops s_barrier from single-wave workgroups
            with T.launch_thread("threadIdx.x", 256) as lane:
                T.amdgcn.s_setprio(2)
                T.amdgcn.s_sleep(1)
                A[lane] = A[lane] + 1
                T.amdgcn.sched_barrier(SG.VALU)
                T.amdgcn.sched_group_barrier(SG.VALU, 1, 0)
                T.amdgcn.s_waitcnt(vmcnt=0)
                T.amdgcn.s_barrier()
                T.amdgcn.s_setprio(0)

    return func


def _cross_lane():
    @T.function
    def func(
        A: T.Tensor((64,), "int32"), F: T.Tensor((64,), "float32"), B: T.Tensor((64,), "int32")
    ):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                pair = T.alloc_tensor(ty_args=[T.Tensor((4,), "int32", scope="local")])
                pair[T.Ramp(0, 1, 2)] = T.amdgcn.permlane32_swap(A[lane], A[lane] + 1)
                pair[T.Ramp(2, 1, 2)] = T.amdgcn.permlane16_swap(A[lane], A[lane] + 1)
                A[lane] = (
                    T.amdgcn.update_dpp(A[lane], A[lane], DPP.row_ror(8))
                    + T.amdgcn.ds_bpermute((63 - lane) * 4, A[lane])
                    + T.amdgcn.ds_permute(((lane + 1) % 64) * 4, A[lane])
                    + T.amdgcn.ds_swizzle(A[lane], swizzle_bitmask(xor_mask=1))
                    + T.amdgcn.readlane(A[lane], 5)
                    + T.amdgcn.writelane(T.int32(-7), 9, A[lane])
                    + T.amdgcn.readfirstlane(A[lane])
                    + pair[0]
                    + pair[2]
                )
                F[lane] = (
                    T.amdgcn.exp2(F[lane])
                    + T.amdgcn.log2(F[lane])
                    + T.amdgcn.rcp(F[lane])
                    + T.amdgcn.rsq(F[lane])
                    + T.reinterpret(T.amdgcn.cvt_pk_bf16_f32(F[lane], F[lane]), ty="float32")
                )
                q8 = T.amdgcn.cvt_scalef32_pk_fp8_f32(F[lane], F[lane], T.float32(2))
                q4 = T.amdgcn.cvt_scalef32_pk_fp4_f32(F[lane], F[lane], T.float32(2))
                cv = T.alloc_tensor(ty_args=[T.Tensor((2,), "int32", scope="local")])
                cv[T.Ramp(0, 1, 2)] = T.reinterpret(
                    T.amdgcn.cvt_scalef32_pk_f32_fp8(q8, T.float32(2))
                    + T.amdgcn.cvt_scalef32_pk_f32_fp4(q4, T.float32(2)),
                    ty="int32x2",
                )
                B[lane] = T.amdgcn.perm(cv[0], cv[1], 0x0C0D0703)
                T.amdgcn.asm("s_nop 0", "")

    return func


GROUPS = {
    "matrix": _matrix,
    "memory": _memory,
    "sync": _sync,
    "cross-lane": _cross_lane,
    "math": _cross_lane,
    "escape": _cross_lane,
}


@pytest.fixture(scope="module")
def group_asm():
    cache = {}

    def get(group):
        """(assembly, TIR script) of the group's example kernel, compiled once."""
        builder = GROUPS[group]
        if builder not in cache:
            func = builder()
            cache[builder] = (device_asm(tvm_tirx.compile(func, target=TARGET)), func.script())
        return cache[builder]

    return get


@requires_rocm_llvm
@pytest.mark.parametrize("name", [e.name for e in table.INSTRUCTIONS])
def test_instruction_coverage(name, group_asm):
    """Every table entry has an example; its assembly contains the entry's mnemonic."""
    entry = table.TABLE[name]
    assert entry.group in GROUPS, f"no example kernel for group {entry.group!r}"
    asm, script = group_asm(entry.group)
    if entry.check == "tir":
        call = f'call_llvm_intrin("{entry.mnemonic}"'
        assert call in script, f"{name}: no {call}...) in the TIR"
    else:
        assert re.search(entry.mnemonic, asm), f"{name}: /{entry.mnemonic}/ not in the assembly"


# --------------------------------------------------------------------- MFMA table

ml_dtypes = pytest.importorskip("ml_dtypes")
ELEMENTS = {
    "f32": np.float32,
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "i8": np.int8,
    "fp8": ml_dtypes.float8_e4m3fn,
    "bf8": ml_dtypes.float8_e5m2,
    "f64": np.float64,
}


def _shape(key):
    return tuple(int(x) for x in key.split("x"))


def _random(elem, shape, rng):
    if elem == "i8":
        return rng.integers(-128, 128, shape).astype(np.int8)
    return rng.uniform(-1, 1, shape).astype(ELEMENTS[elem])


def _lanes(matrix, rows, kpl):
    """Per-lane operand bytes of the generic layout (lane l: row l % rows, k block l // rows)."""
    return np.concatenate(
        [
            np.ascontiguousarray(
                matrix[lane % rows, (lane // rows) * kpl : (lane // rows + 1) * kpl]
            ).view(np.uint8)
            for lane in range(64)
        ]
    ).view(np.int32)


def _unpack_d(out, m, nacc, d_rows="blocked"):
    d = np.zeros((m, m), dtype=out.dtype)
    for lane in range(64):
        for i in range(nacc):
            if m == 16 and d_rows == "interleaved":
                d[lane // 16 + 4 * i, lane % 16] = out[lane * nacc + i]
            elif m == 16:
                d[(lane // 16) * 4 + i, lane % 16] = out[lane * nacc + i]
            else:
                d[(i // 4) * 8 + (lane // 32) * 4 + i % 4, lane % 32] = out[lane * nacc + i]
    return d


def _mfma_kernel(shape, dtype, entry, words, nacc, out_dtype):
    chunk = 2 if out_dtype == "float64" else 4
    zero = getattr(T, out_dtype)

    @T.function
    def func(
        A: T.Tensor((64 * words,), "int32"),
        B: T.Tensor((64 * words,), "int32"),
        D: T.Tensor((64 * nacc,), out_dtype),
    ):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                acc = T.alloc_tensor(ty_args=[T.Tensor((nacc,), out_dtype, scope="local")])
                acc[T.Ramp(0, 1, nacc)] = T.amdgcn.mfma(
                    shape,
                    dtype,
                    T.amdgcn.load(T.address_of(A[lane * words]), entry.a_ty),
                    T.amdgcn.load(T.address_of(B[lane * words]), entry.b_ty),
                    T.Broadcast(zero(0), nacc),
                )
                for i in range(nacc // chunk):
                    T.amdgcn.store(
                        T.address_of(D[lane * nacc + i * chunk]), acc[T.Ramp(i * chunk, 1, chunk)]
                    )

    return func


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("key", list(table.MFMA), ids=lambda k: f"{k[0]}-{k[1]}")
def test_mfma_table(key):
    """Every MFMA entry, with the generic lane layout, against a float64 / int64 matmul."""
    shape, dtype = key
    entry = table.MFMA[key]
    m, n, k = _shape(shape)
    kpl = m * k // 64
    rng = np.random.default_rng(0)
    a = _random(entry.a_elem, (m, k), rng)
    b = _random(entry.b_elem, (n, k), rng)
    out_dtype = entry.c_ty.split("x")[0] if entry.c_ty.count("x") else entry.c_ty
    nacc = int(entry.c_ty.split("x")[1])
    a_words = _lanes(a, m, kpl)
    words = a_words.size // 64
    f = tvm_tirx.compile(_mfma_kernel(shape, dtype, entry, words, nacc, out_dtype), target=TARGET)
    assert entry.mnemonic in device_asm(f)
    dev = tvm_tirx.rocm(0)
    out = tvm_tirx.runtime.tensor(np.zeros(64 * nacc, out_dtype), dev)
    f(
        tvm_tirx.runtime.tensor(a_words, dev),
        tvm_tirx.runtime.tensor(_lanes(b, n, kpl), dev),
        out,
    )
    got = _unpack_d(out.numpy(), m, nacc, entry.d_rows)
    if entry.a_elem == "i8":
        np.testing.assert_array_equal(got, a.astype(np.int64) @ b.astype(np.int64).T)
    else:
        ref = a.astype(np.float64) @ b.astype(np.float64).T
        tol = 1e-12 if out_dtype == "float64" else 1e-4
        np.testing.assert_allclose(got, ref, rtol=tol, atol=tol * k)


@pytest.mark.gpu
@requires_gfx950
def test_mfma_scale_zero_scales():
    """Constant zero scales select the unscaled f8f6f4 MFMA, which does not scale; the same
    zero computed at run time is E8M0 2^-127 per operand."""
    rng = np.random.default_rng(1)
    fp8 = ml_dtypes.float8_e4m3fn
    a = rng.uniform(-1, 1, (16, 128)).astype(fp8)
    b = rng.uniform(-1, 1, (16, 128)).astype(fp8)
    # lane l: row l % 16, K (l // 16) * 32 .. +32 -> 32 bytes = 8 int32
    pa, pb = _lanes(a, 16, 32), _lanes(b, 16, 32)

    def kernel(constant):
        def pick(S, lane):  # runs at trace time: a literal 0, or a value loaded at run time
            return 0 if constant else S[lane]

        @T.function
        def func(
            A: T.Tensor((512,), "int32"),
            B: T.Tensor((512,), "int32"),
            S: T.Tensor((64,), "int32"),
            C: T.Tensor((256,), "float32"),
        ):
            with T.launch_thread("blockIdx.x", 1):
                with T.launch_thread("threadIdx.x", 64) as lane:
                    va = T.alloc_tensor(ty_args=[T.Tensor((8,), "int32", scope="local")])
                    vb = T.alloc_tensor(ty_args=[T.Tensor((8,), "int32", scope="local")])
                    acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                    for h in range(2):
                        va[T.Ramp(h * 4, 1, 4)] = T.amdgcn.load(
                            T.address_of(A[lane * 8 + h * 4]), "int32x4"
                        )
                        vb[T.Ramp(h * 4, 1, 4)] = T.amdgcn.load(
                            T.address_of(B[lane * 8 + h * 4]), "int32x4"
                        )
                    scale = pick(S, lane)
                    acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma_scale(
                        "16x16x128",
                        va[T.Ramp(0, 1, 8)],
                        vb[T.Ramp(0, 1, 8)],
                        T.Broadcast(T.float32(0), 4),
                        scale,
                        scale,
                        fmt_a="fp8",
                        fmt_b="fp8",
                    )
                    C[T.Ramp(lane * 4, 1, 4)] = acc[T.Ramp(0, 1, 4)]

        return tvm_tirx.compile(func, target=TARGET)

    dev = tvm_tirx.rocm(0)
    ref = a.astype(np.float64) @ b.astype(np.float64).T

    def run(f, scale_byte):
        out = tvm_tirx.runtime.tensor(np.zeros(256, "float32"), dev)
        f(
            tvm_tirx.runtime.tensor(pa, dev),
            tvm_tirx.runtime.tensor(pb, dev),
            tvm_tirx.runtime.tensor(np.full(64, scale_byte, np.int32), dev),
            out,
        )
        return _unpack_d(out.numpy(), 16, 4)

    const = kernel(True)
    assert "v_mfma_f32_16x16x128_f8f6f4" in device_asm(const)
    np.testing.assert_allclose(run(const, 0), ref, rtol=1e-4, atol=1e-3)
    runtime = kernel(False)
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in device_asm(runtime)
    np.testing.assert_allclose(run(runtime, 127), ref, rtol=1e-4, atol=1e-3)
    assert np.abs(run(runtime, 0)).max() < 1e-30


# --------------------------------------------------------------------- semantics


@pytest.mark.gpu
@requires_gfx950
def test_readfirstlane():
    """The first active lane: lane 0 with all lanes active, lane 5 inside `lane >= 5`."""

    @T.function
    def func(A: T.Tensor((64,), "int32"), B: T.Tensor((128,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                B[lane] = T.amdgcn.readfirstlane(A[lane])
                if lane >= 5:
                    B[64 + lane] = T.amdgcn.readfirstlane(A[lane])

    f = tvm_tirx.compile(func, target=TARGET)
    a = np.arange(100, 164, dtype=np.int32)
    dev = tvm_tirx.rocm(0)
    out = tvm_tirx.runtime.tensor(np.zeros(128, np.int32), dev)
    f(tvm_tirx.runtime.tensor(a, dev), out)
    got = out.numpy()
    assert (got[:64] == a[0]).all()
    assert (got[64 + 5 :] == a[5]).all()


@pytest.mark.gpu
@requires_gfx950
def test_asm():
    """Inline asm with operands, results and a statement form."""

    @T.function
    def func(A: T.Tensor((64,), "int32"), B: T.Tensor((64,), "int32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                B[lane] = T.amdgcn.asm(
                    "v_add_u32 $0, $1, $2",
                    "=v,v,v",
                    A[lane],
                    T.int32(7),
                    ty="int32",
                    side_effects=False,
                )
                T.amdgcn.asm("s_nop 0", "")

    f = tvm_tirx.compile(func, target=TARGET)
    asm = device_asm(f)
    assert "v_add_u32" in asm and "s_nop 0" in asm
    a = np.arange(64, dtype=np.int32)
    dev = tvm_tirx.rocm(0)
    out = tvm_tirx.runtime.tensor(np.zeros(64, np.int32), dev)
    f(tvm_tirx.runtime.tensor(a, dev), out)
    np.testing.assert_array_equal(out.numpy(), a + 7)


if __name__ == "__main__":
    tvm_tirx.testing.main()
