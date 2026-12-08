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

"""Tests for the T.amdgcn instruction dialect and inline asm on gfx950."""

# The parser consumes named IR bindings that Python sees as unused.
# ruff: noqa: F841

import re

import ml_dtypes
import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.backend.rocm.amdgcn import SG, waitcnt_imm
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env

TARGET = {"kind": "rocm", "mcpu": "gfx950"}
requires_gfx950 = pytest.mark.skipif(
    not env.has_rocm() or tvm_tirx.rocm(0).compute_version != "9.5",
    reason="need a gfx950 GPU",
)


def bf16_bits(x):
    """float32 array -> (bf16-rounded float32, int16 bit patterns)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return (r.astype(np.uint32) << 16).view(np.float32), r.view(np.int16)


def device_asm(compiled):
    return compiled.mod.imports[0].inspect_source("asm")


def test_waitcnt_imm():
    assert waitcnt_imm(vmcnt=0) == 0x0F70
    assert waitcnt_imm(vmcnt=8, lgkmcnt=0) == 0x0078
    assert waitcnt_imm(vmcnt=63) == 0xCF7F
    assert waitcnt_imm(lgkmcnt=0) == 0xC07F
    with pytest.raises(ValueError):
        waitcnt_imm(vmcnt=64)


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("shape", ["16x16x32", "32x32x16"])
def test_mfma_bf16(shape):
    m = int(shape.split("x")[0])
    k = int(shape.split("x")[2])
    nacc = m * m // 64
    kseg = 64 // m  # lanes groups along k

    @T.function
    def func(
        A: T.Tensor((m * k,), "int16"),
        Bt: T.Tensor((m * k,), "int16"),
        C: T.Tensor((m * m,), "float32"),
    ):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                acc = T.alloc_tensor(ty_args=[T.Tensor((nacc,), "float32", scope="local")])
                acc[T.Ramp(0, 1, nacc)] = T.amdgcn.mfma(
                    shape,
                    "bf16",
                    A[T.Ramp((lane % m) * k + (lane // m) * 8, 1, 8)],
                    Bt[T.Ramp((lane % m) * k + (lane // m) * 8, 1, 8)],
                    T.Broadcast(T.float32(0), nacc),
                )
                for i in range(nacc):
                    C[((i // 4) * 4 * kseg + (lane // m) * 4 + i % 4) * m + lane % m] = acc[i]

    f = tvm_tirx.compile(func, target=TARGET)
    assert f"v_mfma_f32_{shape}_bf16" in device_asm(f)
    a, a_bits = bf16_bits(np.random.uniform(-1, 1, (m, k)))
    b, b_bits = bf16_bits(np.random.uniform(-1, 1, (m, k)))
    dev = tvm_tirx.rocm(0)
    c = tvm_tirx.runtime.tensor(np.zeros(m * m, "float32"), dev)
    f(
        tvm_tirx.runtime.tensor(a_bits.reshape(-1), dev),
        tvm_tirx.runtime.tensor(b_bits.reshape(-1), dev),
        c,
    )
    np.testing.assert_allclose(c.numpy().reshape(m, m), a @ b.T, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("shape", ["16x16x32", "32x32x16"])
def test_mfma_f16(shape):
    """f16 MFMA: native float16x8 operands, same lane layout as bf16."""
    m = int(shape.split("x")[0])
    k = int(shape.split("x")[2])
    nacc = m * m // 64
    kseg = 64 // m

    @T.function
    def func(
        A: T.Tensor((m * k,), "float16"),
        Bt: T.Tensor((m * k,), "float16"),
        C: T.Tensor((m * m,), "float32"),
    ):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                acc = T.alloc_tensor(ty_args=[T.Tensor((nacc,), "float32", scope="local")])
                acc[T.Ramp(0, 1, nacc)] = T.amdgcn.mfma(
                    shape,
                    "f16",
                    A[T.Ramp((lane % m) * k + (lane // m) * 8, 1, 8)],
                    Bt[T.Ramp((lane % m) * k + (lane // m) * 8, 1, 8)],
                    T.Broadcast(T.float32(0), nacc),
                )
                for i in range(nacc):
                    C[((i // 4) * 4 * kseg + (lane // m) * 4 + i % 4) * m + lane % m] = acc[i]

    f = tvm_tirx.compile(func, target=TARGET)
    assert f"v_mfma_f32_{shape}_f16" in device_asm(f)
    a = np.random.uniform(-1, 1, (m, k)).astype("float16")
    b = np.random.uniform(-1, 1, (m, k)).astype("float16")
    dev = tvm_tirx.rocm(0)
    c = tvm_tirx.runtime.tensor(np.zeros(m * m, "float32"), dev)
    f(
        tvm_tirx.runtime.tensor(a.reshape(-1), dev),
        tvm_tirx.runtime.tensor(b.reshape(-1), dev),
        c,
    )
    ref = a.astype("float32") @ b.astype("float32").T
    np.testing.assert_allclose(c.numpy().reshape(m, m), ref, rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
@requires_gfx950
def test_global_load_lds_dwordx4():
    @T.function
    def func(A: T.Tensor((512,), "int16"), B: T.Tensor((512,), "int16")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                S = T.alloc_tensor(ty_args=[T.Tensor((512,), "int16", scope="shared")])
                T.amdgcn.global_load_lds(T.address_of(A[lane * 8]), T.address_of(S[0]), 16)
                T.amdgcn.s_waitcnt(vmcnt=0)
                for i in range(8):
                    B[lane * 8 + i] = S[lane * 8 + i]

    f = tvm_tirx.compile(func, target=TARGET)
    assert "global_load_lds_dwordx4" in device_asm(f)
    dev = tvm_tirx.rocm(0)
    a_np = np.random.randint(-32768, 32767, 512).astype("int16")
    b = tvm_tirx.runtime.tensor(np.zeros(512, "int16"), dev)
    f(tvm_tirx.runtime.tensor(a_np, dev), b)
    np.testing.assert_array_equal(b.numpy(), a_np)


@pytest.mark.gpu
@requires_gfx950
def test_cvt_pk_bf16():
    @T.function
    def func(A: T.Tensor((128,), "float32"), B: T.Tensor((64,), "int32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                B[lane] = T.amdgcn.cvt_pk_bf16_f32(A[2 * lane], A[2 * lane + 1])

    f = tvm_tirx.compile(func, target=TARGET)
    asm = device_asm(f)
    assert "v_cvt_pk_bf16_f32" in asm and "ASMSTART" not in asm  # an LLVM fptrunc, not asm
    a_np = np.random.uniform(-100, 100, 128).astype("float32")
    dev = tvm_tirx.rocm(0)
    b = tvm_tirx.runtime.tensor(np.zeros(64, "int32"), dev)
    f(tvm_tirx.runtime.tensor(a_np, dev), b)
    _, bits = bf16_bits(a_np)
    np.testing.assert_array_equal(b.numpy().view(np.int16), bits)


@pytest.mark.gpu
@requires_gfx950
def test_cvt_pk_bf16_feeds_mfma():
    """Operands packed from f32 straight into an MFMA: LLVM must see the VALU -> MFMA hazard."""
    m, k = 16, 32

    @T.function
    def func(
        A: T.Tensor((m * k,), "float32"),
        Bt: T.Tensor((m * k,), "int16"),
        C: T.Tensor((m * m,), "float32"),
    ):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                a = T.alloc_tensor(ty_args=[T.Tensor((8,), "float32", scope="local")])
                p = T.alloc_tensor(ty_args=[T.Tensor((4,), "int32", scope="local")])
                acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                base = (lane % m) * k + (lane // m) * 8
                a[T.Ramp(0, 1, 8)] = A[T.Ramp(base, 1, 8)] * T.Broadcast(T.float32(2), 8)
                for i in range(4):
                    p[i] = T.amdgcn.cvt_pk_bf16_f32(a[2 * i], a[2 * i + 1])
                acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma(
                    "16x16x32",
                    "bf16",
                    T.reinterpret(p[T.Ramp(0, 1, 4)], ty="int16x8"),
                    Bt[T.Ramp(base, 1, 8)],
                    T.Broadcast(T.float32(0), 4),
                )
                for i in range(4):
                    C[((lane // m) * 4 + i) * m + lane % m] = acc[i]

    f = tvm_tirx.compile(func, target=TARGET)
    assert "ASMSTART" not in device_asm(f)
    a, _ = bf16_bits(np.random.uniform(-0.5, 0.5, (m, k)))
    b, b_bits = bf16_bits(np.random.uniform(-1, 1, (m, k)))
    dev = tvm_tirx.rocm(0)
    c = tvm_tirx.runtime.tensor(np.zeros(m * m, "float32"), dev)
    f(
        tvm_tirx.runtime.tensor(a.reshape(-1), dev),
        tvm_tirx.runtime.tensor(b_bits.reshape(-1), dev),
        c,
    )
    np.testing.assert_allclose(c.numpy().reshape(m, m), (2 * a) @ b.T, rtol=1e-4, atol=1e-4)


def test_inline_asm_bad_constraint():
    @T.function
    def func(B: T.Tensor((64,), "int32")):
        with T.launch_thread("threadIdx.x", 64) as lane:
            B[lane] = T.call_llvm_inline_asm("v_mov_b32 $0, $1", "=v", lane, ty="int32")

    with pytest.raises(Exception, match="inline asm"):
        tvm_tirx.compile(func, target=TARGET)


def test_schedule_hints_in_isa():
    """setprio / sched_group_barrier are honored: loads and MFMAs come out interleaved."""
    kt_n, k = 8, 256

    @T.function
    def func(
        A: T.Tensor((16 * k,), "int16"),
        Bt: T.Tensor((16 * k,), "int16"),
        C: T.Tensor((256,), "float32"),
    ):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                for i in range(4):
                    acc[i] = T.float32(0)
                T.amdgcn.s_setprio(1)
                for kt in T.unroll(kt_n):
                    acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma(
                        "16x16x32",
                        "bf16",
                        A[T.Ramp((lane % 16) * k + kt * 32 + (lane // 16) * 8, 1, 8)],
                        Bt[T.Ramp((lane % 16) * k + kt * 32 + (lane // 16) * 8, 1, 8)],
                        acc[T.Ramp(0, 1, 4)],
                    )
                for kt in T.unroll(kt_n):
                    T.amdgcn.sched_group_barrier(SG.VMEM_READ, 2, 0)
                    T.amdgcn.sched_group_barrier(SG.MFMA, 1, 0)
                T.amdgcn.s_setprio(0)
                for i in range(4):
                    C[((lane // 16) * 4 + i) * 16 + lane % 16] = acc[i]

    s = device_asm(tvm_tirx.compile(func, target=TARGET))
    ops = [
        line.split()[0]
        for line in s.splitlines()
        if re.match(r"\s+(global_load|v_mfma|s_setprio)", line)
    ]
    seq = "".join({"global_load_dwordx4": "L", "s_setprio": "P"}.get(o, "M") for o in ops)
    assert seq.count("M") == kt_n and seq.startswith("P") and seq.endswith("P")
    assert "LLMLLM" in seq, seq


def _mfma_acc_kernel(fn_attrs):
    @T.function
    def func(
        A: T.Tensor((512,), "int16"), Bt: T.Tensor((512,), "int16"), C: T.Tensor((256,), "float32")
    ):
        T.func_attr(fn_attrs)
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma(
                    "16x16x32",
                    "bf16",
                    A[T.Ramp((lane % 16) * 32 + (lane // 16) * 8, 1, 8)],
                    Bt[T.Ramp((lane % 16) * 32 + (lane // 16) * 8, 1, 8)],
                    T.Broadcast(T.float32(0), 4),
                )
                for i in range(4):
                    C[((lane // 16) * 4 + i) * 16 + lane % 16] = acc[i]

    return func


def test_llvm_options_force_agpr_mfma_form():
    """target llvm-options + rocm.llvm_fn_attrs select the AGPR MFMA form, scoped to one build."""
    agpr_func = _mfma_acc_kernel({"rocm.llvm_fn_attrs": {"amdgpu-agpr-alloc": "256"}})
    target = {**TARGET, "llvm-options": ["amdgpu-mfma-vgpr-form=0"]}
    s = device_asm(tvm_tirx.compile(agpr_func, target=target))
    assert re.search(r"v_mfma_f32_16x16x32_bf16 a\[", s), "expected an AGPR accumulator"
    assert '"amdgpu-agpr-alloc"="256"' in tvm_tirx.compile(agpr_func, target=target).mod.imports[
        0
    ].inspect_source("hip")
    # the option is reset after the build: the default heuristics pick the VGPR form again
    s = device_asm(tvm_tirx.compile(_mfma_acc_kernel({}), target=TARGET))
    assert re.search(r"v_mfma_f32_16x16x32_bf16 v\[", s)


def test_llvm_options_unknown_rejected():
    with pytest.raises(Exception, match="Unknown LLVM option"):
        tvm_tirx.compile(
            _mfma_acc_kernel({}), target={**TARGET, "llvm-options": ["no-such-option=1"]}
        )


@pytest.mark.gpu
@requires_gfx950
def test_buffer_load_lds_dwordx4():
    """buffer_load ... lds: loop-invariant voffset + uniform soffset; zero for out-of-range."""

    @T.function
    def func(A: T.Tensor((1024,), "int16"), B: T.Tensor((1024,), "int16")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                S = T.alloc_tensor(ty_args=[T.Tensor((1024,), "int16", scope="shared")])
                for j in range(2):
                    # 2 x 1 KB rows of 64 lanes x 16 B; soffset moves to the second half of A,
                    # whose resource covers only 1.5 KB -> the last 512 B read as zero
                    T.amdgcn.buffer_load_lds(
                        T.address_of(A[0]), 1536, T.address_of(S[j * 512]), lane * 16, j * 1024
                    )
                T.amdgcn.s_waitcnt(vmcnt=0)
                for i in range(16):
                    B[lane * 16 + i] = S[lane * 16 + i]

    f = tvm_tirx.compile(func, target=TARGET)
    s = device_asm(f)
    assert re.search(r"buffer_load_dwordx4 v\d+, s\[\d+:\d+\], (s\d+|0) offen lds", s), s[-2000:]
    dev = tvm_tirx.rocm(0)
    a_np = np.random.randint(-32768, 32767, 1024).astype("int16")
    b = tvm_tirx.runtime.tensor(np.zeros(1024, "int16"), dev)
    f(tvm_tirx.runtime.tensor(a_np, dev), b)
    expect = a_np.copy()
    expect[768:] = 0
    np.testing.assert_array_equal(b.numpy(), expect)


FP4_VALUES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], "float32")


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("inplace", [False, True])
def test_mfma_scale_16x16x128_fp4(inplace):
    """MXFP4 block-scaled MFMA: fp4 e2m1 codes (low nibble = even element) and E8M0 scales;
    inplace = the tied-AGPR inline-asm form (mfma_scale_acc), scales from byte 1 via opsel."""
    rng = np.random.default_rng(0)
    a_codes = rng.integers(0, 16, (16, 128)).astype(np.uint8)
    b_codes = rng.integers(0, 16, (16, 128)).astype(np.uint8)
    a_scale = rng.integers(120, 134, (16, 4)).astype(np.uint8)  # E8M0, one per 32 K
    b_scale = rng.integers(120, 134, (16, 4)).astype(np.uint8)
    pack = lambda c: (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)  # noqa: E731
    deq = lambda c, s: FP4_VALUES[c] * np.repeat(2.0 ** (s.astype(np.float32) - 127), 32, axis=1)  # noqa: E731

    @T.function
    def func(
        A: T.Tensor((256,), "int32"),
        B: T.Tensor((256,), "int32"),
        SA: T.Tensor((64,), "uint8"),
        SB: T.Tensor((64,), "uint8"),
        C: T.Tensor((256,), "float32"),
    ):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                # row lane%16: 64 bytes = 16 int32; the lane's 32 fp4 = 16 bytes = 4 int32
                # at (lane//16)*4
                if inplace:
                    for i in range(4):
                        acc[i] = T.float32(0)
                    acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma_scale_acc(
                        "16x16x128",
                        A[T.Ramp((lane % 16) * 16 + (lane // 16) * 4, 1, 4)],
                        B[T.Ramp((lane % 16) * 16 + (lane // 16) * 4, 1, 4)],
                        acc[T.Ramp(0, 1, 4)],
                        T.shift_left(T.Cast("int32", SA[(lane % 16) * 4 + lane // 16]), 8),
                        T.shift_left(T.Cast("int32", SB[(lane % 16) * 4 + lane // 16]), 8),
                        opsel_a=1,
                        opsel_b=1,
                        wait=True,
                    )
                else:
                    acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma_scale(
                        "16x16x128",
                        A[T.Ramp((lane % 16) * 16 + (lane // 16) * 4, 1, 4)],
                        B[T.Ramp((lane % 16) * 16 + (lane // 16) * 4, 1, 4)],
                        T.Broadcast(T.float32(0), 4),
                        T.Cast("int32", SA[(lane % 16) * 4 + lane // 16]),
                        T.Cast("int32", SB[(lane % 16) * 4 + lane // 16]),
                    )
                for i in range(4):
                    C[((lane // 16) * 4 + i) * 16 + lane % 16] = acc[i]

    f = tvm_tirx.compile(func, target=TARGET)
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in device_asm(f)
    if inplace:
        assert re.search(
            r"v_mfma_scale_f32_16x16x128_f8f6f4 (a\[\d+:\d+\]), .*, \1, .*op_sel:\[1,1,0\]",
            device_asm(f),
        )
    dev = tvm_tirx.rocm(0)
    c = tvm_tirx.runtime.tensor(np.zeros(256, "float32"), dev)
    f(
        tvm_tirx.runtime.tensor(pack(a_codes).view(np.int32).reshape(-1), dev),
        tvm_tirx.runtime.tensor(pack(b_codes).view(np.int32).reshape(-1), dev),
        tvm_tirx.runtime.tensor(a_scale.reshape(-1), dev),
        tvm_tirx.runtime.tensor(b_scale.reshape(-1), dev),
        c,
    )
    ref = deq(a_codes, a_scale) @ deq(b_codes, b_scale).T
    np.testing.assert_allclose(
        c.numpy().reshape(16, 16), ref, rtol=1e-5, atol=1e-5 * np.abs(ref).max()
    )


def _fp4_code(x):
    """e2m1 code of x: nearest even on the grid 0, 0.5, ..., 6, saturating."""
    grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    mag = np.minimum(np.abs(x), 6.0)
    idx = np.searchsorted(grid, mag)
    lo, hi = np.clip(idx - 1, 0, 7), np.clip(idx, 0, 7)
    dlo, dhi = mag - grid[lo], grid[hi] - mag
    code = np.where(dlo < dhi, lo, np.where(dhi < dlo, hi, np.where(lo % 2 == 0, lo, hi)))
    return (code | np.where(np.signbit(x), 8, 0)).astype(np.uint32)  # -0 keeps its sign


def _perm_model(a, b, sel):
    src = np.concatenate([b.view(np.uint8).reshape(-1, 4), a.view(np.uint8).reshape(-1, 4)], 1)
    out = np.zeros((len(a), 4), np.uint8)
    for i in range(4):
        s = (sel >> (8 * i)) & 0xFF
        if s < 8:
            out[:, i] = src[:, s]
        elif s < 12:
            byte = src[:, [1, 3, 5, 7][s - 8]]
            out[:, i] = np.where(byte & 0x80, 0xFF, 0)
        else:
            out[:, i] = 0 if s == 12 else 0xFF
    return out.view(np.int32).reshape(-1)


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("fmt", ["fp8", "bf8"])
def test_scaled_conversions(fmt):
    """cvt_scalef32_pk_{fp8,bf8}_f32 / _f32_{fp8,bf8}, cvt_scalef32_pk_fp4_f32 / _f32_fp4 and
    perm against numpy: narrowing divides by the scale, widening multiplies."""
    np_fmt = ml_dtypes.float8_e4m3fn if fmt == "fp8" else ml_dtypes.float8_e5m2
    rng = np.random.default_rng(1)

    @T.function
    def func(
        A: T.Tensor((64,), "float32"),
        B: T.Tensor((64,), "float32"),
        S: T.Tensor((64,), "float32"),
        P8: T.Tensor((64,), "int32"),
        F8: T.Tensor((128,), "float32"),
        P4: T.Tensor((64,), "int32"),
        F4: T.Tensor((128,), "float32"),
        PM: T.Tensor((64,), "int32"),
    ):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                P8[lane] = T.amdgcn.cvt_scalef32_pk_fp8_f32(
                    A[lane], B[lane], S[lane], old=T.int32(0x11223344), hi=True, fmt=fmt
                )
                F8[T.Ramp(lane * 2, 1, 2)] = T.amdgcn.cvt_scalef32_pk_f32_fp8(
                    P8[lane], S[lane], hi=True, fmt=fmt
                )
                P4[lane] = T.amdgcn.cvt_scalef32_pk_fp4_f32(
                    A[lane], B[lane], S[lane], old=T.int32(0x55667788), byte=2
                )
                F4[T.Ramp(lane * 2, 1, 2)] = T.amdgcn.cvt_scalef32_pk_f32_fp4(
                    P4[lane], S[lane], byte=2
                )
                PM[lane] = T.amdgcn.perm(P8[lane], P4[lane], 0x0C0D0703 + (lane % 4) * 0x01010101)

    f = tvm_tirx.compile(func, target=TARGET)
    dev = tvm_tirx.rocm(0)
    a = (rng.standard_normal(64) * 4).astype(np.float32)
    b = (rng.standard_normal(64) * 4).astype(np.float32)
    s = (2.0 ** rng.integers(-3, 4, 64)).astype(np.float32)
    outs = [
        tvm_tirx.runtime.tensor(np.zeros(n, dt), dev)
        for n, dt in ((64, np.int32), (128, np.float32), (64, np.int32), (128, np.float32),
                      (64, np.int32))
    ]  # fmt: skip
    f(*(tvm_tirx.runtime.tensor(x, dev) for x in (a, b, s)), *outs)
    p8, f8, p4, f4, pm = (o.numpy() for o in outs)

    q8 = np.stack([(a / s).astype(np_fmt), (b / s).astype(np_fmt)], 1).view(np.uint8)
    expect8 = (q8[:, 0].astype(np.uint32) | (q8[:, 1].astype(np.uint32) << 8)) << 16 | 0x3344
    np.testing.assert_array_equal(p8.view(np.uint32), expect8)
    deq8 = q8.view(np_fmt).astype(np.float32) * s[:, None]
    np.testing.assert_array_equal(f8.reshape(64, 2), deq8)

    q4 = _fp4_code(a / s) | (_fp4_code(b / s) << 4)
    np.testing.assert_array_equal(p4.view(np.uint32), (q4 << 16) | 0x55000000 | 0x7788)
    grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    deq4 = np.stack([grid[q4 & 0xF], grid[q4 >> 4]], 1).astype(np.float32) * s[:, None]
    np.testing.assert_array_equal(f4.reshape(64, 2), deq4)

    sel = 0x0C0D0703 + (np.arange(64) % 4) * 0x01010101
    expect = np.concatenate(
        [_perm_model(p8[i : i + 1], p4[i : i + 1], int(sel[i])) for i in range(64)]
    )
    np.testing.assert_array_equal(pm, expect)


@pytest.mark.parametrize("guard", [0, 2, 6])
def test_mfma_scale_acc_guard(guard):
    """``guard`` wait states precede the MFMA inside the asm: LLVM does not pad VALU results
    (a scale shifted in registers here) before an inline-asm MFMA."""

    @T.function
    def func(A: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                for i in range(4):
                    acc[i] = T.float32(0)
                acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma_scale_acc(
                    "16x16x128",
                    A[T.Ramp(lane * 4, 1, 4)],
                    A[T.Ramp(lane * 4, 1, 4)],
                    acc[T.Ramp(0, 1, 4)],
                    T.shift_left(A[lane], 8),
                    T.shift_left(A[lane], 8),
                    wait=True,
                    guard=guard,
                )
                C[T.Ramp(lane * 4, 1, 4)] = acc[T.Ramp(0, 1, 4)]

    asm = device_asm(tvm_tirx.compile(func, target=TARGET))
    lines = [line.strip() for line in asm.splitlines() if line.strip()]
    at = next(i for i, line in enumerate(lines) if line.startswith("v_mfma_scale"))
    if guard:
        assert lines[at - 1] == f"s_nop {guard - 1}"
    else:
        assert not lines[at - 1].startswith("s_nop")


def test_mfma_scale_acc_guard_range():
    with pytest.raises(ValueError, match="guard"):
        T.amdgcn.mfma_scale_acc("16x16x128", None, None, None, None, None, guard=9)


@pytest.mark.gpu
@requires_gfx950
def test_explicit_memory_instructions():
    """load / store: 16-byte global and LDS accesses; buffer_load / buffer_store to VGPRs."""

    @T.function
    def func(A: T.Tensor((2048,), "int32"), B: T.Tensor((2048,), "int32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                S = T.alloc_tensor(ty_args=[T.Tensor((256,), "int32", scope="shared")])
                v = T.alloc_tensor(ty_args=[T.Tensor((4,), "int32", scope="local")])
                # global -> VGPR -> LDS -> VGPR -> global, 16 B per lane
                v[T.Ramp(0, 1, 4)] = T.amdgcn.load(T.address_of(A[lane * 4]), "int32x4")
                T.amdgcn.store(T.address_of(S[((lane + 1) % 64) * 4]), v[T.Ramp(0, 1, 4)])
                T.amdgcn.s_waitcnt(lgkmcnt=0)
                T.amdgcn.s_barrier()
                v[T.Ramp(0, 1, 4)] = T.amdgcn.load(T.address_of(S[lane * 4]), "int32x4")
                T.amdgcn.store(T.address_of(B[lane * 4]), v[T.Ramp(0, 1, 4)], nt=True)
                # buffer path over the second KB of A; the resource covers its first 512 B
                v[T.Ramp(0, 1, 4)] = T.amdgcn.buffer_load(
                    T.address_of(A[256]), 512, lane * 16, 0, ty="int32x4"
                )
                T.amdgcn.buffer_store(T.address_of(B[256]), 4096, v[T.Ramp(0, 1, 4)], lane * 16)

    f = tvm_tirx.compile(func, target=TARGET)
    s = device_asm(f)
    for pattern in (
        r"global_load_dwordx4 ",
        r"ds_write_b128 ",
        r"ds_read_b128 ",
        r"global_store_dwordx4 .* nt",
        r"buffer_load_dwordx4 v\[\d+:\d+\], v\d+, s\[\d+:\d+\], 0 offen",
        r"buffer_store_dwordx4 v\[\d+:\d+\], v\d+, s\[\d+:\d+\], 0 offen",
    ):
        assert re.search(pattern, s), (pattern, s[-3000:])
    dev = tvm_tirx.rocm(0)
    a_np = np.random.randint(-(2**31), 2**31 - 1, 2048).astype("int32")
    b = tvm_tirx.runtime.tensor(np.zeros(2048, "int32"), dev)
    f(tvm_tirx.runtime.tensor(a_np, dev), b)
    out = b.numpy()
    # lane l read the 16 B lane lane-1 wrote to LDS
    np.testing.assert_array_equal(out[:256], np.roll(a_np[:256].reshape(64, 4), 1, axis=0).ravel())
    expect = a_np[256:512].copy()
    expect[128:] = 0  # beyond num_records = 512 B = 128 int32
    np.testing.assert_array_equal(out[256:512], expect)


@pytest.mark.gpu
@requires_gfx950
def test_cross_lane_permutes():
    """ds_bpermute / ds_permute / ds_swizzle, readlane / writelane, permlane{16,32}_swap."""
    from tvm_tirx.backend.rocm.amdgcn import swizzle_bitmask

    @T.function
    def func(
        A: T.Tensor((64,), "int32"),
        F: T.Tensor((64,), "float32"),
        OUT: T.Tensor((9 * 64,), "int32"),
        OUTF: T.Tensor((64,), "float32"),
    ):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                pair = T.alloc_tensor(ty_args=[T.Tensor((4,), "int32", scope="local")])
                OUT[0 * 64 + lane] = T.amdgcn.ds_bpermute((63 - lane) * 4, A[lane])
                OUT[1 * 64 + lane] = T.amdgcn.ds_permute(((lane + 1) % 64) * 4, A[lane])
                OUT[2 * 64 + lane] = T.amdgcn.ds_swizzle(A[lane], swizzle_bitmask(xor_mask=1))
                OUT[3 * 64 + lane] = T.amdgcn.readlane(A[lane], 5)
                OUT[4 * 64 + lane] = T.amdgcn.writelane(T.int32(-7), 9, A[lane])
                pair[T.Ramp(0, 1, 2)] = T.amdgcn.permlane32_swap(A[lane], A[lane] + 1000)
                pair[T.Ramp(2, 1, 2)] = T.amdgcn.permlane16_swap(A[lane], A[lane] + 1000)
                for i in range(4):
                    OUT[(5 + i) * 64 + lane] = pair[i]
                OUTF[lane] = T.amdgcn.ds_bpermute((63 - lane) * 4, F[lane])

    f = tvm_tirx.compile(func, target=TARGET)
    s = device_asm(f)
    for ins in (
        "ds_bpermute_b32",
        "ds_permute_b32",
        "ds_swizzle_b32",
        "v_readlane_b32",
        "v_writelane_b32",
        "v_permlane32_swap_b32",
        "v_permlane16_swap_b32",
    ):
        assert ins in s, ins
    dev = tvm_tirx.rocm(0)
    a = np.arange(64, dtype="int32") * 3 + 1
    fl = np.random.uniform(-1, 1, 64).astype("float32")
    o = tvm_tirx.runtime.tensor(np.zeros(9 * 64, "int32"), dev)
    of = tvm_tirx.runtime.tensor(np.zeros(64, "float32"), dev)
    f(tvm_tirx.runtime.tensor(a, dev), tvm_tirx.runtime.tensor(fl, dev), o, of)
    out = o.numpy().reshape(9, 64)
    lanes = np.arange(64)
    b = a + 1000
    np.testing.assert_array_equal(out[0], a[63 - lanes])  # pull
    np.testing.assert_array_equal(out[1], a[(lanes - 1) % 64])  # push to lane + 1
    np.testing.assert_array_equal(out[2], a[lanes ^ 1])
    np.testing.assert_array_equal(out[3], np.full(64, a[5]))
    np.testing.assert_array_equal(out[4], np.where(lanes == 9, -7, a))
    # permlane32: a's lanes 32..63 <-> b's lanes 0..31
    np.testing.assert_array_equal(out[5], np.concatenate([a[:32], b[:32]]))
    np.testing.assert_array_equal(out[6], np.concatenate([a[32:], b[32:]]))
    # permlane16: odd rows of a <-> even rows of b
    r = lambda x, i: x[16 * i : 16 * i + 16]  # noqa: E731
    np.testing.assert_array_equal(out[7], np.concatenate([r(a, 0), r(b, 0), r(a, 2), r(b, 2)]))
    np.testing.assert_array_equal(out[8], np.concatenate([r(a, 1), r(b, 1), r(a, 3), r(b, 3)]))
    np.testing.assert_array_equal(of.numpy(), fl[63 - lanes])


DPP_CASES = [
    # (name, ctrl, row_mask, bound_ctrl, model(src, old) -> dst)
    (
        "row_shr1_bound",
        lambda D: D.row_shr(1),
        0xF,
        True,
        lambda s, o, n: np.where(n % 16 >= 1, s[n - 1], 0),
    ),
    (
        "row_shr1_old",
        lambda D: D.row_shr(1),
        0xF,
        False,
        lambda s, o, n: np.where(n % 16 >= 1, s[n - 1], o),
    ),
    (
        "row_ror4",
        lambda D: D.row_ror(4),
        0xF,
        False,
        lambda s, o, n: np.where(n % 16 >= 4, s[n - 4], s[(n + 12) % 64]),
    ),
    (
        "quad_perm_rev",
        lambda D: D.quad_perm(3, 2, 1, 0),
        0xF,
        False,
        lambda s, o, n: s[(n & ~3) + 3 - (n & 3)],
    ),
    (
        "row_mirror",
        lambda D: D.ROW_MIRROR,
        0xF,
        False,
        lambda s, o, n: s[(n & ~15) + 15 - (n & 15)],
    ),
    ("wave_shr1", lambda D: D.WAVE_SHR1, 0xF, True, lambda s, o, n: np.where(n > 0, s[n - 1], 0)),
    (
        "row_bcast15",
        lambda D: D.ROW_BCAST15,
        0xA,
        False,
        lambda s, o, n: np.where((n // 16) % 2 == 1, s[(n & 0x30) - 1], o),
    ),
]


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("case", DPP_CASES, ids=[c[0] for c in DPP_CASES])
def test_update_dpp(case):
    from tvm_tirx.backend.rocm.amdgcn import DPP

    _, ctrl, row_mask, bound, model = case

    @T.function
    def func(A: T.Tensor((64,), "int32"), OUT: T.Tensor((64,), "int32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                OUT[lane] = T.amdgcn.update_dpp(
                    T.int32(-1), A[lane], ctrl(DPP), row_mask, 0xF, bound
                )

    f = tvm_tirx.compile(func, target=TARGET)
    dev = tvm_tirx.rocm(0)
    a = np.arange(64, dtype="int32") * 7 + 3
    o = tvm_tirx.runtime.tensor(np.zeros(64, "int32"), dev)
    f(tvm_tirx.runtime.tensor(a, dev), o)
    lanes = np.arange(64)
    np.testing.assert_array_equal(o.numpy(), model(a, np.full(64, -1), lanes))


@pytest.mark.gpu
@requires_gfx950
def test_row_max_by_dpp_rotates():
    """Max over each 16-lane row (an MFMA output row) in four row_ror steps; every lane ends
    with its row's max -- the softmax row reduction of attention."""
    from tvm_tirx.backend.rocm.amdgcn import DPP

    @T.function
    def func(X: T.Tensor((64,), "float32"), OUT: T.Tensor((64,), "float32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                m = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
                m[0] = X[lane]
                # rotate by 8, 4, 2, 1 within the row (the parser takes no Python-list loops)
                m[0] = T.max(m[0], T.amdgcn.update_dpp(m[0], m[0], DPP.row_ror(8)))
                m[0] = T.max(m[0], T.amdgcn.update_dpp(m[0], m[0], DPP.row_ror(4)))
                m[0] = T.max(m[0], T.amdgcn.update_dpp(m[0], m[0], DPP.row_ror(2)))
                m[0] = T.max(m[0], T.amdgcn.update_dpp(m[0], m[0], DPP.row_ror(1)))
                OUT[lane] = m[0]

    f = tvm_tirx.compile(func, target=TARGET)
    assert "row_ror:8" in device_asm(f)
    dev = tvm_tirx.rocm(0)
    x = np.random.uniform(-10, 10, 64).astype("float32")
    o = tvm_tirx.runtime.tensor(np.zeros(64, "float32"), dev)
    f(tvm_tirx.runtime.tensor(x, dev), o)
    np.testing.assert_array_equal(o.numpy(), np.repeat(x.reshape(4, 16).max(axis=1), 16))


@pytest.mark.gpu
@requires_gfx950
def test_transcendentals():
    @T.function
    def func(X: T.Tensor((64,), "float32"), OUT: T.Tensor((4 * 64,), "float32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as lane:
                OUT[0 * 64 + lane] = T.amdgcn.exp2(X[lane] - T.float32(4))
                OUT[1 * 64 + lane] = T.amdgcn.log2(X[lane])
                OUT[2 * 64 + lane] = T.amdgcn.rcp(X[lane])
                OUT[3 * 64 + lane] = T.amdgcn.rsq(X[lane])

    f = tvm_tirx.compile(func, target=TARGET)
    s = device_asm(f)
    for ins in ("v_exp_f32", "v_log_f32", "v_rcp_f32", "v_rsq_f32"):
        assert ins in s, ins
    dev = tvm_tirx.rocm(0)
    x = np.random.uniform(0.1, 8, 64).astype("float32")
    o = tvm_tirx.runtime.tensor(np.zeros(4 * 64, "float32"), dev)
    f(tvm_tirx.runtime.tensor(x, dev), o)
    out = o.numpy().reshape(4, 64)
    np.testing.assert_allclose(out[0], np.exp2(x - 4), rtol=1e-6)
    np.testing.assert_allclose(out[1], np.log2(x), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out[2], 1 / x, rtol=1e-6)
    np.testing.assert_allclose(out[3], 1 / np.sqrt(x), rtol=1e-6)
