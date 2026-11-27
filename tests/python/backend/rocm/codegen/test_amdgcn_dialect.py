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
    def func(A: T.Tensor((m * k,), "int16"), Bt: T.Tensor((m * k,), "int16"), C: T.Tensor((m * m,), "float32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as l:
                acc = T.alloc_tensor(ty_args=[T.Tensor((nacc,), "float32", scope="local")])
                acc[T.Ramp(0, 1, nacc)] = T.amdgcn.mfma(
                    shape, "bf16",
                    A[T.Ramp((l % m) * k + (l // m) * 8, 1, 8)],
                    Bt[T.Ramp((l % m) * k + (l // m) * 8, 1, 8)],
                    T.Broadcast(T.float32(0), nacc),
                )
                for i in range(nacc):
                    C[((i // 4) * 4 * kseg + (l // m) * 4 + i % 4) * m + l % m] = acc[i]

    f = tvm_tirx.compile(func, target=TARGET)
    assert f"v_mfma_f32_{shape}_bf16" in device_asm(f)
    a, a_bits = bf16_bits(np.random.uniform(-1, 1, (m, k)))
    b, b_bits = bf16_bits(np.random.uniform(-1, 1, (m, k)))
    dev = tvm_tirx.rocm(0)
    c = tvm_tirx.runtime.tensor(np.zeros(m * m, "float32"), dev)
    f(tvm_tirx.runtime.tensor(a_bits.reshape(-1), dev), tvm_tirx.runtime.tensor(b_bits.reshape(-1), dev), c)
    np.testing.assert_allclose(c.numpy().reshape(m, m), a @ b.T, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@requires_gfx950
def test_global_load_lds_dwordx4():
    @T.function
    def func(A: T.Tensor((512,), "int16"), B: T.Tensor((512,), "int16")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as l:
                S = T.alloc_tensor(ty_args=[T.Tensor((512,), "int16", scope="shared")])
                T.amdgcn.global_load_lds(T.address_of(A[l * 8]), T.address_of(S[0]), 16)
                T.amdgcn.s_waitcnt(vmcnt=0)
                for i in range(8):
                    B[l * 8 + i] = S[l * 8 + i]

    f = tvm_tirx.compile(func, target=TARGET)
    assert "global_load_lds_dwordx4" in device_asm(f)
    dev = tvm_tirx.rocm(0)
    a_np = np.random.randint(-32768, 32767, 512).astype("int16")
    b = tvm_tirx.runtime.tensor(np.zeros(512, "int16"), dev)
    f(tvm_tirx.runtime.tensor(a_np, dev), b)
    np.testing.assert_array_equal(b.numpy(), a_np)


@pytest.mark.gpu
@requires_gfx950
def test_inline_asm_cvt_pk_bf16():
    @T.function
    def func(A: T.Tensor((128,), "float32"), B: T.Tensor((64,), "int32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as l:
                B[l] = T.amdgcn.cvt_pk_bf16_f32(A[2 * l], A[2 * l + 1])

    f = tvm_tirx.compile(func, target=TARGET)
    assert "v_cvt_pk_bf16_f32" in device_asm(f)
    a_np = np.random.uniform(-100, 100, 128).astype("float32")
    dev = tvm_tirx.rocm(0)
    b = tvm_tirx.runtime.tensor(np.zeros(64, "int32"), dev)
    f(tvm_tirx.runtime.tensor(a_np, dev), b)
    _, bits = bf16_bits(a_np)
    np.testing.assert_array_equal(b.numpy().view(np.int16), bits)


def test_inline_asm_bad_constraint():
    @T.function
    def func(B: T.Tensor((64,), "int32")):
        with T.launch_thread("threadIdx.x", 64) as l:
            B[l] = T.call_llvm_inline_asm("v_mov_b32 $0, $1", "=v", l, ty="int32")

    with pytest.raises(Exception, match="inline asm"):
        tvm_tirx.compile(func, target=TARGET)


def test_schedule_hints_in_isa():
    """setprio / sched_group_barrier are honored: loads and MFMAs come out interleaved."""
    kt_n, k = 8, 256

    @T.function
    def func(A: T.Tensor((16 * k,), "int16"), Bt: T.Tensor((16 * k,), "int16"), C: T.Tensor((256,), "float32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as l:
                acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                for i in range(4):
                    acc[i] = T.float32(0)
                T.amdgcn.s_setprio(1)
                for kt in T.unroll(kt_n):
                    acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma(
                        "16x16x32", "bf16",
                        A[T.Ramp((l % 16) * k + kt * 32 + (l // 16) * 8, 1, 8)],
                        Bt[T.Ramp((l % 16) * k + kt * 32 + (l // 16) * 8, 1, 8)],
                        acc[T.Ramp(0, 1, 4)],
                    )
                for kt in T.unroll(kt_n):
                    T.amdgcn.sched_group_barrier(SG.VMEM_READ, 2, 0)
                    T.amdgcn.sched_group_barrier(SG.MFMA, 1, 0)
                T.amdgcn.s_setprio(0)
                for i in range(4):
                    C[((l // 16) * 4 + i) * 16 + l % 16] = acc[i]

    s = device_asm(tvm_tirx.compile(func, target=TARGET))
    ops = [l.split()[0] for l in s.splitlines() if re.match(r"\s+(global_load|v_mfma|s_setprio)", l)]
    seq = "".join({"global_load_dwordx4": "L", "s_setprio": "P"}.get(o, "M") for o in ops)
    assert seq.count("M") == kt_n and seq.startswith("P") and seq.endswith("P")
    assert "LLMLLM" in seq, seq


def _mfma_acc_kernel(fn_attrs):
    @T.function
    def func(A: T.Tensor((512,), "int16"), Bt: T.Tensor((512,), "int16"), C: T.Tensor((256,), "float32")):
        T.func_attr(fn_attrs)
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as l:
                acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma(
                    "16x16x32", "bf16",
                    A[T.Ramp((l % 16) * 32 + (l // 16) * 8, 1, 8)],
                    Bt[T.Ramp((l % 16) * 32 + (l // 16) * 8, 1, 8)],
                    T.Broadcast(T.float32(0), 4),
                )
                for i in range(4):
                    C[((l // 16) * 4 + i) * 16 + l % 16] = acc[i]

    return func


def test_llvm_options_force_agpr_mfma_form():
    """target llvm-options + rocm.llvm_fn_attrs select the AGPR form of MFMA, scoped to one build."""
    agpr_func = _mfma_acc_kernel({"rocm.llvm_fn_attrs": {"amdgpu-agpr-alloc": "256"}})
    target = {**TARGET, "llvm-options": ["amdgpu-mfma-vgpr-form=0"]}
    s = device_asm(tvm_tirx.compile(agpr_func, target=target))
    assert re.search(r"v_mfma_f32_16x16x32_bf16 a\[", s), "expected an AGPR accumulator"
    assert '"amdgpu-agpr-alloc"="256"' in tvm_tirx.compile(agpr_func, target=target).mod.imports[0].inspect_source("hip")
    # the option is reset after the build: the default heuristics pick the VGPR form again
    s = device_asm(tvm_tirx.compile(_mfma_acc_kernel({}), target=TARGET))
    assert re.search(r"v_mfma_f32_16x16x32_bf16 v\[", s)


def test_llvm_options_unknown_rejected():
    with pytest.raises(Exception, match="Unknown LLVM option"):
        tvm_tirx.compile(_mfma_acc_kernel({}), target={**TARGET, "llvm-options": ["no-such-option=1"]})


@pytest.mark.gpu
@requires_gfx950
def test_buffer_load_lds_dwordx4():
    """buffer_load ... lds: loop-invariant voffset + uniform soffset; zero for out-of-range."""

    @T.function
    def func(A: T.Tensor((1024,), "int16"), B: T.Tensor((1024,), "int16")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as l:
                S = T.alloc_tensor(ty_args=[T.Tensor((1024,), "int16", scope="shared")])
                for j in range(2):
                    # 2 x 1 KB rows of 64 lanes x 16 B; soffset moves to the second half of A,
                    # whose resource covers only 1.5 KB -> the last 512 B read as zero
                    T.amdgcn.buffer_load_lds(T.address_of(A[0]), 1536, T.address_of(S[j * 512]),
                                             l * 16, j * 1024)
                T.amdgcn.s_waitcnt(vmcnt=0)
                for i in range(16):
                    B[l * 16 + i] = S[l * 16 + i]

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
    def func(A: T.Tensor((256,), "int32"), B: T.Tensor((256,), "int32"), SA: T.Tensor((64,), "uint8"),
             SB: T.Tensor((64,), "uint8"), C: T.Tensor((256,), "float32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as l:
                acc = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                # row l%16: 64 bytes = 16 int32; lane's 32 fp4 = 16 bytes = 4 int32 at (l//16)*4
                if inplace:
                    for i in range(4):
                        acc[i] = T.float32(0)
                    acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma_scale_acc(
                        "16x16x128",
                        A[T.Ramp((l % 16) * 16 + (l // 16) * 4, 1, 4)],
                        B[T.Ramp((l % 16) * 16 + (l // 16) * 4, 1, 4)],
                        acc[T.Ramp(0, 1, 4)],
                        T.shift_left(T.Cast("int32", SA[(l % 16) * 4 + l // 16]), 8),
                        T.shift_left(T.Cast("int32", SB[(l % 16) * 4 + l // 16]), 8),
                        opsel_a=1, opsel_b=1, wait=True,
                    )
                else:
                    acc[T.Ramp(0, 1, 4)] = T.amdgcn.mfma_scale(
                        "16x16x128",
                        A[T.Ramp((l % 16) * 16 + (l // 16) * 4, 1, 4)],
                        B[T.Ramp((l % 16) * 16 + (l // 16) * 4, 1, 4)],
                        T.Broadcast(T.float32(0), 4),
                        T.Cast("int32", SA[(l % 16) * 4 + l // 16]),
                        T.Cast("int32", SB[(l % 16) * 4 + l // 16]),
                    )
                for i in range(4):
                    C[((l // 16) * 4 + i) * 16 + l % 16] = acc[i]

    f = tvm_tirx.compile(func, target=TARGET)
    assert "v_mfma_scale_f32_16x16x128_f8f6f4" in device_asm(f)
    if inplace:
        assert re.search(r"v_mfma_scale_f32_16x16x128_f8f6f4 (a\[\d+:\d+\]), .*, \1, .*op_sel:\[1,1,0\]", device_asm(f))
    dev = tvm_tirx.rocm(0)
    c = tvm_tirx.runtime.tensor(np.zeros(256, "float32"), dev)
    f(tvm_tirx.runtime.tensor(pack(a_codes).view(np.int32).reshape(-1), dev),
      tvm_tirx.runtime.tensor(pack(b_codes).view(np.int32).reshape(-1), dev),
      tvm_tirx.runtime.tensor(a_scale.reshape(-1), dev), tvm_tirx.runtime.tensor(b_scale.reshape(-1), dev), c)
    ref = deq(a_codes, a_scale) @ deq(b_codes, b_scale).T
    np.testing.assert_allclose(c.numpy().reshape(16, 16), ref, rtol=1e-5, atol=1e-5 * np.abs(ref).max())
