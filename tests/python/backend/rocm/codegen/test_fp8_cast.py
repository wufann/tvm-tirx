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
"""fp8 <-> f32 casts on gfx950: hardware v_cvt_*_fp8 / *_bf8, exact against ml_dtypes."""

import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env

ml_dtypes = pytest.importorskip("ml_dtypes")

TARGET = {"kind": "rocm", "mcpu": "gfx950"}
requires_gfx950 = pytest.mark.skipif(
    not env.has_rocm() or tvm_tirx.rocm(0).compute_version != "9.5",
    reason="need a gfx950 GPU",
)
# fp8 dtype -> instruction suffix
FORMATS = {"float8_e4m3fn": "fp8", "float8_e5m2": "bf8"}


def device_asm(compiled):
    return compiled.mod.imports[0].inspect_source("asm")


def to_float32(dtype, codes):
    return codes.view(getattr(ml_dtypes, dtype)).astype(np.float32)


def assert_same_float(got, expected):
    nan = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(got), nan)
    np.testing.assert_array_equal(got[~nan].view(np.uint32), expected[~nan].view(np.uint32))


def cast_kernel(n, src, dst, lanes):
    """B = cast(A), one `lanes`-wide vector per thread, 64-thread workgroups."""
    blocks = n // lanes // 64
    if lanes == 1:

        @T.function
        def func(A: T.Tensor((n,), src), B: T.Tensor((n,), dst)):
            with T.launch_thread("blockIdx.x", blocks) as bx:
                with T.launch_thread("threadIdx.x", 64) as tx:
                    B[bx * 64 + tx] = T.Cast(dst, A[bx * 64 + tx])

        return func

    @T.function
    def vector_func(A: T.Tensor((n,), src), B: T.Tensor((n,), dst)):
        with T.launch_thread("blockIdx.x", blocks) as bx:
            with T.launch_thread("threadIdx.x", 64) as tx:
                B[T.Ramp((bx * 64 + tx) * lanes, 1, lanes)] = T.Cast(
                    f"{dst}x{lanes}", A[T.Ramp((bx * 64 + tx) * lanes, 1, lanes)]
                )

    return vector_func


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("dtype", list(FORMATS))
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_fp8_to_f32(dtype, lanes):
    """All 256 codes, including zero, subnormals and NaN."""
    f = tvm_tirx.compile(cast_kernel(256, dtype, "float32", lanes), target=TARGET)
    asm = device_asm(f)
    insn = f"v_cvt_f32_{FORMATS[dtype]}" if lanes == 1 else f"v_cvt_pk_f32_{FORMATS[dtype]}"
    assert insn in asm
    codes = np.arange(256, dtype=np.uint8)
    dev = tvm_tirx.rocm(0)
    out = tvm_tirx.runtime.tensor(np.zeros(256, "float32"), dev)
    f(tvm_tirx.runtime.tensor(codes.view(getattr(ml_dtypes, dtype)), dev), out)
    assert_same_float(out.numpy(), to_float32(dtype, codes))


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("dtype", list(FORMATS))
@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
def test_f32_to_fp8(dtype, lanes):
    """Round to nearest even over the finite range, subnormals included."""
    n = 4096
    f = tvm_tirx.compile(cast_kernel(n, "float32", dtype, lanes), target=TARGET)
    assert f"v_cvt_pk_{FORMATS[dtype]}_f32" in device_asm(f)
    finite_max = float(ml_dtypes.finfo(getattr(ml_dtypes, dtype)).max)
    rng = np.random.default_rng(0)
    # Magnitudes from deep in the subnormal range up to the largest finite value.
    x = np.exp2(rng.uniform(-20, np.log2(finite_max), n)) * rng.choice([-1.0, 1.0], n)
    x[:4] = [0.0, -0.0, finite_max, -finite_max]
    x = x.astype(np.float32)
    dev = tvm_tirx.rocm(0)
    out = tvm_tirx.runtime.tensor(np.zeros(n, np.uint8).view(getattr(ml_dtypes, dtype)), dev)
    f(tvm_tirx.runtime.tensor(x, dev), out)
    got = out.numpy().view(np.uint8)
    expected = x.astype(getattr(ml_dtypes, dtype)).view(np.uint8)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("dtype", list(FORMATS))
def test_fp8_dialect_load_cast(dtype):
    """The low-level path: one 8-byte load of fp8 codes, a vector cast, a 32-byte store."""

    @T.function
    def func(A: T.Tensor((512,), dtype), B: T.Tensor((512,), "float32")):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                v = T.alloc_tensor(ty_args=[T.Tensor((8,), "float32", scope="local")])
                v[T.Ramp(0, 1, 8)] = T.Cast(
                    "float32x8", T.amdgcn.load(T.address_of(A[lane * 8]), f"{dtype}x8")
                )
                T.amdgcn.store(T.address_of(B[lane * 8]), v[T.Ramp(0, 1, 4)])
                T.amdgcn.store(T.address_of(B[lane * 8 + 4]), v[T.Ramp(4, 1, 4)])

    f = tvm_tirx.compile(func, target=TARGET)
    asm = device_asm(f)
    assert "global_load_dwordx2" in asm and f"v_cvt_pk_f32_{FORMATS[dtype]}" in asm
    codes = np.arange(512, dtype=np.uint32).astype(np.uint8)
    dev = tvm_tirx.rocm(0)
    out = tvm_tirx.runtime.tensor(np.zeros(512, "float32"), dev)
    f(tvm_tirx.runtime.tensor(codes.view(getattr(ml_dtypes, dtype)), dev), out)
    assert_same_float(out.numpy(), to_float32(dtype, codes))


@pytest.mark.gpu
@requires_gfx950
@pytest.mark.parametrize("dtype", list(FORMATS))
def test_fp8_cast_feeds_bit_consumers(dtype):
    """A cast to fp8 whose bytes go to a reinterpret or an explicit store (e.g. packing an
    MFMA operand) keeps its fp8 bytes instead of the legalizer's f32 compute value."""

    @T.function
    def func(
        A: T.Tensor((256,), "float32"), B: T.Tensor((64,), "int32"), C: T.Tensor((256,), dtype)
    ):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as lane:
                v = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="local")])
                v[T.Ramp(0, 1, 4)] = T.amdgcn.load(T.address_of(A[lane * 4]), "float32x4")
                codes = T.Cast(f"{dtype}x4", v[T.Ramp(0, 1, 4)])
                T.amdgcn.store(T.address_of(B[lane]), T.reinterpret(codes, ty="int32"))
                T.amdgcn.store(T.address_of(C[lane * 4]), codes)

    f = tvm_tirx.compile(func, target=TARGET)
    fp8 = getattr(ml_dtypes, dtype)
    x = np.random.default_rng(2).standard_normal(256).astype(np.float32)
    dev = tvm_tirx.rocm(0)
    b = tvm_tirx.runtime.tensor(np.zeros(64, np.int32), dev)
    c = tvm_tirx.runtime.tensor(np.zeros(256, np.uint8).view(fp8), dev)
    f(tvm_tirx.runtime.tensor(x, dev), b, c)
    expected = x.astype(fp8).view(np.uint8)
    np.testing.assert_array_equal(b.numpy().view(np.uint8), expected)
    np.testing.assert_array_equal(c.numpy().view(np.uint8), expected)


@pytest.mark.gpu
@requires_gfx950
def test_fp8_arithmetic_is_promoted():
    """fp8 arithmetic still goes through f32 (FP8ComputeLegalize) with native casts."""
    dtype = "float8_e4m3fn"

    @T.function
    def func(A: T.Tensor((64,), dtype), B: T.Tensor((64,), dtype), C: T.Tensor((64,), dtype)):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 64) as tx:
                C[tx] = A[tx] * B[tx]

    f = tvm_tirx.compile(func, target=TARGET)
    rng = np.random.default_rng(1)
    fp8 = getattr(ml_dtypes, dtype)
    a = rng.uniform(-2, 2, 64).astype(fp8)
    b = rng.uniform(-2, 2, 64).astype(fp8)
    dev = tvm_tirx.rocm(0)
    c = tvm_tirx.runtime.tensor(np.zeros(64, np.uint8).view(fp8), dev)
    f(tvm_tirx.runtime.tensor(a, dev), tvm_tirx.runtime.tensor(b, dev), c)
    expected = (a.astype(np.float32) * b.astype(np.float32)).astype(fp8)
    np.testing.assert_array_equal(c.numpy().view(np.uint8), expected.view(np.uint8))


if __name__ == "__main__":
    tvm_tirx.testing.main()
