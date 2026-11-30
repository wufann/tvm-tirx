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
import pytest

import tvm_tirx
import tvm_tirx.script
import tvm_tirx.testing
from tvm_tirx.script import ir as I
from tvm_tirx.script import tirx as T
from tvm_tirx.target import Target
from tvm_tirx.tirx.transform.transform import BindTarget

# pylint: disable=no-member,invalid-name,unused-variable


def get_before(dtype: str):
    @tvm_tirx.script.ir_module
    class Before:
        @T.function
        def main(Aptr: T.handle(dtype), Bptr: T.handle(dtype), Dptr: T.handle(dtype)):
            T.func_attr({"global_symbol": "main"})
            A = T.decl_tensor(Aptr, ty_args=[T.Tensor((100,), dtype, data=Aptr)])
            B = T.decl_tensor(Bptr, ty_args=[T.Tensor((100,), dtype, data=Bptr)])
            D = T.decl_tensor(Dptr, ty_args=[T.Tensor((100,), dtype, data=Dptr)])
            C = T.alloc_tensor(ty_args=[T.Tensor((100,), dtype)])
            for i in T.grid(100):
                C[i] = A[i] + B[i]
                D[i] = T.exp(C[i])

    return Before


def promote_f8(f8_dtype: str, promote_dtype: str, v):
    return promote_uint8(f8_dtype, promote_dtype, T.reinterpret(v, ty="uint8"))


def cast_to_f8(f8_dtype: str, promote_dtype: str, v):
    return T.reinterpret(cast_to_uint8(f8_dtype, promote_dtype, v), ty=f8_dtype)


def get_after_compute_legalize(dtype: str, promote_dtype: str):
    @tvm_tirx.script.ir_module
    class After:
        @T.function
        def main(Aptr: T.handle(dtype), Bptr: T.handle(dtype), Dptr: T.handle(dtype)):
            T.func_attr({"global_symbol": "main"})
            A = T.decl_tensor(Aptr, ty_args=[T.Tensor((100,), dtype, data=Aptr)])
            B = T.decl_tensor(Bptr, ty_args=[T.Tensor((100,), dtype, data=Bptr)])
            D = T.decl_tensor(Dptr, ty_args=[T.Tensor((100,), dtype, data=Dptr)])
            C = T.alloc_tensor(ty_args=[T.Tensor((100,), promote_dtype)])
            for i in T.grid(100):
                C[i] = promote_f8(dtype, promote_dtype, A[i]) + promote_f8(
                    dtype, promote_dtype, B[i]
                )
                D[i] = cast_to_f8(dtype, promote_dtype, T.exp(C[i]))

    return After


def promote_uint8(f8_dtype: str, promote_dtype: str, v):
    if f8_dtype == "float8_e4m3fn":
        if promote_dtype == "float16":
            mantissa = T.bitwise_and(
                T.shift_left(T.Cast("uint16", v), T.uint16(7)), T.uint16(0x3FF)
            )
            exponent = T.shift_left(
                T.Cast(
                    "uint16",
                    T.shift_right(T.shift_left(v, T.uint8(1)), T.uint8(4)) + T.uint8(8),
                ),
                T.uint16(10),
            )
            sign = T.shift_left(T.Cast("uint16", T.shift_right(v, T.uint8(7))), T.uint16(15))
            normal = T.bitwise_or(T.bitwise_or(mantissa, exponent), sign)
            return T.reinterpret(widen_special(f8_dtype, "float16", v, normal, sign), ty="float16")
        else:  # promote_dtype == "float32"
            mantissa = T.bitwise_and(
                T.shift_left(T.Cast("uint32", v), T.uint32(20)), T.uint32(0x7FFFFF)
            )
            exponent = T.shift_left(
                T.Cast(
                    "uint32",
                    T.shift_right(T.shift_left(v, T.uint8(1)), T.uint8(4)) + T.uint8(120),
                ),
                T.uint32(23),
            )
            sign = T.shift_left(T.Cast("uint32", T.shift_right(v, T.uint8(7))), T.uint32(31))
            normal = T.bitwise_or(T.bitwise_or(mantissa, exponent), sign)
            return T.reinterpret(widen_special(f8_dtype, "float32", v, normal, sign), ty="float32")
    else:  # f8_dtype == "float8_e5m2"
        if promote_dtype == "float16":
            return T.reinterpret(T.shift_left(T.Cast("uint16", v), T.uint16(8)), ty="float16")
        else:  # promote_dtype == "float32"
            mantissa = T.bitwise_and(
                T.shift_left(T.Cast("uint32", v), T.uint32(21)), T.uint32(0x7FFFFF)
            )
            exponent = T.shift_left(
                T.Cast(
                    "uint32",
                    T.shift_right(T.shift_left(v, T.uint8(1)), T.uint8(3)) + T.uint8(112),
                ),
                T.uint32(23),
            )
            sign = T.shift_left(T.Cast("uint32", T.shift_right(v, T.uint8(7))), T.uint32(31))
            normal = T.bitwise_or(T.bitwise_or(mantissa, exponent), sign)
            return T.reinterpret(widen_special(f8_dtype, "float32", v, normal, sign), ty="float32")


# (exponent bits, mantissa bits, bias, all-ones exponent is inf / NaN)
FORMATS = {
    "float8_e4m3fn": (4, 3, 7, False),
    "float8_e5m2": (5, 2, 15, True),
    "float16": (5, 10, 15, True),
    "float32": (8, 23, 127, True),
}


def widen_special(f8_dtype: str, promote_dtype: str, v, normal, sign):
    """Zero / subnormal and NaN / infinity selection around a widening conversion's re-biasing."""
    e_s, m_s, bias_s, ieee = FORMATS[f8_dtype]
    e_t, m_t, bias_t, _ = FORMATS[promote_dtype]
    ut = {"float16": T.uint16, "float32": T.uint32}[promote_dtype]
    exponent = T.shift_right(T.shift_left(v, T.uint8(1)), T.uint8(m_s + 1))
    mantissa = T.bitwise_and(v, T.uint8((1 << m_s) - 1))
    subnormal = sign
    for k in range(m_s):
        fraction = T.shift_left(
            T.Cast(
                promote_dtype.replace("float", "uint"), T.bitwise_xor(mantissa, T.uint8(1 << k))
            ),
            ut(m_t - k),
        )
        bits = T.bitwise_or(
            T.bitwise_or(sign, ut((k + 1 - bias_s - m_s + bias_t) << m_t)), fraction
        )
        subnormal = T.if_then_else(
            T.EQ(T.shift_right(mantissa, T.uint8(k)), T.uint8(1)), bits, subnormal
        )
    ret = T.if_then_else(T.EQ(exponent, T.uint8(0)), subnormal, normal)
    all_ones_exponent = ut(((1 << e_t) - 1) << m_t)
    if ieee:
        special = T.bitwise_or(
            T.bitwise_or(sign, all_ones_exponent),
            T.shift_left(T.Cast(promote_dtype.replace("float", "uint"), mantissa), ut(m_t - m_s)),
        )
        return T.if_then_else(T.EQ(exponent, T.uint8((1 << e_s) - 1)), special, ret)
    quiet_nan = T.bitwise_or(T.bitwise_or(sign, all_ones_exponent), ut(1 << (m_t - 1)))
    mask = (1 << (e_s + m_s)) - 1
    return T.if_then_else(T.EQ(T.bitwise_and(v, T.uint8(mask)), T.uint8(mask)), quiet_nan, ret)


def narrow_subnormal(promote_dtype: str, f8_dtype: str, bits, sign):
    """Round-to-nearest-even fp8 subnormal (or zero) of a value below the smallest normal."""
    _, m_s, bias_s, _ = FORMATS[promote_dtype]
    _, m_t, bias_t, _ = FORMATS[f8_dtype]
    us = {"float16": T.uint16, "float32": T.uint32}[promote_dtype]
    exponent = T.shift_right(T.shift_left(bits, us(1)), us(m_s + 1))
    significand = T.bitwise_or(T.bitwise_and(bits, us((1 << m_s) - 1)), us(1 << m_s))
    shift = T.min(us(m_s - m_t + 1 + bias_s - bias_t) - exponent, us(m_s + 2))
    one = us(1)
    kept = T.shift_right(significand, shift)
    rest = T.bitwise_and(significand, T.shift_left(one, shift) - one)
    half = T.shift_left(one, shift - one)
    round_up = T.Or(rest > half, T.And(T.EQ(rest, half), T.EQ(T.bitwise_and(kept, one), one)))
    rounded = T.if_then_else(round_up, kept + one, kept)
    return T.bitwise_or(sign, T.Cast("uint8", rounded))


def cast_to_uint8(f8_dtype: str, promote_dtype: str, v):
    if f8_dtype == "float8_e4m3fn":
        if promote_dtype == "float16":
            uint16_v = src_bits = T.reinterpret(v, ty="uint16")
            rounding_bias = T.bitwise_and(
                T.shift_right(uint16_v, T.uint16(7)),
                T.uint16(1),
            ) + T.uint16(0x3F)
            uint16_v = uint16_v + rounding_bias
            mantissa = T.bitwise_and(
                T.Cast("uint8", T.shift_right(uint16_v, T.uint8(7))), T.uint8(0x7)
            )
            exponent_before_delta = T.shift_right(T.shift_left(uint16_v, T.uint16(1)), T.uint16(11))
            exponent = T.shift_left(
                T.Cast("uint8", exponent_before_delta - T.uint16(8)),
                T.uint8(3),
            )
            sign = T.shift_left(T.Cast("uint8", T.shift_right(uint16_v, T.uint16(15))), T.uint8(7))
            return T.if_then_else(
                exponent_before_delta <= T.uint16(8),
                narrow_subnormal("float16", f8_dtype, src_bits, sign),
                T.bitwise_or(T.bitwise_or(mantissa, exponent), sign),
            )
        else:  # promote_dtype == "float32"
            uint32_v = src_bits = T.reinterpret(v, ty="uint32")
            rounding_bias = T.bitwise_and(
                T.shift_right(uint32_v, T.uint32(20)), T.uint32(1)
            ) + T.uint32(0x7FFFF)
            uint32_v = uint32_v + rounding_bias
            mantissa = T.bitwise_and(
                T.Cast("uint8", T.shift_right(uint32_v, T.uint8(20))), T.uint8(0x7)
            )
            exponent_before_delta = T.shift_right(T.shift_left(uint32_v, T.uint32(1)), T.uint32(24))
            exponent = T.shift_left(
                T.Cast("uint8", exponent_before_delta - T.uint32(120)), T.uint8(3)
            )
            sign = T.shift_left(T.Cast("uint8", T.shift_right(uint32_v, T.uint32(31))), T.uint8(7))
            return T.if_then_else(
                exponent_before_delta <= T.uint32(120),
                narrow_subnormal("float32", f8_dtype, src_bits, sign),
                T.bitwise_or(T.bitwise_or(mantissa, exponent), sign),
            )
    else:  # f8_dtype == "float8_e5m2"
        if promote_dtype == "float16":
            uint16_v = T.reinterpret(v, ty="uint16")
            rounding_bias = T.bitwise_and(
                T.shift_right(uint16_v, T.uint16(8)), T.uint16(1)
            ) + T.uint16(0x7F)
            uint16_v = uint16_v + rounding_bias
            return T.Cast("uint8", T.shift_right(uint16_v, T.uint16(8)))
        else:  # promote_dtype == "float32"
            uint32_v = src_bits = T.reinterpret(v, ty="uint32")
            rounding_bias = T.bitwise_and(
                T.shift_right(uint32_v, T.uint32(21)), T.uint32(1)
            ) + T.uint32(0xFFFFF)
            uint32_v = uint32_v + rounding_bias
            mantissa = T.bitwise_and(
                T.Cast("uint8", T.shift_right(uint32_v, T.uint8(21))), T.uint8(0x3)
            )
            exponent_before_delta = T.shift_right(T.shift_left(uint32_v, T.uint32(1)), T.uint32(24))
            exponent = T.shift_left(
                T.Cast("uint8", exponent_before_delta - T.uint32(112)), T.uint8(2)
            )
            sign = T.shift_left(T.Cast("uint8", T.shift_right(uint32_v, T.uint32(31))), T.uint8(7))
            return T.if_then_else(
                exponent_before_delta <= T.uint32(112),
                narrow_subnormal("float32", f8_dtype, src_bits, sign),
                T.bitwise_or(T.bitwise_or(mantissa, exponent), sign),
            )


def get_after_storage_legalize(dtype: str, promote_dtype: str):
    @tvm_tirx.script.ir_module
    class After:
        @T.function
        def main(Aptr: T.handle("uint8"), Bptr: T.handle("uint8"), Dptr: T.handle("uint8")):
            T.func_attr({"global_symbol": "main"})
            A = T.decl_tensor(Aptr, ty_args=[T.Tensor((100,), "uint8", data=Aptr)])
            B = T.decl_tensor(Bptr, ty_args=[T.Tensor((100,), "uint8", data=Bptr)])
            D = T.decl_tensor(Dptr, ty_args=[T.Tensor((100,), "uint8", data=Dptr)])
            C = T.alloc_tensor(ty_args=[T.Tensor((100,), promote_dtype)])
            for i in T.grid(100):
                C[i] = promote_uint8(dtype, promote_dtype, A[i]) + promote_uint8(
                    dtype, promote_dtype, B[i]
                )
                D[i] = cast_to_uint8(dtype, promote_dtype, T.exp(C[i]))

    return After


@pytest.fixture(params=["float8_e4m3fn", "float8_e5m2"], scope="session")
def dtype(request):
    return request.param


@pytest.fixture(params=["float16", "float32"], scope="session")
def promote_dtype(request):
    return request.param


def test_fp8_compute_legalize(dtype, promote_dtype):
    target = Target("nvidia/nvidia-a100")
    before = BindTarget(target)(get_before(dtype))
    expected = BindTarget(target)(get_after_compute_legalize(dtype, promote_dtype))
    # run the transform twice to ensure we can afford to deal
    # with this repeative optimizations
    after = tvm_tirx.tirx.transform.FP8ComputeLegalize(promote_dtype)(before)
    after = tvm_tirx.tirx.transform.FP8ComputeLegalize(promote_dtype)(after)
    tvm_tirx.ir.assert_structural_equal(after, expected)


def test_fp8_compute_legalize_preserves_opaque_tensor_access(dtype, promote_dtype):
    @T.function
    def before():
        tensor = T.alloc_tensor(ty_args=[T.Tensor((16,), dtype)])
        T.evaluate(T.call_extern("consume", tensor.data, ty="void"))

    input_func = before

    @I.ir_module(check_well_formed=False)
    class InputModule:
        main = input_func

    before_mod = InputModule
    after = tvm_tirx.tirx.transform.FP8ComputeLegalize(promote_dtype)(before_mod)
    tvm_tirx.ir.assert_structural_equal(after, before_mod)


def test_fp8_storage_legalize(dtype, promote_dtype):
    target = Target("nvidia/nvidia-a100")
    before = BindTarget(target)(get_after_compute_legalize(dtype, promote_dtype))
    after = tvm_tirx.tirx.transform.FP8StorageLegalize()(before)
    expected = BindTarget(target)(get_after_storage_legalize(dtype, promote_dtype))
    tvm_tirx.ir.assert_structural_equal(after, expected)


@pytest.mark.parametrize("promote_dtype", ["float16", "float32"])
def test_fp8_widening_is_exact(dtype, promote_dtype):
    """The software conversion matches ml_dtypes on all 256 codes (zero, subnormals, NaN, inf)."""
    ml_dtypes = pytest.importorskip("ml_dtypes")
    import numpy as np

    @T.function
    def func(A: T.Tensor((256,), "uint8"), B: T.Tensor((256,), promote_dtype)):
        for i in T.grid(256):
            B[i] = T.Cast(promote_dtype, T.reinterpret(A[i], ty=dtype))

    f = tvm_tirx.compile(func, target="llvm")
    codes = np.arange(256, dtype=np.uint8)
    out = tvm_tirx.runtime.tensor(np.zeros(256, promote_dtype))
    f(tvm_tirx.runtime.tensor(codes), out)
    got = out.numpy()
    expected = codes.view(getattr(ml_dtypes, dtype)).astype(promote_dtype)
    nan = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(got), nan)
    uint = {"float16": np.uint16, "float32": np.uint32}[promote_dtype]
    np.testing.assert_array_equal(got[~nan].view(uint), expected[~nan].view(uint))


@pytest.mark.parametrize("promote_dtype", ["float16", "float32"])
def test_fp8_narrowing_rounds_subnormals(dtype, promote_dtype):
    """The software conversion to fp8 matches ml_dtypes across the subnormal and normal range."""
    ml_dtypes = pytest.importorskip("ml_dtypes")
    import numpy as np

    n = 4096

    @T.function
    def func(A: T.Tensor((n,), promote_dtype), B: T.Tensor((n,), dtype)):
        for i in T.grid(n):
            B[i] = A[i]

    f = tvm_tirx.compile(func, target="llvm")
    fp8 = getattr(ml_dtypes, dtype)
    rng = np.random.default_rng(0)
    smallest = float(ml_dtypes.finfo(fp8).smallest_subnormal)
    largest = min(float(ml_dtypes.finfo(fp8).max), float(np.finfo(promote_dtype).max))
    x = np.exp2(rng.uniform(np.log2(smallest) - 2, np.log2(largest), n))
    x = (x * rng.choice([-1.0, 1.0], n)).astype(promote_dtype)
    x[:2] = [0.0, -0.0]
    out = tvm_tirx.runtime.tensor(np.zeros(n, np.uint8).view(fp8))
    f(tvm_tirx.runtime.tensor(x), out)
    np.testing.assert_array_equal(out.numpy().view(np.uint8), x.astype(fp8).view(np.uint8))


if __name__ == "__main__":
    tvm_tirx.testing.main()
