/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file dtype_conversion.cc
 * \brief Header file of data type conversion routines.
 */
#include "dtype_conversion.h"

#include <tvm/tirx/op/memory.h>

namespace tvm {
namespace tirx {
using namespace tvm::prim;

PrimExpr ReinterpretAsUInt(PrimExpr value) {
  return tirx::reinterpret(GetStorageUIntDType(value.ty()), value);
}

PrimType GetStorageUIntDType(PrimType dtype) {
  if (dtype.IsScalableVector()) {
    return PrimType::ScalableVector(DLDataTypeCode::kDLUInt, dtype.bits(), dtype.VScaleFactor());
  }
  return PrimType::UInt(dtype.bits(), dtype.lanes());
}

namespace {

/*!
 * \brief Zero, subnormal and NaN / infinity inputs of a conversion to a wider exponent.
 *
 * Re-biasing the exponent field is only right for normal numbers. A zero exponent field holds
 * zero or a subnormal, mantissa * 2^(1 - bias - mantissa_bits), which is normal in the target
 * and is normalized on its leading bit; an all-ones field (IEEE style) or an all-ones
 * exponent and mantissa (NaNStyle::kAllOnes, e.g. e4m3fn) is infinity or NaN.
 */
PrimExpr WidenSpecialValues(PrimExpr src_bits, PrimExpr normal, PrimExpr sign,
                            const FloatConfig& src_fp, const FloatConfig& tgt_fp, PrimType src_uint,
                            PrimType tgt_uint, int mantissa_delta) {
  PrimExpr exponent = (src_bits << 1) >> (src_fp.mantissa + 1);
  PrimExpr mantissa = src_bits & MakeConst(src_uint, (int64_t(1) << src_fp.mantissa) - 1);
  PrimExpr subnormal = sign;  // signed zero
  if (mantissa_delta >= 0) {
    for (int k = 0; k < src_fp.mantissa; ++k) {
      // Leading one at bit k: 2^(k + 1 - bias - mantissa_bits) * 1.(bits below k).
      int64_t tgt_exponent = k + 1 - src_fp.bias - src_fp.mantissa + tgt_fp.bias;
      TVM_FFI_ICHECK_GT(tgt_exponent, 0) << "subnormal input is not normal in the target";
      PrimExpr fraction = cast(mantissa ^ MakeConst(src_uint, int64_t(1) << k), tgt_uint)
                          << (tgt_fp.mantissa - k);
      PrimExpr bits = sign | MakeConst(tgt_uint, tgt_exponent << tgt_fp.mantissa) | fraction;
      subnormal = if_then_else((mantissa >> k) == MakeConst(src_uint, 1), bits, subnormal);
    }
  }
  PrimExpr ret = if_then_else(exponent == MakeConst(src_uint, 0), subnormal, normal);
  PrimExpr tgt_all_ones_exponent =
      MakeConst(tgt_uint, ((int64_t(1) << tgt_fp.exponent) - 1) << tgt_fp.mantissa);
  PrimExpr quiet_nan =
      sign | tgt_all_ones_exponent | MakeConst(tgt_uint, int64_t(1) << (tgt_fp.mantissa - 1));
  if (src_fp.nan_style == FloatConfig::NaNStyle::kIEEE) {
    PrimExpr special = mantissa_delta >= 0 ? sign | tgt_all_ones_exponent |
                                                 (cast(mantissa, tgt_uint) << mantissa_delta)
                                           : if_then_else(mantissa == MakeConst(src_uint, 0),
                                                          sign | tgt_all_ones_exponent, quiet_nan);
    ret = if_then_else(exponent == MakeConst(src_uint, (int64_t(1) << src_fp.exponent) - 1),
                       special, ret);
  } else if (src_fp.nan_style == FloatConfig::NaNStyle::kAllOnes) {
    int64_t magnitude_mask = (int64_t(1) << (src_fp.exponent + src_fp.mantissa)) - 1;
    ret = if_then_else(
        (src_bits & MakeConst(src_uint, magnitude_mask)) == MakeConst(src_uint, magnitude_mask),
        quiet_nan, ret);
  }
  return ret;
}

/*!
 * \brief The subnormal (or zero) a conversion to a narrower exponent produces for a value below
 *   the target's smallest normal, rounded to nearest even.
 *
 * value = 1.mantissa * 2^(exponent - bias) and the target's subnormal step is
 * 2^(1 - tgt_bias - tgt_mantissa_bits), so the target mantissa is the significand shifted right
 * by `shift` bits, rounded. A carry out of the mantissa yields the smallest normal encoding.
 */
PrimExpr NarrowToSubnormal(PrimExpr src_bits, PrimExpr sign, const FloatConfig& src_fp,
                           const FloatConfig& tgt_fp, PrimType src_uint, PrimType tgt_uint) {
  PrimExpr exponent = (src_bits << 1) >> (src_fp.mantissa + 1);
  PrimExpr significand = (src_bits & MakeConst(src_uint, (int64_t(1) << src_fp.mantissa) - 1)) |
                         MakeConst(src_uint, int64_t(1) << src_fp.mantissa);
  // Beyond mantissa + 2 bits the result is zero; the clamp keeps the shifts in range.
  PrimExpr shift =
      min(MakeConst(src_uint, src_fp.mantissa - tgt_fp.mantissa + 1 + src_fp.bias - tgt_fp.bias) -
              exponent,
          MakeConst(src_uint, src_fp.mantissa + 2));
  PrimExpr one = MakeConst(src_uint, 1);
  PrimExpr kept = significand >> shift;
  PrimExpr rest = significand & ((one << shift) - one);
  PrimExpr half = one << (shift - one);
  PrimExpr round_up = (rest > half) || ((rest == half) && ((kept & one) == one));
  PrimExpr rounded = if_then_else(round_up, kept + one, kept);
  return sign | cast(rounded, tgt_uint);
}

}  // namespace

PrimExpr DTypeConversion(PrimExpr src_value, PrimType tgt_dtype, RoundingMode round_mode) {
  PrimType src_dtype = src_value.ty();
  // Step 1: check dtype
  // The lanes of src dtype and target dtype must match.
  TVM_FFI_ICHECK_EQ(src_dtype->dtype.lanes, tgt_dtype->dtype.lanes)
      << "The lanes for data type for source value must matches the target datatype.";
  auto is_floating_point = [](PrimType dtype) {
    return dtype.MatchesCode(DLDataTypeCode::kDLFloat, DLDataTypeCode::kDLBfloat,
                             DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
                             DLDataTypeCode::kDLFloat8_e4m3b11fnuz,
                             DLDataTypeCode::kDLFloat8_e4m3fn, DLDataTypeCode::kDLFloat8_e4m3fnuz,
                             DLDataTypeCode::kDLFloat8_e5m2, DLDataTypeCode::kDLFloat8_e5m2fnuz,
                             DLDataTypeCode::kDLFloat8_e8m0fnu, DLDataTypeCode::kDLFloat6_e2m3fn,
                             DLDataTypeCode::kDLFloat6_e3m2fn, DLDataTypeCode::kDLFloat4_e2m1fn);
  };
  // Both source dtype and target dtype should be floating point.
  TVM_FFI_ICHECK(is_floating_point(src_dtype) && is_floating_point(tgt_dtype));
  FloatConfig src_fp = FloatConfig::FromDataType(src_dtype),
              tgt_fp = FloatConfig::FromDataType(tgt_dtype);
  int exponent_delta = tgt_fp.exponent - src_fp.exponent;
  int bias_delta = tgt_fp.bias - src_fp.bias;
  int mantissa_delta = tgt_fp.mantissa - src_fp.mantissa;
  PrimType src_uint = GetStorageUIntDType(src_dtype), tgt_uint = GetStorageUIntDType(tgt_dtype);
  PrimExpr src_uint_value = ReinterpretAsUInt(src_value);
  PrimExpr src_bits = src_uint_value;  // before rounding
  if (mantissa_delta < 0) {
    // use rounding
    TVM_FFI_ICHECK(round_mode == RoundingMode::kHalfToEven)
        << "Currently we only support HalfToEven rounding mode.";
    PrimExpr rounding_bias = ((src_uint_value >> (-mantissa_delta)) & 1) +
                             MakeConst(src_uint, (int64_t(1) << (-mantissa_delta - 1)) - 1);
    src_uint_value = src_uint_value + rounding_bias;
  }
  if (exponent_delta == 0) {
    // number of exponent bits exactly matches
    PrimExpr ret = src_uint_value;
    if (mantissa_delta >= 0) {
      ret = cast(ret, tgt_uint) << mantissa_delta;
    } else {  // mantissa_delta < 0
      ret = cast(ret >> (-mantissa_delta), tgt_uint);
    }
    if (bias_delta > 0) {
      ret = ret + (MakeConst(tgt_uint, bias_delta) << tgt_fp.mantissa);
    } else if (bias_delta < 0) {
      ret = ret - (MakeConst(tgt_uint, -bias_delta) << tgt_fp.mantissa);
    }
    return tirx::reinterpret(tgt_dtype, ret);
  } else {
    // number of exponent bits mismatch.
    PrimExpr ret_mantissa =
        (mantissa_delta >= 0 ? (cast(src_uint_value, tgt_uint) << mantissa_delta)
                             : (cast(src_uint_value >> (-mantissa_delta), tgt_uint))) &
        MakeConst(tgt_uint, (int64_t(1) << (tgt_fp.mantissa)) - 1);
    PrimExpr exponent_before_delta = ((src_uint_value << 1) >> (src_fp.mantissa + 1));
    PrimExpr ret_sign = cast((src_uint_value >> (src_fp.mantissa + src_fp.exponent)), tgt_uint)
                        << (tgt_fp.mantissa + tgt_fp.exponent);
    if (bias_delta >= 0) {
      PrimExpr ret_exponent =
          (bias_delta > 0) ? (cast(exponent_before_delta + bias_delta, tgt_uint) << tgt_fp.mantissa)
                           : (cast(exponent_before_delta, tgt_uint) << tgt_fp.mantissa);
      PrimExpr ret = ret_mantissa | ret_exponent | ret_sign;
      // A widening conversion into an IEEE-style format (e.g. fp8 -> f16 / f32). The UE8M0
      // scale format (no mantissa, no zero) keeps the plain re-biasing.
      if (src_fp.mantissa > 0 && tgt_fp.nan_style == FloatConfig::NaNStyle::kIEEE &&
          tgt_fp.exponent > src_fp.exponent) {
        ret = WidenSpecialValues(src_bits, ret, ret_sign, src_fp, tgt_fp, src_uint, tgt_uint,
                                 mantissa_delta);
      }
      return tirx::reinterpret(tgt_dtype, ret);
    } else {  // bias_delta < 0
      PrimExpr ret_exponent = cast(exponent_before_delta - (-bias_delta), tgt_uint)
                              << tgt_fp.mantissa;
      PrimExpr normal = ret_mantissa | ret_exponent | ret_sign;
      if (mantissa_delta < 0 && tgt_fp.mantissa > 0) {
        // Results below the target's smallest normal are its subnormals (or signed zero).
        PrimExpr subnormal =
            NarrowToSubnormal(src_bits, ret_sign, src_fp, tgt_fp, src_uint, tgt_uint);
        return tirx::reinterpret(
            tgt_dtype, if_then_else(exponent_before_delta <= (-bias_delta), subnormal, normal));
      }
      PrimExpr round_to_zero = exponent_before_delta < (-bias_delta);
      // MakeConst can handle both vector and scalar types.
      return tirx::reinterpret(tgt_dtype,
                               if_then_else(round_to_zero, MakeConst(tgt_uint, 0), normal));
    }
  }
}

}  // namespace tirx
}  // namespace tvm
