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
 * \file tvm/tirx/op/abi.h
 * \brief Abi operations for TIRx.
 */
#ifndef TVM_TIRX_OP_ABI_H_
#define TVM_TIRX_OP_ABI_H_

#include <tvm/ir/attrs.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>

namespace tvm {
namespace tirx {

/*!
 * \brief Call an external C function with argument and result types supplied by the caller.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_extern_op();

/*!
 * \brief Call a pure external C function with types supplied by the caller.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_pure_extern_op();

/*!
 * \brief Invoke an LLVM intrinsic.
 *
 * Arguments, in order:
 * - args[0]: intrin_id, The intrinsic identifier.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_llvm_intrin_op();

/*!
 * \brief Invoke a pure LLVM intrinsic.
 *
 * Arguments, in order:
 * - args[0]: intrin_id, The intrinsic identifier.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_llvm_pure_intrin_op();

/*!
 * \brief Invoke LLVM inline assembly (e.g. an AMDGCN instruction LLVM cannot be asked for).
 *
 * Arguments, in order:
 * - args[0]: asm, The assembly template ($0, $1, ... refer to the operands).
 * - args[1]: constraints, The LLVM constraint string (outputs first, e.g. "=v,v,v").
 * - args[2]: has_side_effects, Nonzero to keep the statement even if its result is unused.
 * - args[3...]: args, trailing PrimExpr operands.
 */
TVM_TIRX_DLL const Op& call_llvm_inline_asm_op();

/*!
 * \brief AMDGPU global->LDS buffer DMA (buffer_load_dword* ... lds), one per lane.
 *
 * Lowered to llvm.amdgcn.make.buffer.rsrc(base, 0, num_records, flags) +
 * llvm.amdgcn.raw.ptr.buffer.load.lds, so the per-lane address is a 32-bit voffset plus a
 * scalar soffset on a uniform buffer resource (no 64-bit VGPR address per load).
 *
 * Arguments, in order:
 * - args[0]: base, Global pointer the resource starts at (must be wave-uniform).
 * - args[1]: num_records, Size of the resource in bytes (out-of-range lanes read 0).
 * - args[2]: lds, LDS destination base (wave-uniform; lane i writes lds + offset + i * size).
 * - args[3]: size, Bytes per lane (1, 2, 4, 12 or 16).
 * - args[4]: voffset, Per-lane byte offset.
 * - args[5]: soffset, Uniform byte offset.
 * - args[6]: offset, Immediate byte offset.
 * - args[7]: aux, Cache policy bits.
 */
TVM_TIRX_DLL const Op& amdgcn_buffer_load_lds_op();

/*!
 * \brief AMDGPU load of the call's result type through a typed pointer.
 *
 * Lowered to one LLVM load in the pointer's address space (LDS -> ds_read_b*,
 * global -> global_load_dword*), aligned to the access size (at most 16 bytes).
 * LLVM still sees a memory access and inserts the waits its uses require.
 * - args[0]: ptr, Address to load from.
 * - args[1]: nontemporal, Non-zero marks the access nontemporal.
 * - args[2]: scope, -1 for a plain load, else an atomic load at syncscope wavefront /
 *   workgroup / agent / system (0..3; at most 8 bytes).
 * - args[3]: order, monotonic / acquire / release / acq_rel / seq_cst (0..4).
 */
TVM_TIRX_DLL const Op& amdgcn_load_op();

/*!
 * \brief AMDGPU store through a typed pointer (ds_write_b* / global_store_dword*).
 * - args[0]: ptr, Address to store to.
 * - args[1]: value, Value to store; its width is the access size.
 * - args[2]: nontemporal, Non-zero marks the access nontemporal.
 * - args[3]: scope, args[4]: order, as for amdgcn_load_op.
 */
TVM_TIRX_DLL const Op& amdgcn_store_op();

/*!
 * \brief Atomic read-modify-write (LLVM atomicrmw); returns the old value.
 * - args[0]: ptr, args[1]: value,
 * - args[2]: op, add / sub / and / or / xor / max / min / umax / umin / xchg / fadd / fmax /
 *   fmin (0..12),
 * - args[3]: scope (0..3), args[4]: order (0..4), as for amdgcn_load_op.
 */
TVM_TIRX_DLL const Op& amdgcn_atomic_op();

/*!
 * \brief Atomic compare-and-swap (LLVM cmpxchg); returns the old value.
 * - args[0]: ptr, args[1]: compare, args[2]: value, args[3]: scope, args[4]: order.
 */
TVM_TIRX_DLL const Op& amdgcn_atomic_cas_op();

/*!
 * \brief Memory fence (LLVM fence). args[0]: scope (0..3), args[1]: order (1..4).
 */
TVM_TIRX_DLL const Op& amdgcn_fence_op();

/*!
 * \brief buffer_load_dword* into VGPRs through a raw buffer resource over
 * [base, base + num_records); out-of-range lanes read zero.
 * - args[0]: base, args[1]: num_records, args[2]: voffset (per lane, bytes),
 *   args[3]: soffset (uniform, bytes), args[4]: aux (cache policy bits).
 */
TVM_TIRX_DLL const Op& amdgcn_buffer_load_op();

/*!
 * \brief buffer_store_dword* from VGPRs through a raw buffer resource over
 * [base, base + num_records); out-of-range lanes store nothing.
 * - args[0]: base, args[1]: num_records, args[2]: value, args[3]: voffset,
 *   args[4]: soffset, args[5]: aux.
 */
TVM_TIRX_DLL const Op& amdgcn_buffer_store_op();

/*!
 * \brief gfx950 v_permlane{16,32}_swap_b32: returns the new (vdst, vsrc) as a 2-vector.
 * - args[0]: a (vdst), args[1]: b (vsrc), args[2]: width (16 or 32),
 *   args[3]: fi, args[4]: bound_ctrl (constants).
 */
TVM_TIRX_DLL const Op& amdgcn_permlane_swap_op();

/*!
 * \brief Round two f32 to bf16 (RNE) and pack them into an int32, args[0] in bits 15:0.
 *   Lowered to LLVM fptrunc (v_cvt_pk_bf16_f32 on gfx950), so LLVM tracks its hazards.
 */
TVM_TIRX_DLL const Op& amdgcn_cvt_pk_bf16_f32_op();

/*!
 * \brief Invoke a pure GLSL450 SPIR-V intrinsic.
 *
 * Arguments, in order:
 * - args[0]: intrin_id, The intrinsic identifier.
 * - args[1...]: args, trailing PrimExpr operands.
 */
TVM_TIRX_DLL const Op& call_spirv_pure_glsl450_op();

enum TVMStructFieldKind : int {
  // DLTensor fields
  kDLTensorAddr,
  kDLTensorData,
  kDLTensorShape,
  kDLTensorStrides,
  kDLTensorNDim,
  kDLTensorTypeCode,
  kDLTensorTypeBits,
  kDLTensorTypeLanes,
  kDLTensorByteOffset,
  kDLTensorDeviceId,
  kDLTensorDeviceType,
  kDLTensorKindBound_,
  // TVMValue field
  kTVMValueContent,
  kTVMFFIAnyTypeIndex,
  kTVMFFIAnyZeroPadding,
  kTVMFFIAnyUnionValue,
  kTVMValueKindBound_,
  // Generic int64 array element access: ((int64_t*)buf)[index]
  kInt64ArrayElem,
};

/*!
 * \brief Read a runtime structure field.
 *
 * Arguments, in order:
 * - args[0]: arr, The array.
 * - args[1]: index, The index.
 * - args[2]: field, The field index.
 */
TVM_TIRX_DLL const Op& abi_field_get_op();

/*!
 * \brief Write a runtime structure field.
 *
 * Arguments, in order:
 * - args[0]: arr, The array.
 * - args[1]: index, The index.
 * - args[2]: field, The field index.
 * - args[3]: value, The value to use.
 */
TVM_TIRX_DLL const Op& abi_field_set_op();

/*!
 * \brief Raise the last runtime error.
 */
TVM_TIRX_DLL const Op& throw_last_error_op();

/*!
 * \brief Allocate stack storage for runtime values.
 *
 * Arguments, in order:
 * - args[0]: dtype_str, The data type name.
 * - args[1]: num, The number of entries.
 */
TVM_TIRX_DLL const Op& stack_alloca_op();

/*!
 * \brief Construct a stack-allocated shape tuple.
 *
 * Arguments, in order:
 * - args[0...]: args, trailing IntExpr operands.
 */
TVM_TIRX_DLL const Op& stack_make_shape_op();

/*!
 * \brief Construct a stack-allocated DLTensor.
 *
 * Arguments, in order:
 * - args[0]: data, The input data.
 * - args[1]: shape, The shape.
 * - args[2]: strides, The strides.
 * - args[3]: ndim, The number of dimensions.
 * - args[4]: arr_dtype, The array data type.
 * - args[5]: elem_offset, The element offset.
 */
TVM_TIRX_DLL const Op& stack_make_dltensor_op();

/*!
 * \brief Invoke a runtime packed function.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_packed_op();

/*! \brief Launch metadata for call_ffi_kernel. */
struct CallFFIKernelAttr : public AttrsObj {
  /*!
   * \brief Ordered launch tags describing the suffix of the call arguments.
   *
   * The first call argument is the kernel symbol, followed by kernel operands
   * and launch values. Flag-only tags consume no value; dynamic shared-memory
   * bytes, when present, are last. Runtime expressions remain in Call.args.
   */
  ffi::Array<ffi::String> launch_params;
  /*! \brief CUDA configuration field names, one per trailing operand. */
  ffi::Array<ffi::String> launch_fields;
  /*! \brief Exact number of device parameters, excluding symbol and launch operands. */
  int64_t num_kernel_args{-1};
  /*! \brief Compile-time CUDA kernel requirements. */
  ffi::Map<ffi::String, int64_t> kernel_attrs;

  static void RegisterReflection();
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tirx.CallFFIKernelAttr", CallFFIKernelAttr, AttrsObj);
};

/*!
 * \brief Launch a kernel using the packed-function argument convention.
 *
 * Arguments are the kernel symbol, kernel operands, then launch values.
 * CallFFIKernelAttr::launch_params describes the launch-value suffix.
 * Host backends may consume this call directly or lower it to call_packed.
 */
TVM_TIRX_DLL const Op& call_ffi_kernel_op();

/*!
 * \brief Invoke a C packed function.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_cpacked_op();

/*!
 * \brief Invoke a packed function using an explicit argument stack.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1]: args_stack, The argument stack.
 * - args[2]: begin, The start index.
 * - args[3]: end, The end index.
 */
TVM_TIRX_DLL const Op& call_packed_lowered_op();

/*!
 * \brief Invoke a C packed function using an explicit argument stack.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1]: args_stack, The argument stack.
 * - args[2]: begin, The start index.
 * - args[3]: end, The end index.
 */
TVM_TIRX_DLL const Op& call_cpacked_lowered_op();

}  // namespace tirx
}  // namespace tvm

#endif  // TVM_TIRX_OP_ABI_H_
