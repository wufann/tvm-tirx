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
 * \file tirx/op/abi.cc
 * \brief TIRx abi operations.
 */
#include <tvm/ffi/function.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/type.h>

namespace tvm {
namespace tirx {

void CallFFIKernelAttr::RegisterReflection() {
  namespace refl = ffi::reflection;
  refl::ObjectDef<CallFFIKernelAttr>()
      .def_ro("launch_params", &CallFFIKernelAttr::launch_params,
              refl::DefaultValue(ffi::Array<ffi::String>()))
      .def_ro("launch_fields", &CallFFIKernelAttr::launch_fields,
              refl::DefaultValue(ffi::Array<ffi::String>()))
      .def_ro("num_kernel_args", &CallFFIKernelAttr::num_kernel_args, refl::DefaultValue(-1))
      .def_ro("kernel_attrs", &CallFFIKernelAttr::kernel_attrs,
              refl::DefaultValue(ffi::Map<ffi::String, int64_t>()));
}

Type InferTypeStackAlloca(const CallObj* call) {
  TVM_FFI_CHECK_GE(call->args.size(), 1U, ValueError) << "Stack allocation requires a dtype name";
  ffi::String dtype = call->args[0].as_or_throw<StringImm>()->value;
  if (dtype == "shape") return PtrType(PrimType::Int(64));
  if (dtype == "arg_tcode") return PtrType(PrimType::Int(32));
  if (dtype == "tensormap") return PtrType(TensorMapType());
  return PtrType(PrimType::Void());
}

const Op& call_extern_op() {
  static const Op op = Op::Get("tirx.call_extern");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_extern")
      .signature(sig::arg("func_name", "The function name."), sig::var_args("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& call_pure_extern_op() {
  static const Op op = Op::Get("tirx.call_pure_extern");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_pure_extern")
      .signature(sig::arg("func_name", "The function name."), sig::var_args("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kPure)
      .expose();
}

const Op& call_llvm_intrin_op() {
  static const Op op = Op::Get("tirx.call_llvm_intrin");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_llvm_intrin")
      .signature(sig::arg<IntExpr>("intrin_id", "The intrinsic identifier."), sig::var_args("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& call_llvm_pure_intrin_op() {
  static const Op op = Op::Get("tirx.call_llvm_pure_intrin");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_llvm_pure_intrin")
      .signature(sig::arg<IntExpr>("intrin_id", "The intrinsic identifier."), sig::var_args("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kPure)
      .set_attr(tvm::tirx::op_attr::kVectorizable, true)
      .expose();
}

const Op& call_llvm_inline_asm_op() {
  static const Op op = Op::Get("tirx.call_llvm_inline_asm");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_llvm_inline_asm")
      .signature(sig::arg("asm", "The assembly template."),
                 sig::arg("constraints", "The LLVM inline-asm constraint string."),
                 sig::arg<IntExpr>("has_side_effects", "Nonzero if the asm has side effects."),
                 sig::var_args("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& amdgcn_buffer_load_lds_op() {
  static const Op op = Op::Get("tirx.amdgcn_buffer_load_lds");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.amdgcn_buffer_load_lds")
      .signature(sig::arg("base", "Global pointer the buffer resource starts at."),
                 sig::arg<IntExpr>("num_records", "Resource size in bytes."),
                 sig::arg("lds", "LDS destination base."),
                 sig::arg<IntExpr>("size", "Bytes per lane."),
                 sig::arg<IntExpr>("voffset", "Per-lane byte offset."),
                 sig::arg<IntExpr>("soffset", "Uniform byte offset."),
                 sig::arg<IntExpr>("offset", "Immediate byte offset."),
                 sig::arg<IntExpr>("aux", "Cache policy bits."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& amdgcn_load_op() {
  static const Op op = Op::Get("tirx.amdgcn_load");
  return op;
}

const Op& amdgcn_store_op() {
  static const Op op = Op::Get("tirx.amdgcn_store");
  return op;
}

const Op& amdgcn_buffer_load_op() {
  static const Op op = Op::Get("tirx.amdgcn_buffer_load");
  return op;
}

const Op& amdgcn_buffer_store_op() {
  static const Op op = Op::Get("tirx.amdgcn_buffer_store");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  // Memory instructions are opaque to TIR: they must not be CSE'd or moved across barriers.
  OpDef("tirx.amdgcn_load")
      .signature(sig::arg("ptr", "Address to load from."),
                 sig::arg<IntExpr>("nontemporal", "Non-zero marks the access nontemporal."),
                 sig::arg<IntExpr>("scope", "-1 plain, else atomic load syncscope 0..3."),
                 sig::arg<IntExpr>("order", "Atomic ordering 0..4."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
  OpDef("tirx.amdgcn_store")
      .signature(sig::arg("ptr", "Address to store to."), sig::arg("value", "Value to store."),
                 sig::arg<IntExpr>("nontemporal", "Non-zero marks the access nontemporal."),
                 sig::arg<IntExpr>("scope", "-1 plain, else atomic store syncscope 0..3."),
                 sig::arg<IntExpr>("order", "Atomic ordering 0..4."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .expose();
  OpDef("tirx.amdgcn_buffer_load")
      .signature(sig::arg("base", "Global pointer the buffer resource starts at."),
                 sig::arg<IntExpr>("num_records", "Resource size in bytes."),
                 sig::arg<IntExpr>("voffset", "Per-lane byte offset."),
                 sig::arg<IntExpr>("soffset", "Uniform byte offset."),
                 sig::arg<IntExpr>("aux", "Cache policy bits."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
  OpDef("tirx.amdgcn_buffer_store")
      .signature(sig::arg("base", "Global pointer the buffer resource starts at."),
                 sig::arg<IntExpr>("num_records", "Resource size in bytes."),
                 sig::arg("value", "Value to store."),
                 sig::arg<IntExpr>("voffset", "Per-lane byte offset."),
                 sig::arg<IntExpr>("soffset", "Uniform byte offset."),
                 sig::arg<IntExpr>("aux", "Cache policy bits."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .expose();
}

const Op& amdgcn_atomic_op() {
  static const Op op = Op::Get("tirx.amdgcn_atomic");
  return op;
}

const Op& amdgcn_atomic_cas_op() {
  static const Op op = Op::Get("tirx.amdgcn_atomic_cas");
  return op;
}

const Op& amdgcn_fence_op() {
  static const Op op = Op::Get("tirx.amdgcn_fence");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.amdgcn_atomic")
      .signature(sig::arg("ptr", "Address."), sig::arg("value", "Operand."),
                 sig::arg<IntExpr>("op", "Operation 0..12."),
                 sig::arg<IntExpr>("scope", "Syncscope 0..3."),
                 sig::arg<IntExpr>("order", "Ordering 0..4."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
  OpDef("tirx.amdgcn_atomic_cas")
      .signature(sig::arg("ptr", "Address."), sig::arg("compare", "Expected value."),
                 sig::arg("value", "New value."), sig::arg<IntExpr>("scope", "Syncscope 0..3."),
                 sig::arg<IntExpr>("order", "Ordering 0..4."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
  OpDef("tirx.amdgcn_fence")
      .signature(sig::arg<IntExpr>("scope", "Syncscope 0..3."),
                 sig::arg<IntExpr>("order", "Ordering 1..4."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .expose();
}

const Op& amdgcn_permlane_swap_op() {
  static const Op op = Op::Get("tirx.amdgcn_permlane_swap");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.amdgcn_permlane_swap")
      .signature(sig::arg("a", "First register (vdst)."), sig::arg("b", "Second register (vsrc)."),
                 sig::arg<IntExpr>("width", "16 or 32."),
                 sig::arg<IntExpr>("fi", "Fetch inactive."),
                 sig::arg<IntExpr>("bound_ctrl", "Bound control."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& amdgcn_cvt_pk_bf16_f32_op() {
  static const Op op = Op::Get("tirx.amdgcn_cvt_pk_bf16_f32");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.amdgcn_cvt_pk_bf16_f32")
      .signature(sig::arg("lo", "f32 for bits 15:0."), sig::arg("hi", "f32 for bits 31:16."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kPure)
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Int(32))
      .expose();
}

const Op& call_spirv_pure_glsl450_op() {
  static const Op op = Op::Get("tirx.call_spirv_pure_glsl450");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_spirv_pure_glsl450")
      .signature(sig::arg<IntExpr>("intrin_id", "The intrinsic identifier."),
                 sig::var_args<PrimExpr>("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kPure)
      .expose();
}

const Op& abi_field_get_op() {
  static const Op op = Op::Get("tirx.abi_field_get");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.abi_field_get")
      .signature(sig::arg("arr", "The array."), sig::arg<IntExpr>("index", "The index."),
                 sig::arg<IntExpr>("field", "The field index."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kReadState)
      .expose();
}

const Op& abi_field_set_op() {
  static const Op op = Op::Get("tirx.abi_field_set");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.abi_field_set")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Int(32))
      .signature(sig::arg("arr", "The array."), sig::arg<IntExpr>("index", "The index."),
                 sig::arg<IntExpr>("field", "The field index."),
                 sig::arg("value", "The value to use."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kUpdateState)
      .expose();
}

const Op& throw_last_error_op() {
  static const Op op = Op::Get("tirx.throw_last_error");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.throw_last_error")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& stack_alloca_op() {
  static const Op op = Op::Get("tirx.stack_alloca");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.stack_alloca")
      .set_native_fn_attr<&InferTypeStackAlloca>(tvm::op_attr::kInferType)
      .signature(sig::arg("dtype_str", "The data type name."),
                 sig::arg<IntExpr>("num", "The number of entries."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& stack_make_shape_op() {
  static const Op op = Op::Get("tirx.stack_make_shape");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.stack_make_shape")
      .set_attr(tvm::op_attr::kFixedReturnType, PtrType(PrimType::Int(64)))
      .signature(sig::var_args<IntExpr>("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& stack_make_dltensor_op() {
  static const Op op = Op::Get("tirx.stack_make_dltensor");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.stack_make_dltensor")
      .set_attr(tvm::op_attr::kFixedReturnType, PtrType(PrimType::Void()))
      .signature(sig::arg("data", "The input data."), sig::arg("shape", "The shape."),
                 sig::arg("strides", "The strides."),
                 sig::arg<IntExpr>("ndim", "The number of dimensions."),
                 sig::arg("arr_dtype", "The array data type."),
                 sig::arg<IntExpr>("elem_offset", "The element offset."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& call_packed_op() {
  static const Op op = Op::Get("tirx.call_packed");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_packed")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Int(32))
      .signature(sig::arg("func_name", "The function name."), sig::var_args("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

TVM_FFI_STATIC_INIT_BLOCK() {
  CallFFIKernelAttr::RegisterReflection();
  ffi::reflection::GlobalDef().def(
      "tirx.CallFFIKernelAttr",
      [](ffi::Array<ffi::String> launch_params, ffi::Array<ffi::String> launch_fields,
         int64_t num_kernel_args, ffi::Map<ffi::String, int64_t> kernel_attrs) {
        auto attrs = ffi::make_object<CallFFIKernelAttr>();
        attrs->launch_params = std::move(launch_params);
        attrs->launch_fields = std::move(launch_fields);
        attrs->num_kernel_args = num_kernel_args;
        attrs->kernel_attrs = std::move(kernel_attrs);
        return Attrs(attrs);
      });
}

const Op& call_ffi_kernel_op() {
  static const Op op = Op::Get("tirx.call_ffi_kernel");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_ffi_kernel")
      .signature(sig::arg("kernel", "The kernel."), sig::var_args("args"),
                 sig::call_attrs<CallFFIKernelAttr>())
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Int(32))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& call_cpacked_op() {
  static const Op op = Op::Get("tirx.call_cpacked");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_cpacked")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Int(32))
      .signature(sig::arg("func_name", "The function name."), sig::var_args("args"))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& call_packed_lowered_op() {
  static const Op op = Op::Get("tirx.call_packed_lowered");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_packed_lowered")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Int(32))
      .signature(sig::arg("func_name", "The function name."),
                 sig::arg("args_stack", "The argument stack."),
                 sig::arg<IntExpr>("begin", "The start index."),
                 sig::arg<IntExpr>("end", "The end index."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

const Op& call_cpacked_lowered_op() {
  static const Op op = Op::Get("tirx.call_cpacked_lowered");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.call_cpacked_lowered")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Int(32))
      .signature(sig::arg("func_name", "The function name."),
                 sig::arg("args_stack", "The argument stack."),
                 sig::arg<IntExpr>("begin", "The start index."),
                 sig::arg<IntExpr>("end", "The end index."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.alloc_workspace")
      .set_attr(tvm::op_attr::kFixedReturnType, PtrType(PrimType::Void()))
      .signature(sig::arg<IntExpr>("device_type", "The device type."),
                 sig::arg<IntExpr>("device_id", "The device index."),
                 sig::arg<IntExpr>("nbytes", "The number of bytes."),
                 sig::arg<IntExpr>("dtype_code_hint", "The data type code hint."),
                 sig::arg<IntExpr>("dtype_bits_hint", "The data type bit-width hint."))
      .set_attr(tvm::tirx::op_attr::kGlobalSymbol, "TVMBackendAllocWorkspace")
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.free_workspace")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Int(32))
      .signature(sig::arg<IntExpr>("device_type", "The device type."),
                 sig::arg<IntExpr>("device_id", "The device index."),
                 sig::arg("ptr", "The pointer."))
      .set_attr(tvm::tirx::op_attr::kGlobalSymbol, "TVMBackendFreeWorkspace")
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .expose();
}

}  // namespace tirx
}  // namespace tvm
