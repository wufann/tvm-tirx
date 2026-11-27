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
 * \file codegen_amdgpu.cc
 * \brief AMDGPU code generator.
 */
#ifdef TVM_LLVM_VERSION

#include <llvm/ADT/SmallString.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/CallingConv.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalValue.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/IntrinsicsAMDGPU.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/Alignment.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/support/gpu_thread_tag.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#if TVM_LLVM_VERSION < 170
#include <llvm/Transforms/IPO/PassManagerBuilder.h>
#endif
#include <llvm/IR/Module.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <tvm/ffi/function.h>
#include <tvm/runtime/base.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/logging.h>

#include <optional>

#include "../../../../codegen/build_common.h"
#include "../../../../codegen/llvm/codegen_llvm.h"
#include "../../../../codegen/llvm/llvm_instance.h"
#include "../../../../runtime/metadata.h"
#include "../rocm_fallback_module.h"

namespace tvm {
namespace codegen {

namespace {

// calls the device api to get the max threads per block
static inline int DetectROCMmaxThreadsPerBlock() {
  Device tvm_dev;
  tvm_dev.device_type = kDLROCM;
  tvm_dev.device_id = 0;
  tvm::runtime::DeviceAPI* api = tvm::runtime::DeviceAPI::Get(tvm_dev, true);
  if (api != nullptr && api->GetAttr(tvm_dev, "exist").cast<bool>()) {
    ffi::Any val = api->GetAttr(tvm_dev, "max_threads_per_block");
    if (val.type_index() != kTVMFFINone) {
      return val.cast<int>();
    }
  }
  LOG(WARNING) << "Cannot get maximum number of threads for AMD codegen";
  return 256;  // see the discussion at PR #4342 for the choice of default
}

}  // namespace

// AMDGPU code generator.
class CodeGenAMDGPU : public CodeGenLLVM {
 public:
  CodeGenAMDGPU() = default;
  virtual ~CodeGenAMDGPU() = default;

  void AddFunction(const GlobalVar& gvar, const Function& f) final {
    // add function as void return value
    CodeGenLLVM::AddFunctionInternal(gvar, f);
    function_->setCallingConv(llvm::CallingConv::AMDGPU_KERNEL);
    std::ostringstream attr;
    attr << "1," << MaxFlatWorkGroupSize();
    function_->addFnAttr("amdgpu-flat-work-group-size", attr.str());
    // Raw LLVM function attributes from T.func_attr({"rocm.llvm_fn_attrs": {...}}), e.g.
    // {"amdgpu-agpr-alloc": "256"} so MFMA accumulators may live in AGPRs (the attributor
    // otherwise infers "0" and LLVM selects the VGPR form of MFMA).
    if (auto fn_attrs = f->GetAttr<ffi::Map<ffi::String, ffi::String>>("rocm.llvm_fn_attrs")) {
      for (const auto& [key, value] : fn_attrs.value()) {
        function_->addFnAttr(std::string(key), std::string(value));
      }
    }
  }

  // Upper bound of the workgroup size for "amdgpu-flat-work-group-size" (HIP's
  // __launch_bounds__). Use the kernel's own static threadIdx extents when known:
  // the bound decides the register budget per wave, so the 1024 device maximum
  // would cap a 256-thread kernel at a quarter of the VGPRs it could use.
  int64_t MaxFlatWorkGroupSize() {
    int64_t threads = 1;
    for (const char* tag : {"threadIdx.x", "threadIdx.y", "threadIdx.z"}) {
      auto it = thread_extents_.find(tag);
      if (it == thread_extents_.end()) continue;
      const auto* extent = analyzer_->Simplify(it->second).as<IntImmObj>();
      std::optional<int64_t> value;
      if (extent != nullptr) value = extent->value.as<int64_t>();
      if (!value.has_value()) return DetectROCMmaxThreadsPerBlock();
      threads *= *value;
    }
    return threads;
  }

  void Dispatch_(const BindObj* op) final {
    if (const auto* call = op->value.as<CallObj>();
        call && call->op.same_as(tirx::alloc_tensor_op())) {
      return DispatchAllocTensor(op, call);
    }
    CodeGenLLVM::Dispatch_(op);
  }

  void DispatchAllocTensor(const BindObj* op, const CallObj* buffer_call) {
    static const auto scope_shared_dyn = runtime::MemoryScope::Get("shared.dyn");
    static const auto scope_local = runtime::MemoryScope::Get("local");
    static const auto scope_shared = runtime::MemoryScope::Get("shared");
    tvm::Tuple shape = tvm::Tuple(buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->shape);
    DLDataType dtype = buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->dtype->dtype;
    runtime::MemoryScope scope = buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->scope;
    TensorVar buffer = op->var.as_or_throw<TensorVar>();
    DictAttrs annotations = buffer_call->attrs.value().as_or_throw<DictAttrs>();
    llvm::Value* buf = nullptr;
    StorageInfo& info = alloc_storage_info_[buffer.get()];

    if (scope == scope_shared_dyn) {
      LOG(WARNING) << "Dynamic shared memory support for rocm is experimental.";
      buf = AllocateSharedMemory(PrimType(dtype), 0, 3, std::min(info.alignment, 16),
                                 llvm::GlobalValue::ExternalLinkage);
    } else {
      const IntImmObj* dim_imm = shape->fields[0].as<IntImmObj>();
      TVM_FFI_ICHECK(dim_imm) << "Can only handle constant size stack allocation in GPU";
      size_t constant_size = dim_imm->value.as<size_t>().value();
      TVM_FFI_ICHECK_GT(constant_size, 0)
          << "Can only handle constant size stack allocation in GPU";

      if (constant_size % 4 == 0 && info.alignment == 0) {
        info.alignment = GetTempAllocaAlignment(PrimType(dtype), constant_size);
      }
      // maximum necessary alignment in the AMD devices
      if (info.alignment > 16) {
        info.alignment = 16;
      }
      if (scope == scope_local) {
        llvm::AllocaInst* alloca = WithFunctionEntry([&]() {
          return builder_->CreateAlloca(DTypeToLLVMType(PrimType(dtype)),
                                        ConstInt32(constant_size));
        });
        auto alignment = static_cast<unsigned>(alloca->getAlign().value());
        if (alignment < static_cast<unsigned>(info.alignment)) {
          alloca->setAlignment(llvm::Align(info.alignment));
        }
        buf = alloca;
      } else {
        TVM_FFI_ICHECK(scope == scope_shared)
            << "Can only allocate shared or local memory inside kernel";
        // Shared memory: address space == 3
        buf = AllocateSharedMemory(PrimType(dtype), constant_size, 3, info.alignment,
                                   llvm::GlobalValue::PrivateLinkage);
      }
    }

    buf = builder_->CreatePointerCast(buf,
                                      llvmGetPointerTo(DTypeToLLVMType(PrimType(dtype)),
                                                       buf->getType()->getPointerAddressSpace()));
    TVM_FFI_ICHECK(!var_map_.count(buffer.get()));
    var_map_[buffer.get()] = buf;
    if (annotations->dict.count(tvm::tirx::attr::kVolatile.name)) {
      volatile_buf_.insert(buffer.get());
    }
  }

  // Return the thread index via intrinsics.
  llvm::Value* GetThreadIndex(const PrimVar& var, const ffi::String& thread_tag) final {
    support::GPUThreadTag ts = support::GPUThreadTag::Parse(thread_tag);
    llvm::Intrinsic::ID intrin_id = llvm::Intrinsic::amdgcn_workitem_id_x;
    if (ts.rank == 1) {
      switch (ts.dim_index) {
        case 0:
          intrin_id = llvm::Intrinsic::amdgcn_workitem_id_x;
          break;
        case 1:
          intrin_id = llvm::Intrinsic::amdgcn_workitem_id_y;
          break;
        case 2:
          intrin_id = llvm::Intrinsic::amdgcn_workitem_id_z;
          break;
        default:
          TVM_FFI_THROW(InternalError) << "unknown workitem idx";
      }
    } else {
      TVM_FFI_ICHECK_EQ(ts.rank, 0);
      switch (ts.dim_index) {
        case 0:
          intrin_id = llvm::Intrinsic::amdgcn_workgroup_id_x;
          break;
        case 1:
          intrin_id = llvm::Intrinsic::amdgcn_workgroup_id_y;
          break;
        case 2:
          intrin_id = llvm::Intrinsic::amdgcn_workgroup_id_z;
          break;
        default:
          TVM_FFI_THROW(InternalError) << "unknown workgroup idx";
      }
    }
#if TVM_LLVM_VERSION >= 200
    llvm::Function* f = llvm::cast<llvm::Function>(
        llvm::Intrinsic::getOrInsertDeclaration(module_.get(), intrin_id, {}));
#else
    llvm::Function* f = llvm::Intrinsic::getDeclaration(module_.get(), intrin_id);
#endif
    llvm::Value* result = builder_->CreateCall(f, {});
    return this->CreateCast(PrimType::Int(32), var.ty(), result);
  }

  llvm::Value* CreateStorageSync(const CallObj* op) final {
    const std::string& sync = op->args[0].as<StringImmObj>()->value;
    if (sync == "warp") {
      return nullptr;
    } else if (sync == "shared") {
#if TVM_LLVM_VERSION >= 200
      llvm::Function* f = llvm::cast<llvm::Function>(llvm::Intrinsic::getOrInsertDeclaration(
          module_.get(), llvm::Intrinsic::amdgcn_s_barrier, {}));
#else
      llvm::Function* f =
          llvm::Intrinsic::getDeclaration(module_.get(), llvm::Intrinsic::amdgcn_s_barrier);
#endif
      return builder_->CreateCall(f, {});
    } else {
      TVM_FFI_THROW(InternalError) << "Do not support sync " << sync;
    }
  }

#if TVM_LLVM_VERSION < 160
  // This function only works with the legacy pass manager.
  void InitPassManagerBuilder(llvm::PassManagerBuilder* builder) final {
    // Additional optimization hook to tweak the builder.
  }
#endif

  unsigned GetGlobalAddressSpace() const final { return 1; }

  llvm::Value* CreateIntrinsic(const CallObj* op) final {
    if (op->op.same_as(tirx::atomic_add_op())) {
      const ffi::Array<Expr>& args = op->args;
      PrimExpr value = args[1].as_or_throw<PrimExpr>();
      PrimType value_ty = value.ty();
      TVM_FFI_ICHECK(value_ty.bits() == 32) << "Only supports 32 bit atomic for now";
      llvm::Value* v0 = MakeValue(args[0]);
      llvm::Value* v1 = MakeValue(value);
      if (value_ty.MatchesCode(DLDataTypeCode::kDLFloat)) {
        return builder_->CreateAtomicRMW(llvm::AtomicRMWInst::FAdd, v0, v1, llvm::MaybeAlign(),
                                         llvm::AtomicOrdering::Monotonic);
      }
      return builder_->CreateAtomicRMW(llvm::AtomicRMWInst::Add, v0, v1, llvm::MaybeAlign(),
                                       llvm::AtomicOrdering::Monotonic);
    }
    if (op->op.same_as(tirx::amdgcn_buffer_load_lds_op())) {
      return CreateBufferLoadLDS(op);
    }
    return CodeGenLLVM::CreateIntrinsic(op);
  }

  // buffer_load_dword* ... lds through a raw buffer resource built from a global pointer.
  // The resource is a pure function of (base, num_records), so LLVM keeps it in SGPRs and
  // hoists it out of loops; only the 32-bit voffset is per lane.
  llvm::Value* CreateBufferLoadLDS(const CallObj* op) {
    const ffi::Array<Expr>& args = op->args;
    TVM_FFI_ICHECK_EQ(args.size(), 8U);
    llvm::Value* base = MakeValue(args[0]);
    llvm::Value* num_records = MakeValue(args[1]);
    llvm::Value* lds = MakeValue(args[2]);
    llvm::Type* rsrc_ty = llvm::PointerType::get(*llvm_target_->GetContext(), 8);
    llvm::Function* make_rsrc = llvm::cast<llvm::Function>(llvm::Intrinsic::getOrInsertDeclaration(
        module_.get(), llvm::Intrinsic::amdgcn_make_buffer_rsrc, {rsrc_ty, base->getType()}));
    llvm::FunctionType* mk_ty = make_rsrc->getFunctionType();
    num_records = builder_->CreateZExtOrTrunc(num_records, mk_ty->getParamType(2));
    // dword3 for CDNA3/CDNA4 raw buffers (CK's CK_BUFFER_RESOURCE_3RD_DWORD for gfx9)
    llvm::Value* flags = llvm::ConstantInt::get(mk_ty->getParamType(3), 0x00020000);
    llvm::Value* stride = llvm::ConstantInt::get(mk_ty->getParamType(1), 0);
    llvm::Value* rsrc = builder_->CreateCall(make_rsrc, {base, stride, num_records, flags});
    llvm::Function* load_lds = llvm::cast<llvm::Function>(llvm::Intrinsic::getOrInsertDeclaration(
        module_.get(), llvm::Intrinsic::amdgcn_raw_ptr_buffer_load_lds, {}));
    llvm::FunctionType* ld_ty = load_lds->getFunctionType();
    std::vector<llvm::Value*> call_args = {rsrc, lds};
    for (size_t i = 3; i < 8; ++i) {
      call_args.push_back(builder_->CreateSExtOrTrunc(MakeValue(args[i]), ld_ty->getParamType(i - 1)));
    }
    return builder_->CreateCall(load_lds, call_args);
  }

 protected:
  void InitTarget() final {
    // Maximum vector lane = float4
    native_vector_bits_ = 4 * 32;
    CodeGenLLVM::InitTarget();
  }
};

// Applies target "llvm-options" ("name=value") to LLVM's global cl::opt registry for the
// lifetime of one build and resets them afterwards. Unlike the generic "cl-opt" support
// this goes through Option::addOccurrence, so options of any parser type work (e.g.
// amdgpu-mfma-vgpr-form is a cl::boolOrDefault: unset = heuristics, 0 = force AGPR form).
class ScopedLLVMOptions {
 public:
  explicit ScopedLLVMOptions(const Target& target) {
    auto values = target->GetAttr<ffi::Array<ffi::String>>("llvm-options");
    if (!values.has_value()) return;
    auto& registry = llvm::cl::getRegisteredOptions();
    for (const ffi::String& item : values.value()) {
      std::string text = item;
      size_t eq = text.find('=');
      std::string name = text.substr(0, eq);
      std::string value = eq == std::string::npos ? "" : text.substr(eq + 1);
      while (!name.empty() && name[0] == '-') name.erase(0, 1);
      auto it = registry.find(name);
      TVM_FFI_CHECK(it != registry.end(), ValueError) << "Unknown LLVM option \"" << name << "\"";
      llvm::cl::Option* opt = it->second;
      TVM_FFI_CHECK(!opt->addOccurrence(0, name, value), ValueError)
          << "Invalid value \"" << value << "\" for LLVM option \"" << name << "\"";
      applied_.push_back(opt);
    }
  }
  ~ScopedLLVMOptions() {
    for (llvm::cl::Option* opt : applied_) opt->reset();
  }

 private:
  std::vector<llvm::cl::Option*> applied_;
};

ffi::Module BuildAMDGPU(IRModule mod, Target target) {
  ScopedLLVMOptions scoped_llvm_options(target);
  LLVMInstance llvm_instance;

  With<LLVMTarget> llvm_target(llvm_instance, target);
  auto cg = std::make_unique<CodeGenAMDGPU>();

  cg->Init("TVMAMDGPUModule", llvm_target.get(), std::nullopt, false, false);

  cg->AddFunctionsOrdered(mod->functions.begin(), mod->functions.end());

  llvm::TargetMachine* tm = llvm_target->GetOrCreateTargetMachine();
  auto fbitcode = tvm::ffi::Function::GetGlobalRequired("tvm_callback_rocm_bitcode_path");
  auto bitcode_files =
      fbitcode(nullptr, ffi::String(llvm_target->GetCPU())).cast<ffi::Array<ffi::String>>();

  // Pin the code object version to the linked oclc_abi_version_* library. Without a
  // module flag LLVM falls back to its global -amdhsa-code-object-version option, which
  // the HIP runtime's comgr (sharing the same libLLVM) resets once it initializes, so
  // the version silently changed between kernels in one process (6 before, 5 after).
  int code_object_version = 0;
  for (auto& bitcode_path : bitcode_files) {
    std::string path = bitcode_path;
    if (path.find("oclc_abi_version_600") != std::string::npos) code_object_version = 600;
    if (path.find("oclc_abi_version_500") != std::string::npos) code_object_version = 500;
  }

  for (auto& bitcode_path : bitcode_files) {
    std::unique_ptr<llvm::Module> mlib = llvm_instance.LoadIR(bitcode_path);
#if TVM_LLVM_VERSION >= 210
    mlib->setTargetTriple(llvm::Triple(llvm_target->GetTargetTriple()));
#else
    mlib->setTargetTriple(llvm_target->GetTargetTriple());
#endif
    mlib->setDataLayout(tm->createDataLayout());

    for (llvm::Function& f : mlib->functions()) {
      f.addFnAttr(llvm::Attribute::AlwaysInline);
    }
    cg->AddLinkModule(std::move(mlib));
  }

  std::unique_ptr<llvm::Module> module = cg->Finish();
  if (code_object_version != 0 && !module->getModuleFlag("amdhsa_code_object_version")) {
    module->addModuleFlag(llvm::Module::Error, "amdhsa_code_object_version", code_object_version);
  }
  llvm::SmallString<8> dataObj, data_ll, dataAsm;
  llvm::raw_svector_ostream destObj(dataObj), dest_ll(data_ll), destAsm(dataAsm);
  destObj.SetUnbuffered();
  dest_ll.SetUnbuffered();
  destAsm.SetUnbuffered();
  module->print(dest_ll, nullptr);
  std::unique_ptr<llvm::Module> mAsm = llvm::CloneModule(*module.get());
  std::unique_ptr<llvm::Module> mObj = llvm::CloneModule(*module.get());
  llvm::legacy::PassManager pass;

#if TVM_LLVM_VERSION <= 170
  TVM_FFI_ICHECK(tm->addPassesToEmitFile(pass, destObj, nullptr, llvm::CGFT_ObjectFile) == 0)
      << "Cannot emit target CGFT_ObjectFile";
#else
  TVM_FFI_ICHECK(
      tm->addPassesToEmitFile(pass, destObj, nullptr, llvm::CodeGenFileType::ObjectFile) == 0)
      << "Cannot emit target CodeGenFileType::ObjectFile";
#endif
  pass.run(*mObj);
  std::string obj(dataObj.begin(), dataObj.end());

  llvm::legacy::PassManager passAsm;
#if TVM_LLVM_VERSION <= 170
  TVM_FFI_ICHECK(tm->addPassesToEmitFile(passAsm, destAsm, nullptr, llvm::CGFT_AssemblyFile) == 0)
      << "Cannot emit target CGFT_AssemblyFile";
#else
  TVM_FFI_ICHECK(
      tm->addPassesToEmitFile(passAsm, destAsm, nullptr, llvm::CodeGenFileType::AssemblyFile) == 0)
      << "Cannot emit target CGFT_AssemblyFile";
#endif
  passAsm.run(*mAsm);
  std::string assembly(dataAsm.begin(), dataAsm.end());

  auto flink = tvm::ffi::Function::GetGlobal("tvm_callback_rocm_link");
  TVM_FFI_ICHECK(flink.has_value())
      << "Require tvm_callback_rocm_link to exist, do import tvm_tirx.support.rocm";

  TVMFFIByteArray arr;
  arr.data = &obj[0];
  arr.size = obj.length();

  std::string hsaco = (*flink)(&arr).cast<std::string>();
  std::string ll(data_ll.begin(), data_ll.end());
  ffi::Map<ffi::String, ffi::String> source;
  source.Set("hip", ffi::String(ll));
  source.Set("asm", ffi::String(assembly));
  return target::ROCmModuleCreateWithFallback(ffi::Bytes(std::move(hsaco)), "hsaco",
                                              ExtractFuncInfo(mod), std::move(source));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("target.build.rocm", BuildAMDGPU)
      .def_packed("tvm.codegen.llvm.target_rocm", [](const ffi::PackedArgs& targs, ffi::Any* rv) {
        *rv = static_cast<void*>(new CodeGenAMDGPU());
      });
}

}  // namespace codegen
}  // namespace tvm

#endif  // TVM_LLVM_VERSION
