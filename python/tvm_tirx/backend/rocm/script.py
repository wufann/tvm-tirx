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
"""ROCm TVMScript namespace (``T.amdgcn``)."""

from __future__ import annotations

from tvm_tirx.backend.rocm import amdgcn as _amdgcn
from tvm_tirx.script.ir_builder.base import auto_emit_void_call as _auto_emit_void_call


class AmdgcnNamespace:
    """The AMDGCN instruction dialect; void instructions are emitted as statements."""

    MFMA = _amdgcn.MFMA
    SG = _amdgcn.SG
    DPP = _amdgcn.DPP
    CPOL = _amdgcn.CPOL
    swizzle_bitmask = staticmethod(_amdgcn.swizzle_bitmask)
    waitcnt_imm = staticmethod(_amdgcn.waitcnt_imm)

    mfma = staticmethod(_auto_emit_void_call(_amdgcn.mfma))
    mfma_scale = staticmethod(_auto_emit_void_call(_amdgcn.mfma_scale))
    mfma_scale_acc = staticmethod(_auto_emit_void_call(_amdgcn.mfma_scale_acc))
    global_load_lds = staticmethod(_auto_emit_void_call(_amdgcn.global_load_lds))
    buffer_load_lds = staticmethod(_auto_emit_void_call(_amdgcn.buffer_load_lds))
    load = staticmethod(_auto_emit_void_call(_amdgcn.load))
    store = staticmethod(_auto_emit_void_call(_amdgcn.store))
    buffer_load = staticmethod(_auto_emit_void_call(_amdgcn.buffer_load))
    buffer_store = staticmethod(_auto_emit_void_call(_amdgcn.buffer_store))
    ds_read_tr16_b64 = staticmethod(_auto_emit_void_call(_amdgcn.ds_read_tr16_b64))
    ds_read_tr8_b64 = staticmethod(_auto_emit_void_call(_amdgcn.ds_read_tr8_b64))
    ds_read_tr4_b64 = staticmethod(_auto_emit_void_call(_amdgcn.ds_read_tr4_b64))
    ds_read_tr6_b96 = staticmethod(_auto_emit_void_call(_amdgcn.ds_read_tr6_b96))
    atomic = staticmethod(_auto_emit_void_call(_amdgcn.atomic))
    atomic_cas = staticmethod(_auto_emit_void_call(_amdgcn.atomic_cas))
    fence = staticmethod(_auto_emit_void_call(_amdgcn.fence))
    s_waitcnt = staticmethod(_auto_emit_void_call(_amdgcn.s_waitcnt))
    s_barrier = staticmethod(_auto_emit_void_call(_amdgcn.s_barrier))
    s_setprio = staticmethod(_auto_emit_void_call(_amdgcn.s_setprio))
    s_sleep = staticmethod(_auto_emit_void_call(_amdgcn.s_sleep))
    sched_barrier = staticmethod(_auto_emit_void_call(_amdgcn.sched_barrier))
    sched_group_barrier = staticmethod(_auto_emit_void_call(_amdgcn.sched_group_barrier))
    readfirstlane = staticmethod(_auto_emit_void_call(_amdgcn.readfirstlane))
    readlane = staticmethod(_auto_emit_void_call(_amdgcn.readlane))
    writelane = staticmethod(_auto_emit_void_call(_amdgcn.writelane))
    update_dpp = staticmethod(_auto_emit_void_call(_amdgcn.update_dpp))
    ds_bpermute = staticmethod(_auto_emit_void_call(_amdgcn.ds_bpermute))
    ds_permute = staticmethod(_auto_emit_void_call(_amdgcn.ds_permute))
    ds_swizzle = staticmethod(_auto_emit_void_call(_amdgcn.ds_swizzle))
    permlane16_swap = staticmethod(_auto_emit_void_call(_amdgcn.permlane16_swap))
    permlane32_swap = staticmethod(_auto_emit_void_call(_amdgcn.permlane32_swap))
    exp2 = staticmethod(_auto_emit_void_call(_amdgcn.exp2))
    log2 = staticmethod(_auto_emit_void_call(_amdgcn.log2))
    rcp = staticmethod(_auto_emit_void_call(_amdgcn.rcp))
    rsq = staticmethod(_auto_emit_void_call(_amdgcn.rsq))
    cvt_pk_bf16_f32 = staticmethod(_auto_emit_void_call(_amdgcn.cvt_pk_bf16_f32))
    asm = staticmethod(_auto_emit_void_call(_amdgcn.asm))


__all__ = ["AmdgcnNamespace"]
