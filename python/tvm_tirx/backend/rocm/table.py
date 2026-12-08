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
"""Instruction table of the ``T.amdgcn`` dialect (gfx950 / CDNA4).

Pure data: this module imports nothing from ``tvm_tirx``, so the generator
(``gen_coverage``) and the coverage tests load it standalone.

The table is the source of truth for what the dialect offers:

- :data:`INSTRUCTIONS` lists every ``T.amdgcn.<name>`` call: the ISA mnemonic it
  must produce (a regex over the generated assembly), how it is lowered, and the
  test that checks its semantics. The ``T.amdgcn`` namespace is built from it,
  and a test compiles an example of every entry and matches its mnemonic, so an
  entry without an example (or a function missing from the table) fails.
- :data:`MFMA` lists the dense matrix instructions behind ``mfma(shape, dtype)``;
  a test runs every entry against numpy with the generic lane layout below.
- :data:`CONSTANTS` lists the non-instruction names the namespace exposes.

Ground truth is the container's LLVM (AMD LLVM 23, gfx950) and MI355X runs:
"verified" means a numeric test against a reference, not a reading of the ISA
manual.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# --------------------------------------------------------------------------- MFMA


@dataclass(frozen=True)
class MfmaEntry:
    """One single-block MFMA ``v_mfma_<d>_<shape>_<dtype>`` (wave64).

    Generic lane layout (A row-major M x K, B given as Bt = N x K, D = M x N, lane l,
    ``kpl = M * K / 64`` consecutive K values per lane):
    A: row ``l % M``, k ``(l // M) * kpl .. +kpl``; Bt: row ``l % N``, same k;
    D (16x16): col ``l % 16``, rows ``(l // 16) * 4 + i``;
    D (32x32): col ``l % 32``, row ``(i // 4) * 8 + (l // 32) * 4 + i % 4``.
    ``d_rows="interleaved"`` (the f64 MFMA, measured): D (16x16) rows ``l // 16 + 4 * i``.
    ``a_elem`` / ``b_elem`` name the element format the test generates.
    """

    intrinsic: str
    a_ty: str
    b_ty: str
    c_ty: str
    a_elem: str
    b_elem: str
    verified: bool = True
    d_rows: str = "blocked"

    @property
    def mnemonic(self) -> str:
        """The ISA instruction name, from the intrinsic name."""
        # llvm.amdgcn.mfma.<d>.<shape>[<type>][.<type>...][.1k]
        _, _, _, d, shape, *rest = self.intrinsic.split(".")
        shape, fused = re.fullmatch(r"(\d+x\d+x\d+)(\w*)", shape).groups()
        types = ([fused] if fused else []) + [t for t in rest if t != "1k"]
        return "_".join(["v_mfma", d, shape, *types])


def _mfma(intrinsic, a_ty, c_ty, elem):
    return MfmaEntry(intrinsic, a_ty, a_ty, c_ty, elem, elem)


_I = "llvm.amdgcn.mfma."
# (shape, dtype) -> entry. dtype names the operand format; mixed fp8 / bf8 forms are
# "fp8_bf8" (A fp8, B bf8) and "bf8_fp8".
MFMA = {
    ("16x16x4", "f32"): _mfma(_I + "f32.16x16x4f32", "float32", "float32x4", "f32"),
    ("32x32x2", "f32"): _mfma(_I + "f32.32x32x2f32", "float32", "float32x16", "f32"),
    ("16x16x16", "f16"): _mfma(_I + "f32.16x16x16f16", "float16x4", "float32x4", "f16"),
    ("32x32x8", "f16"): _mfma(_I + "f32.32x32x8f16", "float16x4", "float32x16", "f16"),
    ("16x16x32", "f16"): _mfma(_I + "f32.16x16x32.f16", "float16x8", "float32x4", "f16"),
    ("32x32x16", "f16"): _mfma(_I + "f32.32x32x16.f16", "float16x8", "float32x16", "f16"),
    ("16x16x16", "bf16"): _mfma(_I + "f32.16x16x16bf16.1k", "int16x4", "float32x4", "bf16"),
    ("32x32x8", "bf16"): _mfma(_I + "f32.32x32x8bf16.1k", "int16x4", "float32x16", "bf16"),
    ("16x16x32", "bf16"): _mfma(_I + "f32.16x16x32.bf16", "int16x8", "float32x4", "bf16"),
    ("32x32x16", "bf16"): _mfma(_I + "f32.32x32x16.bf16", "int16x8", "float32x16", "bf16"),
    ("16x16x32", "i8"): _mfma(_I + "i32.16x16x32.i8", "int64", "int32x4", "i8"),
    ("32x32x16", "i8"): _mfma(_I + "i32.32x32x16.i8", "int64", "int32x16", "i8"),
    ("16x16x64", "i8"): _mfma(_I + "i32.16x16x64.i8", "int32x4", "int32x4", "i8"),
    ("32x32x32", "i8"): _mfma(_I + "i32.32x32x32.i8", "int32x4", "int32x16", "i8"),
    ("16x16x4", "f64"): MfmaEntry(
        _I + "f64.16x16x4f64", "float64", "float64", "float64x4", "f64", "f64", d_rows="interleaved"
    ),
}
for _a, _b in (("fp8", "fp8"), ("fp8", "bf8"), ("bf8", "fp8"), ("bf8", "bf8")):
    for _shape, _c in (("16x16x32", "float32x4"), ("32x32x16", "float32x16")):
        MFMA[(_shape, _a if _a == _b else f"{_a}_{_b}")] = MfmaEntry(
            f"{_I}f32.{_shape}.{_a}.{_b}", "int64", "int64", _c, _a, _b
        )

# Block-scaled MFMA (gfx950, OCP MX formats): operands are integer vectors (int32x4 holds 32
# fp4 values per lane; the intrinsic is overloaded on the operand width), one E8M0 scale byte
# per lane per operand (selected from a 32-bit VGPR with opsel). With constant zero scale
# operands LLVM selects the unscaled v_mfma_f32_<shape>_f8f6f4, which does not scale at all:
# a constant 0 means "no scale" while a runtime 0 is E8M0 2^-127 (measured; see the tests).
MFMA_SCALE = {
    "16x16x128": ("llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4", "float32x4"),
    "32x32x64": ("llvm.amdgcn.mfma.scale.f32.32x32x64.f8f6f4", "float32x16"),
}
# cbsz / blgp operand format codes
MX_FORMAT = {"fp8": 0, "bf8": 1, "fp6": 2, "bf6": 3, "fp4": 4}

# --------------------------------------------------------------------------- instructions


@dataclass(frozen=True)
class Instruction:
    """One ``T.amdgcn.<name>`` call.

    ``mnemonic`` is a regex the generated assembly of its example must match. With
    ``check="tir"`` the instruction leaves no trace in the assembly (scheduling pseudo
    instructions; the device module keeps no assembly comments), and ``mnemonic`` is the LLVM
    intrinsic the example's TIR must call. ``lowering`` is one of ``llvm-intrinsic``,
    ``llvm-ir`` (plain LLVM instructions), ``op`` (a TIR op lowered by the AMDGPU code
    generator) and ``inline-asm``. ``test`` names the test that checks the semantics
    (``file::function``), or is empty when only the instruction choice is tested.
    """

    name: str
    group: str
    mnemonic: str
    lowering: str
    summary: str
    test: str = ""
    check: str = "asm"


_D = "codegen/test_amdgcn_dialect.py::"
_M = "codegen/test_amdgcn_memory.py::"
_T = "codegen/test_amdgcn_table.py::"

INSTRUCTIONS = (
    # matrix
    Instruction(
        "mfma",
        "matrix",
        r"v_mfma_(f32|i32|f64)_",
        "llvm-intrinsic",
        "dense MFMA, every entry of MFMA",
        _T + "test_mfma_table",
    ),
    Instruction(
        "mfma_scale",
        "matrix",
        r"v_mfma_(scale_)?f32_16x16x128_f8f6f4",
        "llvm-intrinsic",
        "block-scaled MFMA (MX fp8 / fp6 / fp4)",
        _D + "test_mfma_scale_16x16x128_fp4",
    ),
    Instruction(
        "mfma_scale_acc",
        "matrix",
        r"v_mfma_scale_f32_",
        "inline-asm",
        "block-scaled MFMA accumulating in place in AGPRs",
        _D + "test_mfma_scale_16x16x128_fp4",
    ),
    # memory
    Instruction(
        "global_load_lds",
        "memory",
        r"global_load_lds_dword",
        "llvm-intrinsic",
        "global -> LDS DMA",
        _D + "test_global_load_lds_dwordx4",
    ),
    Instruction(
        "buffer_load_lds",
        "memory",
        r"buffer_load_dword\S* .* lds",
        "llvm-intrinsic",
        "buffer -> LDS DMA",
        _D + "test_buffer_load_lds_dwordx4",
    ),
    Instruction(
        "load",
        "memory",
        r"global_load_dword|ds_read_b",
        "op",
        "load (optionally scoped / atomic)",
        _D + "test_explicit_memory_instructions",
    ),
    Instruction(
        "store",
        "memory",
        r"global_store_dword|ds_write_b",
        "op",
        "store (optionally scoped / atomic)",
        _D + "test_explicit_memory_instructions",
    ),
    Instruction(
        "buffer_load",
        "memory",
        r"buffer_load_dword",
        "op",
        "buffer load into VGPRs",
        _D + "test_explicit_memory_instructions",
    ),
    Instruction(
        "buffer_store",
        "memory",
        r"buffer_store_dword",
        "op",
        "buffer store from VGPRs",
        _D + "test_explicit_memory_instructions",
    ),
    Instruction(
        "atomic",
        "memory",
        r"global_atomic_|ds_add",
        "op",
        "atomic read-modify-write",
        _M + "test_atomic_counter_and_cas",
    ),
    Instruction(
        "atomic_cas",
        "memory",
        r"global_atomic_cmpswap",
        "op",
        "atomic compare-and-swap",
        _M + "test_atomic_counter_and_cas",
    ),
    Instruction(
        "fence",
        "memory",
        r"buffer_wbl2|buffer_inv",
        "op",
        "memory fence",
        _M + "test_last_arriver_merge_across_xcds",
    ),
    Instruction(
        "ds_read_tr16_b64",
        "memory",
        r"ds_read_b64_tr_b16",
        "llvm-intrinsic",
        "transposing LDS read, 4 x 16-bit",
        _M + "test_transposing_lds_reads",
    ),
    Instruction(
        "ds_read_tr8_b64",
        "memory",
        r"ds_read_b64_tr_b8",
        "llvm-intrinsic",
        "transposing LDS read, 8 x 8-bit",
        _M + "test_transposing_lds_reads",
    ),
    Instruction(
        "ds_read_tr4_b64",
        "memory",
        r"ds_read_b64_tr_b4",
        "llvm-intrinsic",
        "transposing LDS read, 16 x 4-bit",
        _M + "test_transposing_lds_reads",
    ),
    Instruction(
        "ds_read_tr6_b96",
        "memory",
        r"ds_read_b96_tr_b6",
        "llvm-intrinsic",
        "transposing LDS read, 16 x 6-bit",
        _M + "test_transposing_lds_reads",
    ),
    # synchronization and scheduling
    Instruction("s_waitcnt", "sync", r"s_waitcnt", "llvm-intrinsic", "wait for counters"),
    Instruction("s_barrier", "sync", r"s_barrier", "llvm-intrinsic", "workgroup barrier"),
    Instruction("s_setprio", "sync", r"s_setprio", "llvm-intrinsic", "wave issue priority"),
    Instruction("s_sleep", "sync", r"s_sleep", "llvm-intrinsic", "sleep about 64 x n cycles"),
    Instruction(
        "sched_barrier",
        "sync",
        "llvm.amdgcn.sched.barrier",
        "llvm-intrinsic",
        "scheduler fence",
        check="tir",
    ),
    Instruction(
        "sched_group_barrier",
        "sync",
        "llvm.amdgcn.sched.group.barrier",
        "llvm-intrinsic",
        "scheduler instruction group",
        _D + "test_schedule_hints_in_isa",
        check="tir",
    ),
    # cross-lane
    Instruction(
        "update_dpp",
        "cross-lane",
        r"row_ror|quad_perm|row_shl|row_shr|row_mirror",
        "llvm-intrinsic",
        "DPP lane shuffle",
        _D + "test_update_dpp",
    ),
    Instruction(
        "ds_bpermute",
        "cross-lane",
        r"ds_bpermute_b32",
        "llvm-intrinsic",
        "pull from any lane",
        _D + "test_cross_lane_permutes",
    ),
    Instruction(
        "ds_permute",
        "cross-lane",
        r"ds_permute_b32",
        "llvm-intrinsic",
        "push to any lane",
        _D + "test_cross_lane_permutes",
    ),
    Instruction(
        "ds_swizzle",
        "cross-lane",
        r"ds_swizzle_b32",
        "llvm-intrinsic",
        "fixed-pattern lane swizzle",
        _D + "test_cross_lane_permutes",
    ),
    Instruction(
        "permlane16_swap",
        "cross-lane",
        r"v_permlane16_swap",
        "op",
        "swap 16-lane rows between two registers",
        _D + "test_cross_lane_permutes",
    ),
    Instruction(
        "permlane32_swap",
        "cross-lane",
        r"v_permlane32_swap",
        "op",
        "swap 32-lane halves between two registers",
        _D + "test_cross_lane_permutes",
    ),
    Instruction(
        "readlane",
        "cross-lane",
        r"v_readlane_b32",
        "llvm-intrinsic",
        "one lane to a uniform value",
        _D + "test_cross_lane_permutes",
    ),
    Instruction(
        "writelane",
        "cross-lane",
        r"v_writelane_b32",
        "llvm-intrinsic",
        "a uniform value into one lane",
        _D + "test_cross_lane_permutes",
    ),
    Instruction(
        "readfirstlane",
        "cross-lane",
        r"v_readfirstlane_b32",
        "llvm-intrinsic",
        "first active lane to a uniform value",
        _T + "test_readfirstlane",
    ),
    # transcendental and conversion
    Instruction("exp2", "math", r"v_exp_f32", "llvm-intrinsic", "2^x", _D + "test_transcendentals"),
    Instruction(
        "log2", "math", r"v_log_f32", "llvm-intrinsic", "log2 x", _D + "test_transcendentals"
    ),
    Instruction(
        "rcp", "math", r"v_rcp_f32", "llvm-intrinsic", "1 / x", _D + "test_transcendentals"
    ),
    Instruction(
        "rsq", "math", r"v_rsq_f32", "llvm-intrinsic", "1 / sqrt x", _D + "test_transcendentals"
    ),
    Instruction(
        "cvt_pk_bf16_f32",
        "math",
        r"v_cvt_pk_bf16_f32",
        "op",
        "two f32 -> packed bf16 (RNE)",
        _D + "test_cvt_pk_bf16",
    ),
    Instruction(
        "cvt_scalef32_pk_fp8_f32",
        "math",
        r"v_cvt_scalef32_pk_fp8_f32",
        "llvm-intrinsic",
        "two f32 / scale -> fp8 / bf8 into a 16-bit word (RNE)",
        _D + "test_scaled_conversions",
    ),
    Instruction(
        "cvt_scalef32_pk_f32_fp8",
        "math",
        r"v_cvt_scalef32_pk_f32_fp8",
        "llvm-intrinsic",
        "two fp8 / bf8 x scale -> f32",
        _D + "test_scaled_conversions",
    ),
    Instruction(
        "cvt_scalef32_pk_fp4_f32",
        "math",
        r"v_cvt_scalef32_pk_fp4_f32",
        "llvm-intrinsic",
        "two f32 / scale -> fp4 into a byte (RNE, saturating)",
        _D + "test_scaled_conversions",
    ),
    Instruction(
        "cvt_scalef32_pk_f32_fp4",
        "math",
        r"v_cvt_scalef32_pk_f32_fp4",
        "llvm-intrinsic",
        "two fp4 x scale -> f32",
        _D + "test_scaled_conversions",
    ),
    Instruction(
        "perm",
        "math",
        r"v_perm_b32",
        "llvm-intrinsic",
        "byte permute of two registers",
        _D + "test_scaled_conversions",
    ),
    # escape hatch
    Instruction("asm", "escape", r"s_nop", "inline-asm", "LLVM inline assembly", _T + "test_asm"),
)

TABLE = {e.name: e for e in INSTRUCTIONS}

# Names on T.amdgcn that are not instructions: tables, encodings, helpers.
CONSTANTS = ("MFMA", "SG", "DPP", "CPOL", "swizzle_bitmask", "waitcnt_imm")
