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
"""AMDGCN (CDNA3/CDNA4) instruction dialect for TIRx on ROCm, v0.

Every entry lowers through the LLVM AMDGPU backend: an ``llvm.amdgcn.*`` intrinsic when
one exists, otherwise LLVM inline assembly (``asm``). The LLVM backend still runs its
own scheduling and waitcnt insertion on top: explicit ``s_waitcnt`` / ``s_setprio`` /
``sched_group_barrier`` are kept where written, and LLVM only *adds* waits that data
dependencies require. bf16/fp8 operands are passed as integer bit patterns (TIR has no
in-register bf16 on ROCm); same-sized vectors are bitcast to the intrinsic types.

Use from TVMScript as ``T.amdgcn.<name>(...)``.
"""

from __future__ import annotations

from tvm_tirx.ir import const as _const
from tvm_tirx.ir.location import UNKNOWN_LOC, Location
from tvm_tirx.tirx.op import call_llvm_inline_asm, call_llvm_intrin, call_llvm_pure_intrin

# Instruction and MFMA tables (tvm-free, shared with the coverage generator and tests).
from .table import MFMA, MFMA_SCALE, MX_FORMAT, MfmaEntry  # noqa: F401

# Memory-model scopes and orderings of atomics, fences and scoped loads / stores (LLVM syncscope
# "wavefront" / "workgroup" / "agent" / system; "relaxed" is LLVM monotonic).
SCOPES = {"wavefront": 0, "workgroup": 1, "agent": 2, "system": 3}
ORDERS = {"relaxed": 0, "acquire": 1, "release": 2, "acq_rel": 3, "seq_cst": 4}
ATOMIC_OPS = {
    "add": 0,
    "sub": 1,
    "and": 2,
    "or": 3,
    "xor": 4,
    "max": 5,
    "min": 6,
    "umax": 7,
    "umin": 8,
    "xchg": 9,
    "fadd": 10,
    "fmax": 11,
    "fmin": 12,
}


class CPOL:
    """Cache-policy bits of ``buffer_load`` / ``buffer_store`` ``aux`` on gfx950 (verified in the
    generated ISA). Scope bits: workgroup = SC0, agent = SC1, system = SC0 | SC1."""

    SC0 = 1
    NT = 2
    SC1 = 16
    WORKGROUP = SC0
    AGENT = SC1
    SYSTEM = SC0 | SC1


class SG:
    """Instruction classes for ``sched_barrier`` / ``sched_group_barrier`` masks."""

    NONE = 0x0000
    ALU = 0x0001  # all non-memory, non-side-effect instructions
    VALU = 0x0002
    SALU = 0x0004
    MFMA = 0x0008
    VMEM = 0x0010
    VMEM_READ = 0x0020
    VMEM_WRITE = 0x0040
    DS = 0x0080
    DS_READ = 0x0100
    DS_WRITE = 0x0200
    TRANS = 0x0400


def waitcnt_imm(vmcnt=None, expcnt=None, lgkmcnt=None):
    """gfx9 ``s_waitcnt`` immediate; an omitted counter is not waited on."""
    vm = 63 if vmcnt is None else vmcnt
    exp = 7 if expcnt is None else expcnt
    lgkm = 15 if lgkmcnt is None else lgkmcnt
    if not (0 <= vm <= 63 and 0 <= exp <= 7 and 0 <= lgkm <= 15):
        raise ValueError(f"s_waitcnt out of range: vmcnt={vmcnt} expcnt={expcnt} lgkmcnt={lgkmcnt}")
    return (vm & 0xF) | (exp << 4) | (lgkm << 8) | ((vm >> 4) << 14)


# ---------------------------------------------------------------- matrix


def mfma(shape, dtype, a, b, c, cbsz=0, abid=0, blgp=0, *, loc: Location = UNKNOWN_LOC):
    """``v_mfma_<d>_<shape>_<dtype>``: returns ``c + a @ b`` for one wave. ``MFMA`` lists the
    (shape, dtype) pairs with their operand types; layouts are in :class:`MfmaEntry`."""
    try:
        e = MFMA[(shape, dtype)]
    except KeyError:
        raise ValueError(f"unsupported MFMA {shape} {dtype}; known: {sorted(MFMA)}") from None
    return call_llvm_pure_intrin(e.intrinsic, a, b, c, cbsz, abid, blgp, ty=e.c_ty, loc=loc)


def mfma_scale(
    shape,
    a,
    b,
    c,
    scale_a,
    scale_b,
    fmt_a="fp4",
    fmt_b="fp4",
    opsel_a=0,
    opsel_b=0,
    *,
    loc: Location = UNKNOWN_LOC,
):
    """``v_mfma_scale_f32_<shape>_f8f6f4``: ``c + (a * 2^(scale_a-127)) @ (b * 2^(scale_b-127))``
    for one wave. 16x16x128 per lane l: A row l%16, K (l//16)*32 .. +32 (fp4: an int32x4, element
    2j in the low nibble of byte j); Bt col l%16, same K; D as 16x16x32; ``scale_*`` is a 32-bit
    value whose byte ``opsel_*`` is the E8M0 scale of the lane's 32-element K block."""
    try:
        intrin, c_ty = MFMA_SCALE[shape]
    except KeyError:
        raise ValueError(f"unsupported scaled MFMA {shape}; known: {sorted(MFMA_SCALE)}") from None
    return call_llvm_pure_intrin(
        intrin,
        a,
        b,
        c,
        MX_FORMAT[fmt_a],
        MX_FORMAT[fmt_b],
        opsel_a,
        scale_a,
        opsel_b,
        scale_b,
        ty=c_ty,
        loc=loc,
    )


def mfma_scale_acc(
    shape,
    a,
    b,
    c,
    scale_a,
    scale_b,
    fmt_a="fp4",
    fmt_b="fp4",
    opsel_a=0,
    opsel_b=0,
    wait=False,
    guard=2,
    *,
    loc: Location = UNKNOWN_LOC,
):
    """``mfma_scale`` that accumulates in place: inline asm with the accumulator tied to the
    result in AGPRs. LLVM selects ``v_mfma_scale_*`` only with dst != srcC, so a kernel holding
    many accumulators needs a second register set and spills / copies them (I-027); aiter's
    hand-written kernels accumulate in place like this. Operand layouts as ``mfma_scale``.

    LLVM's hazard recognizer does not see inside the asm, in either direction:

    - Before: an operand written by a VALU (a scale computed in registers, or LLVM's own
      ``v_accvgpr_mov`` copy of the accumulator) needs 2 wait states before an MFMA reads it.
      ``guard`` wait states (``s_nop guard-1``) precede the MFMA inside the asm; 2 covers
      VALU producers. A different MFMA opcode writing the accumulator right before needs up
      to 6 (a 4-pass XDL op); ``guard=0`` drops the padding when the schedule provides it.
    - After: the result must not be read outside an MFMA (e.g. ``v_accvgpr_read``) until the
      MFMA has written it back. ``wait=True`` appends the wait inside the same asm block (a
      separate ``s_nop`` asm statement may be reordered).

    ``tools/rocm/analysis/isacheck.py`` (TIRx-harness) reports both kinds in the final ISA."""
    if not 0 <= guard <= 8:
        raise ValueError(f"guard must be 0..8 wait states, got {guard}")
    try:
        _, c_ty = MFMA_SCALE[shape]
    except KeyError:
        raise ValueError(f"unsupported scaled MFMA {shape}; known: {sorted(MFMA_SCALE)}") from None
    text = (
        f"v_mfma_scale_f32_{shape}_f8f6f4 $0, $1, $2, $0, $3, $4 "
        f"op_sel:[{opsel_a & 1},{opsel_b & 1},0] op_sel_hi:[{opsel_a >> 1},{opsel_b >> 1},0] "
        f"cbsz:{MX_FORMAT[fmt_a]} blgp:{MX_FORMAT[fmt_b]}"
    )
    if guard:
        text = f"s_nop {guard - 1}\n\t" + text
    if wait:
        text += "\n\ts_nop 7\n\ts_nop 7\n\ts_nop 7\n\ts_nop 7"
    return asm(
        text, "=a,v,v,v,v,0", a, b, scale_a, scale_b, c, ty=c_ty, side_effects=False, loc=loc
    )


# ---------------------------------------------------------------- memory


def global_load_lds(src, lds, size=16, offset=0, aux=0, *, loc: Location = UNKNOWN_LOC):
    """``global_load_lds_dword{,x2,x3,x4}``: each lane copies ``size`` bytes from its global
    address ``src`` to ``lds + offset + lane * size`` without going through VGPRs.
    ``lds`` must be wave-uniform (it is placed in M0). Completion is tracked by vmcnt."""
    if size not in (1, 2, 4, 12, 16):
        raise ValueError(f"global_load_lds size must be 1, 2, 4, 12 or 16 bytes, got {size}")
    return call_llvm_intrin(
        "llvm.amdgcn.global.load.lds", src, lds, size, offset, aux, ty="void", loc=loc
    )


def buffer_load_lds(
    base,
    num_records,
    lds,
    voffset,
    soffset=0,
    size=16,
    offset=0,
    aux=0,
    *,
    loc: Location = UNKNOWN_LOC,
):
    """``buffer_load_dword{,x2,x3,x4} ... lds`` on a raw buffer resource over
    ``[base, base + num_records)``: lane i copies ``size`` bytes from
    ``base + voffset_i + soffset + offset`` to ``lds + offset + i * size``.

    Unlike ``global_load_lds`` the per-lane address is a 32-bit ``voffset`` (it can stay
    loop-invariant) and the moving part goes into the uniform ``soffset``; the resource
    itself is built once and lives in SGPRs. Out-of-range lanes read zero."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    if size not in (1, 2, 4, 12, 16):
        raise ValueError(f"buffer_load_lds size must be 1, 2, 4, 12 or 16 bytes, got {size}")
    return call_intrin(
        "tirx.amdgcn_buffer_load_lds",
        base,
        num_records,
        lds,
        size,
        voffset,
        soffset,
        offset,
        aux,
        ty="void",
        loc=loc,
    )


def _scoped(scope, order, allowed, what):
    """(scope code, order code) of a load / store; scope None is a plain access."""
    if scope is None:
        if order != "relaxed":
            raise ValueError(f"{what}: an ordering needs a scope")
        return -1, 0
    if scope not in SCOPES:
        raise ValueError(f"{what}: scope must be one of {sorted(SCOPES)}, got {scope!r}")
    if order not in allowed:
        raise ValueError(f"{what}: order must be one of {allowed}, got {order!r}")
    return SCOPES[scope], ORDERS[order]


def load(ptr, ty, *, nt=False, scope=None, order="relaxed", loc: Location = UNKNOWN_LOC):
    """One load of ``ty`` from ``ptr`` (``T.address_of(buf[i])``): ``ds_read_b{32,64,128}`` for
    LDS, ``global_load_dword{,x2,x4}`` for global memory, chosen from the pointer's address space
    and the access width. ``ptr`` must be aligned to the access size (at most 16 bytes); ``nt``
    marks the access nontemporal. LLVM still inserts the waits the result's uses require.

    ``scope`` ("wavefront" / "workgroup" / "agent" / "system") makes it an atomic load at that
    scope (accesses of at most 8 bytes): on gfx950 the cache bits become ``sc0`` / ``sc1`` /
    ``sc0 sc1`` for workgroup / agent / system. ``order="acquire"`` also makes later accesses
    see what the matching release published (LLVM adds the cache invalidation)."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    scope_code, order_code = _scoped(scope, order, ("relaxed", "acquire", "seq_cst"), "load")
    return call_intrin(
        "tirx.amdgcn_load", ptr, int(bool(nt)), scope_code, order_code, ty=ty, loc=loc
    )


def store(ptr, value, *, nt=False, scope=None, order="relaxed", loc: Location = UNKNOWN_LOC):
    """One store of ``value`` to ``ptr``: ``ds_write_b*`` for LDS, ``global_store_dword*`` for
    global memory; the value's width is the access size (aligned, at most 16 bytes).

    ``scope`` / ``order`` as for :func:`load` (``order`` relaxed / release / seq_cst); a release
    store makes earlier writes visible at that scope first (LLVM adds the write-back)."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    scope_code, order_code = _scoped(scope, order, ("relaxed", "release", "seq_cst"), "store")
    return call_intrin(
        "tirx.amdgcn_store", ptr, value, int(bool(nt)), scope_code, order_code, ty="void", loc=loc
    )


def atomic(op, ptr, value, *, scope="agent", order="relaxed", loc: Location = UNKNOWN_LOC):
    """Atomic read-modify-write at ``ptr`` (global or LDS); returns the old value.

    ``op``: add / sub / and / or / xor / max / min / umax / umin / xchg on integers, fadd /
    fmax / fmin on floats. ``scope`` and ``order`` follow the LLVM AMDGPU memory model: an
    agent-scope ``release`` writes back this wave's earlier stores (``buffer_wbl2 sc1``) and an
    ``acquire`` invalidates stale cache lines (``buffer_inv sc1``), so workgroups on different
    XCDs see each other's data."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    if op not in ATOMIC_OPS:
        raise ValueError(f"atomic op must be one of {sorted(ATOMIC_OPS)}, got {op!r}")
    if scope not in SCOPES or order not in ORDERS:
        raise ValueError(f"atomic: scope {sorted(SCOPES)}, order {sorted(ORDERS)}")
    if isinstance(value, int):
        value = _const(value, "int32")
    dtype = _dtype(value)
    if op.startswith("f") != dtype.startswith("float"):
        raise ValueError(f"atomic {op} on a {dtype} value")
    return call_intrin(
        "tirx.amdgcn_atomic",
        ptr,
        value,
        ATOMIC_OPS[op],
        SCOPES[scope],
        ORDERS[order],
        ty=dtype,
        loc=loc,
    )


def atomic_cas(ptr, compare, value, *, scope="agent", order="relaxed", loc: Location = UNKNOWN_LOC):
    """Atomic compare-and-swap: store ``value`` if ``*ptr == compare``; returns the old value."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    if scope not in SCOPES or order not in ORDERS:
        raise ValueError(f"atomic_cas: scope {sorted(SCOPES)}, order {sorted(ORDERS)}")
    if isinstance(compare, int):
        compare = _const(compare, "int32")
    if isinstance(value, int):
        value = _const(value, "int32")
    return call_intrin(
        "tirx.amdgcn_atomic_cas",
        ptr,
        compare,
        value,
        SCOPES[scope],
        ORDERS[order],
        ty=_dtype(value),
        loc=loc,
    )


def fence(order="acq_rel", scope="agent", *, loc: Location = UNKNOWN_LOC):
    """Memory fence (``acquire`` / ``release`` / ``acq_rel`` / ``seq_cst``) at ``scope``."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    if scope not in SCOPES or order not in ("acquire", "release", "acq_rel", "seq_cst"):
        raise ValueError(
            "fence: order acquire / release / acq_rel / seq_cst, scope " + str(sorted(SCOPES))
        )
    return call_intrin("tirx.amdgcn_fence", SCOPES[scope], ORDERS[order], ty="void", loc=loc)


def buffer_load(base, num_records, voffset, soffset=0, *, ty, aux=0, loc: Location = UNKNOWN_LOC):
    """``buffer_load_dword{,x2,x4}`` into VGPRs on a raw buffer resource over
    ``[base, base + num_records)``: lane i reads ``ty`` at ``base + voffset_i + soffset``;
    out-of-range lanes read zero. ``aux`` holds the cache-policy bits."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    return call_intrin(
        "tirx.amdgcn_buffer_load", base, num_records, voffset, soffset, aux, ty=ty, loc=loc
    )


def buffer_store(
    base, num_records, value, voffset, soffset=0, *, aux=0, loc: Location = UNKNOWN_LOC
):
    """``buffer_store_dword{,x2,x4}`` from VGPRs on a raw buffer resource over
    ``[base, base + num_records)``; out-of-range lanes store nothing."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    return call_intrin(
        "tirx.amdgcn_buffer_store",
        base,
        num_records,
        value,
        voffset,
        soffset,
        aux,
        ty="void",
        loc=loc,
    )


# Transposing LDS reads (gfx950), measured on MI355X: each lane passes the address of a row of
# N elements (N = 4 / 8 / 16 / 16 for 16 / 8 / 4 / 6-bit elements); within each 16-lane block
# starting at lane B, lane l receives, as its element e = 0..N-1, element (l mod N) of the row
# of lane B + (16 / N) * e + (l mod 16) // N. EXEC must be all ones.


def ds_read_tr16_b64(lds, *, loc: Location = UNKNOWN_LOC):
    """``ds_read_b64_tr_b16``: transposing LDS read, 4 x 16-bit per lane (see above)."""
    return call_llvm_intrin("llvm.amdgcn.ds.read.tr16.b64", lds, ty="int16x4", loc=loc)


def ds_read_tr8_b64(lds, *, loc: Location = UNKNOWN_LOC):
    """``ds_read_b64_tr_b8``: transposing LDS read, 8 x 8-bit per lane (e.g. fp8 V^T)."""
    return call_llvm_intrin("llvm.amdgcn.ds.read.tr8.b64", lds, ty="int32x2", loc=loc)


def ds_read_tr4_b64(lds, *, loc: Location = UNKNOWN_LOC):
    """``ds_read_b64_tr_b4``: transposing LDS read, 16 x 4-bit per lane (e.g. fp4)."""
    return call_llvm_intrin("llvm.amdgcn.ds.read.tr4.b64", lds, ty="int32x2", loc=loc)


def ds_read_tr6_b96(lds, *, loc: Location = UNKNOWN_LOC):
    """``ds_read_b96_tr_b6``: transposing LDS read, 16 x 6-bit per lane (fp6). Each lane's row
    address must be 16-byte aligned (12-byte strides read wrong data)."""
    return call_llvm_intrin("llvm.amdgcn.ds.read.tr6.b96", lds, ty="int32x3", loc=loc)


# ---------------------------------------------------------------- sync / scheduling


def s_waitcnt(vmcnt=None, expcnt=None, lgkmcnt=None, *, loc: Location = UNKNOWN_LOC):
    """``s_waitcnt``: wait until at most the given numbers of operations are outstanding."""
    imm = waitcnt_imm(vmcnt, expcnt, lgkmcnt)
    return call_llvm_intrin("llvm.amdgcn.s.waitcnt", imm, ty="void", loc=loc)


def s_barrier(*, loc: Location = UNKNOWN_LOC):
    """``s_barrier``: workgroup barrier (dropped by LLVM when the workgroup is one wave)."""
    return call_llvm_intrin("llvm.amdgcn.s.barrier", ty="void", loc=loc)


def s_setprio(prio, *, loc: Location = UNKNOWN_LOC):
    """``s_setprio``: wave issue priority 0..3."""
    from tvm_tirx.tirx import const  # pylint: disable=import-outside-toplevel

    return call_llvm_intrin("llvm.amdgcn.s.setprio", const(prio, "int16"), ty="void", loc=loc)


def s_sleep(n, *, loc: Location = UNKNOWN_LOC):
    """``s_sleep``: sleep about 64 * n cycles."""
    return call_llvm_intrin("llvm.amdgcn.s.sleep", n, ty="void", loc=loc)


def sched_barrier(mask=SG.NONE, *, loc: Location = UNKNOWN_LOC):
    """Scheduler fence: only instruction classes in ``mask`` may cross it."""
    return call_llvm_intrin("llvm.amdgcn.sched.barrier", mask, ty="void", loc=loc)


def sched_group_barrier(mask, size, sync_id=0, *, loc: Location = UNKNOWN_LOC):
    """Ask the scheduler for a group of ``size`` instructions of class ``mask``; consecutive
    calls with the same ``sync_id`` form an ordered pipeline of groups."""
    return call_llvm_intrin(
        "llvm.amdgcn.sched.group.barrier", mask, size, sync_id, ty="void", loc=loc
    )


# ---------------------------------------------------------------- lanes / conversion


def _dtype(value):
    return str(value.ty.dtype)


class DPP:
    """``update_dpp`` control values (CDNA ISA "DPP_Cntl"); a row is 16 lanes."""

    WAVE_SHL1 = 0x130  # lane n <- n + 1, lane 63 -> bound_ctrl
    WAVE_ROL1 = 0x134  # lane n <- n + 1, lane 63 <- 0
    WAVE_SHR1 = 0x138  # lane n <- n - 1, lane 0 -> bound_ctrl
    WAVE_ROR1 = 0x13C  # lane n <- n - 1, lane 0 <- 63
    ROW_MIRROR = 0x140  # lane n <- 15 - (n & 15) within its row
    ROW_HALF_MIRROR = 0x141  # lane n <- 7 - (n & 7) within each 8 lanes
    ROW_BCAST15 = 0x142  # lanes n > 15 <- lane 15 of the previous row (use row_mask 0xA)
    ROW_BCAST31 = 0x143  # lanes n > 31 <- lane 31 (use row_mask 0xC)

    @staticmethod
    def quad_perm(a, b, c, d):
        """Lane 4q + i <- lane 4q + (a, b, c, d)[i]."""
        if not all(0 <= x <= 3 for x in (a, b, c, d)):
            raise ValueError("quad_perm selectors are 0..3")
        return a | (b << 2) | (c << 4) | (d << 6)

    @staticmethod
    def _row(base, n):
        if not 1 <= n <= 15:
            raise ValueError(f"row shift / rotate amount must be 1..15, got {n}")
        return base + n

    @staticmethod
    def row_shl(n):
        """Lane n <- n + k within its row; the last k lanes of a row get bound_ctrl."""
        return DPP._row(0x100, n)

    @staticmethod
    def row_shr(n):
        """Lane n <- n - k within its row; the first k lanes of a row get bound_ctrl."""
        return DPP._row(0x110, n)

    @staticmethod
    def row_ror(n):
        """Lane n <- (n - k) mod 16 within its row (rotate right)."""
        return DPP._row(0x120, n)


def update_dpp(
    old, src, ctrl, row_mask=0xF, bank_mask=0xF, bound_ctrl=False, *, loc: Location = UNKNOWN_LOC
):
    """``v_mov_b32_dpp``: each lane reads ``src`` from the lane ``ctrl`` (``DPP``) selects.

    Lanes of rows / banks masked off by ``row_mask`` / ``bank_mask`` keep ``old``; a lane whose
    source lane is out of range gets 0 with ``bound_ctrl``, else keeps ``old``. 32-bit values.
    """
    from tvm_tirx.tirx import const  # pylint: disable=import-outside-toplevel

    return call_llvm_intrin(
        "llvm.amdgcn.update.dpp",
        old,
        src,
        ctrl,
        row_mask,
        bank_mask,
        const(bool(bound_ctrl), "bool"),
        ty=_dtype(src),
        loc=loc,
    )


def ds_bpermute(addr, value, *, loc: Location = UNKNOWN_LOC):
    """``ds_bpermute_b32`` (pull): lane i gets ``value`` of lane ``addr_i / 4`` (mod 64).

    Uses the LDS crossbar but no LDS memory; tracked by lgkmcnt. 32-bit values.
    """
    return call_llvm_intrin("llvm.amdgcn.ds.bpermute", addr, value, ty=_dtype(value), loc=loc)


def ds_permute(addr, value, *, loc: Location = UNKNOWN_LOC):
    """``ds_permute_b32`` (push): lane i writes its ``value`` to lane ``addr_i / 4``."""
    return call_llvm_intrin("llvm.amdgcn.ds.permute", addr, value, ty=_dtype(value), loc=loc)


def ds_swizzle(value, pattern, *, loc: Location = UNKNOWN_LOC):
    """``ds_swizzle_b32`` with an immediate ``pattern`` (CDNA ISA DS_SWIZZLE_B32): bit 15 set =
    full permute within groups of 4 lanes; clear = ``((lane & and) | or) ^ xor`` within groups of
    32, with and/or/xor masks in bits [4:0] / [9:5] / [14:10]. See ``swizzle_bitmask``."""
    return call_llvm_intrin("llvm.amdgcn.ds.swizzle", value, pattern, ty=_dtype(value), loc=loc)


def swizzle_bitmask(and_mask=0x1F, or_mask=0, xor_mask=0):
    """``ds_swizzle`` pattern of the 32-lane bitmask mode (e.g. ``xor_mask=1``: swap neighbours)."""
    if not all(0 <= m <= 0x1F for m in (and_mask, or_mask, xor_mask)):
        raise ValueError("swizzle masks are 5-bit")
    return and_mask | (or_mask << 5) | (xor_mask << 10)


def permlane16_swap(a, b, fi=False, bound_ctrl=False, *, loc: Location = UNKNOWN_LOC):
    """``v_permlane16_swap_b32`` (gfx950): the odd rows (16 lanes) of ``a`` swap with the even
    rows of ``b``; returns the new ``(a, b)`` as a 2-vector."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    return call_intrin(
        "tirx.amdgcn_permlane_swap",
        a,
        b,
        16,
        int(bool(fi)),
        int(bool(bound_ctrl)),
        ty=f"{_dtype(a)}x2",
        loc=loc,
    )


def permlane32_swap(a, b, fi=False, bound_ctrl=False, *, loc: Location = UNKNOWN_LOC):
    """``v_permlane32_swap_b32`` (gfx950): lanes 32..63 of ``a`` swap with lanes 0..31 of
    ``b``; returns the new ``(a, b)`` as a 2-vector."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    return call_intrin(
        "tirx.amdgcn_permlane_swap",
        a,
        b,
        32,
        int(bool(fi)),
        int(bool(bound_ctrl)),
        ty=f"{_dtype(a)}x2",
        loc=loc,
    )


def readlane(value, lane, *, loc: Location = UNKNOWN_LOC):
    """``v_readlane_b32``: ``value`` of lane ``lane`` (uniform), as a uniform value."""
    return call_llvm_intrin("llvm.amdgcn.readlane", value, lane, ty=_dtype(value), loc=loc)


def writelane(value, lane, old, *, loc: Location = UNKNOWN_LOC):
    """``v_writelane_b32``: ``old`` with lane ``lane`` replaced by the uniform ``value``."""
    return call_llvm_intrin("llvm.amdgcn.writelane", value, lane, old, ty=_dtype(old), loc=loc)


def exp2(x, *, loc: Location = UNKNOWN_LOC):
    """``v_exp_f32``: 2^x (hardware approximation, ~1 ulp)."""
    return call_llvm_pure_intrin("llvm.amdgcn.exp2", x, ty=_dtype(x), loc=loc)


def log2(x, *, loc: Location = UNKNOWN_LOC):
    """``v_log_f32``: log2(x) (hardware approximation)."""
    return call_llvm_pure_intrin("llvm.amdgcn.log", x, ty=_dtype(x), loc=loc)


def rcp(x, *, loc: Location = UNKNOWN_LOC):
    """``v_rcp_f32``: 1/x (hardware approximation, ~1 ulp)."""
    return call_llvm_pure_intrin("llvm.amdgcn.rcp", x, ty=_dtype(x), loc=loc)


def rsq(x, *, loc: Location = UNKNOWN_LOC):
    """``v_rsq_f32``: 1/sqrt(x) (hardware approximation)."""
    return call_llvm_pure_intrin("llvm.amdgcn.rsq", x, ty=_dtype(x), loc=loc)


def readfirstlane(value, *, loc: Location = UNKNOWN_LOC):
    """``v_readfirstlane_b32``: the value of the first active lane, as a uniform value."""
    return call_llvm_intrin("llvm.amdgcn.readfirstlane", value, ty="int32", loc=loc)


def cvt_pk_bf16_f32(lo, hi, *, loc: Location = UNKNOWN_LOC):
    """``v_cvt_pk_bf16_f32``: round two f32 to bf16 (RNE) and pack them, ``lo`` in bits 15:0.

    An LLVM ``fptrunc`` rather than inline asm, so LLVM schedules it and inserts the waits an
    MFMA reading the result needs."""
    from tvm_tirx.tirx.op import call_intrin  # pylint: disable=import-outside-toplevel

    return call_intrin("tirx.amdgcn_cvt_pk_bf16_f32", lo, hi, ty="int32", loc=loc)


def perm(a, b, sel, *, loc: Location = UNKNOWN_LOC):
    """``v_perm_b32``: byte i of the result is byte ``sel_i`` (byte i of ``sel``) of the 8 bytes
    ``{a, b}``, ``b`` being bytes 0..3 and ``a`` bytes 4..7. Selector 12 gives 0x00, 13 and
    above 0xff, 8 / 9 / 10 / 11 the sign of ``b``'s byte 1 / 3 and ``a``'s byte 1 / 3."""
    return call_llvm_pure_intrin("llvm.amdgcn.perm", a, b, sel, ty="int32", loc=loc)


_FP8_FORMATS = ("fp8", "bf8")


def _fp8_format(fmt):
    if fmt not in _FP8_FORMATS:
        raise ValueError(f"fmt must be one of {_FP8_FORMATS}, got {fmt!r}")
    return fmt


def cvt_scalef32_pk_fp8_f32(
    a, b, scale, old=None, hi=False, fmt="fp8", *, loc: Location = UNKNOWN_LOC
):
    """``v_cvt_scalef32_pk_{fp8,bf8}_f32``: ``a / scale`` and ``b / scale`` rounded to fp8
    (e4m3fn) or bf8 (e5m2), nearest even; out of range gives NaN (fp8) / inf (bf8), no
    saturation. The two bytes (``a`` low) replace 16-bit word ``hi`` of ``old`` (default 0);
    returns the int32. ``scale`` is an f32, e.g. an MX block scale 2^e."""
    from tvm_tirx.ir.prim import Broadcast  # pylint: disable=import-outside-toplevel
    from tvm_tirx.tirx.op import reinterpret  # pylint: disable=import-outside-toplevel

    old16 = Broadcast(_const(0, "int16"), 2) if old is None else reinterpret(old, ty="int16x2")
    out = call_llvm_pure_intrin(
        f"llvm.amdgcn.cvt.scalef32.pk.{_fp8_format(fmt)}.f32",
        old16,
        a,
        b,
        scale,
        _const(bool(hi), "bool"),
        ty="int16x2",
        loc=loc,
    )
    return reinterpret(out, ty="int32", loc=loc)


def cvt_scalef32_pk_f32_fp8(src, scale, hi=False, fmt="fp8", *, loc: Location = UNKNOWN_LOC):
    """``v_cvt_scalef32_pk_f32_{fp8,bf8}``: the two fp8 / bf8 bytes of 16-bit word ``hi`` of the
    int32 ``src``, times ``scale``, as a float32x2 (low byte first)."""
    return call_llvm_pure_intrin(
        f"llvm.amdgcn.cvt.scalef32.pk.f32.{_fp8_format(fmt)}",
        src,
        scale,
        _const(bool(hi), "bool"),
        ty="float32x2",
        loc=loc,
    )


def cvt_scalef32_pk_fp4_f32(a, b, scale, old=None, byte=0, *, loc: Location = UNKNOWN_LOC):
    """``v_cvt_scalef32_pk_fp4_f32``: ``a / scale`` and ``b / scale`` rounded to fp4 (e2m1,
    nearest even, saturating at +-6) into byte ``byte`` (0..3) of ``old`` (default 0), ``a``
    in the low nibble; returns the int32."""
    if byte not in (0, 1, 2, 3):
        raise ValueError(f"byte must be 0..3, got {byte}")
    return call_llvm_pure_intrin(
        "llvm.amdgcn.cvt.scalef32.pk.fp4.f32",
        _const(0, "int32") if old is None else old,
        a,
        b,
        scale,
        _const(byte, "int32"),
        ty="int32",
        loc=loc,
    )


def cvt_scalef32_pk_f32_fp4(src, scale, byte=0, *, loc: Location = UNKNOWN_LOC):
    """``v_cvt_scalef32_pk_f32_fp4``: the two fp4 values in byte ``byte`` of the int32 ``src``
    (low nibble first), times ``scale``, as a float32x2."""
    if byte not in (0, 1, 2, 3):
        raise ValueError(f"byte must be 0..3, got {byte}")
    return call_llvm_pure_intrin(
        "llvm.amdgcn.cvt.scalef32.pk.f32.fp4",
        src,
        scale,
        _const(byte, "int32"),
        ty="float32x2",
        loc=loc,
    )


def asm(text, constraints, *args, ty="void", side_effects=True, loc: Location = UNKNOWN_LOC):
    """Inline assembly escape hatch (``$0``.. operands; AMDGPU constraints ``v``/``s``/``a``)."""
    return call_llvm_inline_asm(text, constraints, *args, ty=ty, side_effects=side_effects, loc=loc)


__all__ = [
    "DPP",
    "MFMA",
    "MFMA_SCALE",
    "MX_FORMAT",
    "SG",
    "asm",
    "buffer_load",
    "buffer_load_lds",
    "buffer_store",
    "cvt_pk_bf16_f32",
    "cvt_scalef32_pk_f32_fp4",
    "cvt_scalef32_pk_f32_fp8",
    "cvt_scalef32_pk_fp4_f32",
    "cvt_scalef32_pk_fp8_f32",
    "ds_bpermute",
    "ds_permute",
    "ds_read_tr16_b64",
    "ds_swizzle",
    "exp2",
    "global_load_lds",
    "load",
    "log2",
    "mfma",
    "mfma_scale",
    "mfma_scale_acc",
    "perm",
    "permlane16_swap",
    "permlane32_swap",
    "rcp",
    "readfirstlane",
    "readlane",
    "rsq",
    "s_barrier",
    "s_setprio",
    "s_sleep",
    "s_waitcnt",
    "sched_barrier",
    "sched_group_barrier",
    "store",
    "swizzle_bitmask",
    "update_dpp",
    "waitcnt_imm",
    "writelane",
]
