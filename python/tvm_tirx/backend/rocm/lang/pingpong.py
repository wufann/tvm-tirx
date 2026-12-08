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
"""Two wave groups taking turns between memory and compute phases ("ping-pong").

The CDNA counterpart of CUDA's producer / consumer warp specialization (HipKittens' 8-wave
schedule): the workgroup's waves form two groups that run the same program offset by one
phase. Every phase ends with ``s_barrier``; group 1 passes one extra barrier before its first
phase and group 0 one after its last, so between two barriers one group runs a memory phase
while the other runs a compute phase. A compute phase raises the wave priority
(``s_setprio``) so the group issuing MFMAs wins the issue arbitration.

With ``num_waves = 8`` and ``group = wave_id // 4``, waves ``i`` and ``i + 4`` share SIMD
``i % 4``: every SIMD holds one wave of each group, so the MFMA pipe of each SIMD alternates
between them.

``PingPong`` emits the group branch, the barriers and the priorities; the phases themselves
are the program's. Its trace-time checks cover the barrier pairing: both groups must emit the
same sequence of phases (the program may specialize on the group, e.g. which buffer it reads,
but not on how many barriers it passes), and the phases must alternate between memory and
compute. Barriers inside a phase -- ``s_barrier`` or ``LdsRing.sync`` -- break the pairing;
end a phase instead. A phase sequence inside a runtime loop must have an even length (the loop
back edge joins its last phase to its first) and both groups must run the loop equally often.

Usage (``txl``)::

    pp = txl.rocm.PingPong(txl.wave_id(), num_waves=8)

    def program(group):                       # traced once per group, group = 0 or 1
        with txl.serial(KT) as k:
            with pp.memory(lgkmcnt=0):        # ds_reads / DMAs of step k, then wait + barrier
                read_fragments(k, group)
            with pp.compute():                # s_setprio 1, MFMAs, s_setprio 0, barrier
                mfmas(k, group)

    pp.run(program)
"""

from __future__ import annotations

import contextlib

from tvm_tirx.backend.rocm.script import AmdgcnNamespace as _amdgcn
from tvm_tirx.script import tirx as T

MEMORY = "memory"
COMPUTE = "compute"


class PingPong:
    """Ping-pong schedule of ``num_waves`` waves in two groups of ``num_waves // 2``.

    ``wave_id`` is the wave index expression (``txl.wave_id()``, ``threadIdx.x // 64``); group
    ``g`` holds waves ``[g * num_waves // 2, (g + 1) * num_waves // 2)``. ``prio`` is the
    ``s_setprio`` level of compute phases (``None``: no priority changes).
    """

    def __init__(self, wave_id, num_waves, *, prio=1):
        if num_waves < 2 or num_waves % 2:
            raise ValueError(f"ping-pong needs an even number of waves, got {num_waves}")
        if prio is not None and not 0 <= prio <= 3:
            raise ValueError(f"s_setprio levels are 0..3, got {prio}")
        self.wave_id = wave_id
        self.num_waves = num_waves
        self.group_size = num_waves // 2
        self.prio = prio
        self.group = None  # the group being traced inside run(): 0 / 1, or group_of()
        self._phases = None  # phase kinds traced for the current group
        self._in_phase = None

    def group_of(self):
        """The runtime group of the executing wave: ``wave_id // (num_waves // 2)``."""
        return self.wave_id // self.group_size

    def wave_in_group(self):
        """The executing wave's index within its group (``0 .. num_waves // 2 - 1``)."""
        return self.wave_id % self.group_size

    def _phase(self, kind):
        if self._phases is None:
            raise ValueError(f"pp.{kind}() is only valid inside the body passed to pp.run()")
        if self._in_phase is not None:
            raise ValueError(f"pp.{kind}() inside a {self._in_phase} phase: phases do not nest")
        if self._phases and self._phases[-1] == kind:
            raise ValueError(
                f"two {kind} phases in a row: with one group a phase behind, both groups would "
                f"run {kind} at once; merge them or put a {_other(kind)} phase in between"
            )
        self._phases.append(kind)
        self._in_phase = kind

    @staticmethod
    def _wait(vmcnt, lgkmcnt):
        if vmcnt is not None or lgkmcnt is not None:
            _amdgcn.s_waitcnt(vmcnt=vmcnt, lgkmcnt=lgkmcnt)

    @contextlib.contextmanager
    def memory(self, *, vmcnt=None, lgkmcnt=None):
        """A memory phase: the body, then ``s_waitcnt`` (if ``vmcnt`` / ``lgkmcnt`` is given)
        and ``s_barrier``. LDS writes a later phase reads need ``lgkmcnt=0`` here."""
        self._phase(MEMORY)
        try:
            yield
        finally:
            self._in_phase = None
        self._wait(vmcnt, lgkmcnt)
        _amdgcn.s_barrier()

    @contextlib.contextmanager
    def compute(self, *, vmcnt=None, lgkmcnt=None):
        """A compute phase: ``s_setprio(prio)``, the body, ``s_setprio(0)``, then the optional
        wait and ``s_barrier``."""
        self._phase(COMPUTE)
        if self.prio:
            _amdgcn.s_setprio(self.prio)
        try:
            yield
        finally:
            self._in_phase = None
        if self.prio:
            _amdgcn.s_setprio(0)
        self._wait(vmcnt, lgkmcnt)
        _amdgcn.s_barrier()

    def _trace(self, group, body):
        self.group, self._phases = group, []
        try:
            body(group)
            return self._phases
        finally:
            self.group, self._phases, self._in_phase = None, None, None

    def run(self, body, *, per_group=True):
        """Emit ``if group == 0: body(0); s_barrier  else: s_barrier; body(1)``.

        ``body(group)`` is traced twice, once per group (``group`` is a Python int), and must
        open its phases with ``memory()`` / ``compute()``. Returns the phase sequence.

        ``per_group=False`` traces ``body`` once with ``group`` the runtime expression
        ``group_of()`` and emits ``if group == 1: s_barrier; body; if group == 0: s_barrier``:
        one copy of the main loop for both groups (half the code, and register allocation
        sees one loop instead of two), at the price of making every group difference a
        runtime value (waits, which must be static, then have to suit both groups).
        """
        if not per_group:
            group = self.group_of()
            with T.if_(group == 1), T.then_():
                _amdgcn.s_barrier()  # group 1's lead: it starts one phase behind
            phases = self._trace(group, body)
            with T.if_(group == 0), T.then_():
                _amdgcn.s_barrier()  # group 0's tail: pairs with group 1's lead
            if not phases:
                raise ValueError("the ping-pong body opened no phase")
            return phases
        with T.if_(self.group_of() == 0):
            with T.then_():
                first = self._trace(0, body)
                _amdgcn.s_barrier()  # group 0's tail: pairs with group 1's lead
            with T.else_():
                _amdgcn.s_barrier()  # group 1's lead: it starts one phase behind
                second = self._trace(1, body)
        if first != second:
            raise ValueError(
                f"the groups' phase sequences differ, so their barriers do not pair up: "
                f"group 0 {first}, group 1 {second}"
            )
        if not first:
            raise ValueError("the ping-pong body opened no phase")
        return first


def _other(kind):
    return COMPUTE if kind == MEMORY else MEMORY


__all__ = ["PingPong"]
