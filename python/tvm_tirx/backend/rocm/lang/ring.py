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
"""Multi-stage LDS ring filled by DMA, with vmcnt accounting done at trace time.

The CUDA pipelines track stage readiness with mbarrier phases. On CDNA a stage filled by
``buffer_load ... lds`` / ``global_load_lds`` is ready once this wave's loads have retired
(``s_waitcnt vmcnt``: vector loads retire in order) and every other wave's have too
(``s_barrier``). ``LdsRing`` records, in program order, every vector-memory load the wave
issues, so ``acquire`` can emit the loosest ``vmcnt`` that still covers the stage instead of
``vmcnt(0)``.

Stages are selected at trace time (the stage loop is unrolled in Python): each slot is its
own LDS allocation, which LLVM needs to tell a DMA into one slot from a read of another --
with one allocation it waits for every outstanding DMA before each LDS read.

Usage, prefetch distance 1 on two slots::

    ring = LdsRing([(As0, Bs0), (As1, Bs1)])
    issue_dmas(stage=0, bufs=ring.slot(0)); ring.issued(0, dmas)
    for k in range(KT):                       # Python loop: unrolled at trace time
        As, Bs = ring.acquire(k)              # s_waitcnt vmcnt(n) + s_barrier
        if k + 1 < KT:
            issue_dmas(k + 1, ring.slot(k + 1)); ring.issued(k + 1, dmas)
        ... ds_read from As / Bs, MFMAs ...
"""

from __future__ import annotations

from tvm_tirx.backend.rocm.script import AmdgcnNamespace as _amdgcn

VMCNT_MAX = 63


class LdsRing:
    """``len(slots)`` LDS stages; ``slots[i]`` is the buffer (or tuple of buffers) of slot i."""

    def __init__(self, slots):
        if len(slots) < 2:
            raise ValueError("an LDS ring needs at least two slots")
        self.slots = list(slots)
        self.num_slots = len(self.slots)
        self._log = []  # program-order vector-memory loads: (stage or None, count)
        self._acquired = -1

    def slot(self, stage):
        """The buffer(s) holding ``stage`` (a trace-time integer)."""
        return self.slots[stage % self.num_slots]

    def issued(self, stage, loads):
        """Record ``loads`` vector-memory loads just issued to fill ``stage``.

        Raises if the slot may still be read: refilling ``stage`` overwrites the slot of
        ``stage - num_slots``, which every wave has finished reading only once a barrier
        after that stage has passed -- i.e. ``stage - num_slots < acquired stage``.
        """
        if stage >= self.num_slots and stage - self.num_slots >= self._acquired:
            raise ValueError(
                f"filling stage {stage} would overwrite stage {stage - self.num_slots}'s slot "
                f"before a barrier after it (last acquired stage: {self._acquired}); "
                f"acquire at least stage {stage - self.num_slots + 1} first"
            )
        self._log.append((stage, int(loads)))

    def other_loads(self, loads):
        """Record ``loads`` vector-memory loads that are not part of the ring (they count
        toward vmcnt like any other load: e.g. operands loaded straight into VGPRs)."""
        self._log.append((None, int(loads)))

    def outstanding_after(self, stage):
        """Loads issued after the last load of ``stage``: the vmcnt that covers it."""
        last = max((i for i, (s, _) in enumerate(self._log) if s == stage), default=None)
        if last is None:
            raise ValueError(f"stage {stage} was never issued")
        return sum(n for _, n in self._log[last + 1 :])

    def wait(self, stage):
        """``s_waitcnt vmcnt(n)`` for this wave's loads of ``stage`` (no barrier)."""
        _amdgcn.s_waitcnt(vmcnt=min(self.outstanding_after(stage), VMCNT_MAX))

    def acquire(self, stage, *, barrier=True):
        """Wait until ``stage`` is in LDS for the whole workgroup; return its buffer(s)."""
        if stage < self._acquired:
            raise ValueError(f"stages are acquired in order: {stage} after {self._acquired}")
        self.wait(stage)
        if barrier:
            _amdgcn.s_barrier()
        self._acquired = stage
        return self.slot(stage)


__all__ = ["LdsRing"]
