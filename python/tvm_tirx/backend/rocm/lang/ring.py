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
issues, so a wait covers exactly the loads it needs instead of ``vmcnt(0)``.

Stages are selected at trace time (the stage loop is unrolled in Python): each slot is its
own LDS allocation, which LLVM needs to tell a DMA into one slot from a read of another --
with one allocation it waits for every outstanding DMA before each LDS read.

A slot may consist of **regions** filled and released independently: a region of stage k is
refilled with stage k + num_slots as soon as a barrier has passed since its last read, not
when the whole slot is done. Parts of a stage that are consumed at different times can thus
be refilled at different times, which lengthens the DMA lookahead of the early parts without
adding slots.

The ring checks both directions of the protocol at trace time, from the order of barriers
(``sync``) and reads:

- ``read`` of a region raises unless a ``sync`` whose wait covered that region's loads came
  after they were issued (a missing wait);
- ``issued`` of a region raises unless a barrier came after the last ``read`` of the stage
  that held it (overwriting LDS another wave may still read).

Usage, prefetch distance 1 on two whole slots::

    ring = LdsRing([(As0, Bs0), (As1, Bs1)])
    issue_dmas(stage=0, bufs=ring.slot(0)); ring.issued(0, dmas)
    for k in range(KT):                       # Python loop: unrolled at trace time
        As, Bs = ring.acquire(k)              # s_waitcnt vmcnt(n) + s_barrier
        if k + 1 < KT:
            issue_dmas(k + 1, ring.slot(k + 1)); ring.issued(k + 1, dmas)
        ... ds_read from As / Bs, MFMAs ...

Two regions per slot, refilled at two barriers per stage::

    ring = LdsRing([{"a": X0a, "b": X0b}, {"a": X1a, "b": X1b}], regions=("a", "b"))
    ...                                       # stages 0 and 1 issued, (0, "a") read
    for k in range(KT):
        ring.sync((k, "b"))                   # Y_k: (k, "a") was read before this barrier
        refill(k + 2, "a")
        use(ring.read(k, "b"))
        ring.sync((k + 1, "a"))               # X_k: (k, "b") was read before this barrier
        refill(k + 2, "b")
        use(ring.read(k + 1, "a"))
"""

from __future__ import annotations

from tvm_tirx.backend.rocm.script import AmdgcnNamespace as _amdgcn

VMCNT_MAX = 63
_WHOLE = None  # the region name of a ring without regions


class LdsRing:
    """``len(slots)`` LDS stages.

    ``slots[i]`` is the buffer (or tuple of buffers) of slot i, or, with ``regions``, a dict
    mapping each region name to its buffer(s).
    """

    def __init__(self, slots, regions=None):
        if len(slots) < 2:
            raise ValueError("an LDS ring needs at least two slots")
        self.slots = list(slots)
        self.num_slots = len(self.slots)
        self.regions = tuple(regions) if regions is not None else (_WHOLE,)
        if regions is not None:
            for i, slot in enumerate(self.slots):
                if not isinstance(slot, dict) or set(slot) != set(self.regions):
                    raise ValueError(f"slot {i} must map exactly the regions {self.regions}")
        self._log = []  # program-order vector-memory loads: ((stage, region) or None, count)
        self._epoch = 0  # number of barriers emitted through the ring
        self._covered = {}  # (stage, region) -> epoch of the sync that covered its loads
        self._last_read = {}  # (stage, region) -> epoch of its last read

    def _key(self, stage, region):
        if region not in self.regions:
            raise ValueError(f"unknown region {region!r}; regions are {self.regions}")
        return (stage, region)

    def _default_region(self, region):
        if region is None and self.regions != (_WHOLE,):
            raise ValueError(f"this ring has regions {self.regions}: name one")
        return region

    def slot(self, stage, region=None):
        """The buffer(s) holding ``stage`` (a trace-time integer), or one region of it."""
        slot = self.slots[stage % self.num_slots]
        if self.regions == (_WHOLE,):
            return slot
        return slot if region is None else slot[self._key(stage, region)[1]]

    def issued(self, stage, loads, region=None):
        """Record ``loads`` vector-memory loads just issued to fill ``stage`` (``region``).

        Raises if a wave may still be reading the region: refilling it overwrites the stage
        ``stage - num_slots``, whose last read must precede a barrier.
        """
        key = self._key(stage, self._default_region(region))
        old = (stage - self.num_slots, key[1])
        last = self._last_read.get(old)
        if last is not None and last >= self._epoch:
            where = f"stage {old[0]}" + (f" region {old[1]!r}" if old[1] is not None else "")
            raise ValueError(
                f"filling stage {stage} overwrites {where}, which was read after the last "
                f"barrier; refill it after the next sync()"
            )
        self._covered.pop(key, None)
        self._log.append((key, int(loads)))

    def other_loads(self, loads):
        """Record ``loads`` vector-memory loads that are not part of the ring (they count
        toward vmcnt like any other load: e.g. operands loaded straight into VGPRs)."""
        self._log.append((None, int(loads)))

    def outstanding_after(self, stage, region=None):
        """Loads issued after the last load of ``stage`` (``region``): the vmcnt covering it.

        For a ring with regions and ``region=None``, the stage's last load in any region.
        """
        if region is None and self.regions != (_WHOLE,):
            keys = {(stage, r) for r in self.regions}
        else:
            keys = {self._key(stage, region)}
        last = max((i for i, (k, _) in enumerate(self._log) if k in keys), default=None)
        if last is None:
            raise ValueError(f"stage {stage} was never issued")
        return sum(n for _, n in self._log[last + 1 :])

    def _vmcnt(self, keys):
        return min(min(self.outstanding_after(s, r) for s, r in keys), VMCNT_MAX)

    def _keys(self, items):
        keys = []
        for item in items:
            stage, region = item if isinstance(item, tuple) else (item, None)
            if region is None and self.regions != (_WHOLE,):
                keys += [(stage, r) for r in self.regions]
            else:
                keys.append(self._key(stage, region))
        return keys

    def wait(self, *items):
        """``s_waitcnt vmcnt(n)`` covering this wave's loads of every ``stage`` or
        ``(stage, region)`` in ``items`` (no barrier: other waves' loads are not covered)."""
        _amdgcn.s_waitcnt(vmcnt=self._vmcnt(self._keys(items)))

    def sync(self, *items, barrier=True):
        """Wait for every ``stage`` / ``(stage, region)`` in ``items``, then ``s_barrier``.

        Afterwards those regions may be read by any wave, and regions last read before this
        barrier may be refilled. With no items: a plain barrier (no wait). ``barrier=False``
        is for single-wave workgroups, where LLVM drops ``s_barrier`` anyway.
        """
        keys = self._keys(items)
        if keys:
            _amdgcn.s_waitcnt(vmcnt=self._vmcnt(keys))
        if barrier:
            _amdgcn.s_barrier()
        self._epoch += 1
        for key in keys:
            self._covered[key] = self._epoch

    def read(self, stage, region=None):
        """Mark ``stage`` (``region``) as read from here on; return its buffer(s).

        Raises if no ``sync`` covered its loads since they were issued.
        """
        for key in self._keys([(stage, region)]):
            if key not in self._covered:
                where = f"stage {key[0]}" + (f" region {key[1]!r}" if key[1] is not None else "")
                raise ValueError(f"{where} is read before a sync() covered its loads")
            self._last_read[key] = self._epoch
        return self.slot(stage, region)

    def acquire(self, stage, region=None, *, barrier=True):
        """``sync`` then ``read``: wait until ``stage`` (``region``) is in LDS for the whole
        workgroup and return its buffer(s)."""
        self.sync((stage, region), barrier=barrier)
        return self.read(stage, region)


__all__ = ["LdsRing"]
