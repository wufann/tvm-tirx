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
"""Instruction-interleaving schedules expressed as ``sched_group_barrier`` sequences.

The LLVM AMDGPU scheduler honours ``sched_group_barrier(mask, n, sync_id)`` pipelines: groups
with the same ``sync_id`` are filled in order from the instructions of the scheduling region.
``interleave`` writes the common "N MFMAs, then one filler" shape used by hand-scheduled CDNA
GEMMs (aiter, hipBLASLt), spreading the MFMAs as evenly as possible over the fillers.
"""

from __future__ import annotations

from tvm_tirx.backend.rocm.amdgcn import SG
from tvm_tirx.backend.rocm.script import AmdgcnNamespace as _amdgcn


def spread(total, groups):
    """Split ``total`` items into ``groups`` near-equal consecutive chunks (larger first)."""
    q, r = divmod(total, groups)
    return [q + (1 if g < r else 0) for g in range(groups)]


def interleave(mfmas, fillers, *, lead=None, sync_id=0):
    """Emit groups placing ``fillers`` (``SG`` masks, in order) between ``mfmas`` MFMAs.

    ``lead`` is an optional ``(mask, count)`` group requested before the pattern (e.g. the
    first substep's LDS reads). With no fillers all MFMAs form one group.
    """
    if lead is not None:
        _amdgcn.sched_group_barrier(lead[0], lead[1], sync_id)
    if not fillers:
        _amdgcn.sched_group_barrier(SG.MFMA, mfmas, sync_id)
        return
    for n, filler in zip(spread(mfmas, len(fillers)), fillers):
        if n:
            _amdgcn.sched_group_barrier(SG.MFMA, n, sync_id)
        _amdgcn.sched_group_barrier(filler, 1, sync_id)


def alternate(*streams):
    """Merge filler lists round-robin: ``alternate([V, V], [D, D, D]) == [V, D, V, D, D]``."""
    out, iters = [], [list(s) for s in streams]
    while any(iters):
        for s in iters:
            if s:
                out.append(s.pop(0))
    return out


__all__ = ["alternate", "interleave", "spread"]
