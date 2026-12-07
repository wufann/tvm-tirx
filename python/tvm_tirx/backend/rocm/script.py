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
from tvm_tirx.backend.rocm import table as _table
from tvm_tirx.script.ir_builder.base import auto_emit_void_call as _auto_emit_void_call


class AmdgcnNamespace:
    """The AMDGCN instruction dialect; void instructions are emitted as statements.

    Built from :mod:`tvm_tirx.backend.rocm.table`: every ``INSTRUCTIONS`` entry and every
    ``CONSTANTS`` name of :mod:`tvm_tirx.backend.rocm.amdgcn`."""


for _name in _table.CONSTANTS:
    _value = getattr(_amdgcn, _name)
    setattr(
        AmdgcnNamespace,
        _name,
        staticmethod(_value) if callable(_value) and not isinstance(_value, type) else _value,
    )
for _entry in _table.INSTRUCTIONS:
    setattr(
        AmdgcnNamespace,
        _entry.name,
        staticmethod(_auto_emit_void_call(getattr(_amdgcn, _entry.name))),
    )
del _name, _value, _entry


__all__ = ["AmdgcnNamespace"]
