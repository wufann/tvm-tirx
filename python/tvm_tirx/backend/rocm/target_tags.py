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
"""AMD ROCm target tags."""

from tvm_tirx.target import register_tag


def _register_rocm_tag(name, mcpu, shared_mem, **extra):
    config = {
        "kind": "rocm",
        "keys": ["rocm", "gpu"],
        "mcpu": mcpu,
        "max_shared_memory_per_block": shared_mem,
        "max_threads_per_block": 1024,
        "max_num_threads": 1024,
        "thread_warp_size": 64,
    }
    config.update(extra)
    register_tag(name, config)


# =====================================================================
# Instinct (CDNA) GPUs
# =====================================================================
# CDNA3: 64 KB LDS per workgroup.
_register_rocm_tag("amd/instinct-mi300x", "gfx942", 65536)
_register_rocm_tag("amd/instinct-mi325x", "gfx942", 65536)
# CDNA4: 160 KB LDS per workgroup (CDNA4 ISA guide, "Local Data Share 160kB").
_register_rocm_tag("amd/instinct-mi350x", "gfx950", 163840)
_register_rocm_tag("amd/instinct-mi355x", "gfx950", 163840)
