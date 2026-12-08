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

# The parser consumes named IR bindings that Python sees as unused.
# ruff: noqa: F841

import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.script import ir as I
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_rocm(), reason="need rocm")
def test_rocm_inf_nan():
    def check_inf_nan(n, value, dtype):
        @I.ir_module
        class Module:
            @T.function
            def main(A: T.Tensor((1,), dtype), C: T.Tensor((1,), dtype)):
                T.func_attr({"tirx.noalias": True})
                with T.launch_thread("blockIdx.x", 1) as i_0:
                    with T.launch_thread("threadIdx.x", 128) as i_1:
                        if i_0 * 128 + i_1 < 1:
                            C[i_0 * 128 + i_1] = T.Cast(dtype, value)

        fun = tvm_tirx.compile(Module, "rocm")

        def run_and_check():
            dev = tvm_tirx.rocm(0)
            a = tvm_tirx.runtime.empty((n,), dtype, dev)
            c = tvm_tirx.runtime.empty((n,), dtype, dev)
            fun(a, c)

        tvm_tirx.testing.run_with_gpu_lock(run_and_check)

    check_inf_nan(1, -float("inf"), "float32")
    check_inf_nan(1, -float("inf"), "float64")
    check_inf_nan(1, float("inf"), "float32")
    check_inf_nan(1, float("inf"), "float64")
    check_inf_nan(1, float("nan"), "float32")
    check_inf_nan(1, float("nan"), "float64")


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_rocm(), reason="need rocm")
def test_rocm_copy():
    def check_rocm(dtype, n):
        def run_and_check():
            dev = tvm_tirx.rocm(0)
            a_np = np.random.uniform(size=(n,)).astype(dtype)
            a = tvm_tirx.runtime.empty((n,), dtype, dev).copyfrom(a_np)
            b_np = a.numpy()
            tvm_tirx.testing.assert_allclose(a_np, b_np)
            tvm_tirx.testing.assert_allclose(a_np, a.numpy())

        tvm_tirx.testing.run_with_gpu_lock(run_and_check)

    for _ in range(100):
        dtype = np.random.choice(["float32", "float16", "int8", "int32"])
        logN = np.random.randint(1, 15)
        peturb = np.random.uniform(low=0.5, high=1.5)
        check_rocm(dtype, int(peturb * (2**logN)))


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_rocm(), reason="need rocm")
def test_rocm_vectorize_add():
    def check_rocm(dtype, n, lanes):
        vec_dtype = f"{dtype}x{lanes}"
        num_blocks = n // 4

        @I.ir_module
        class Module:
            @T.function
            def main(A: T.Tensor((n,), vec_dtype), B: T.Tensor((n,), vec_dtype)):
                T.func_attr({"tirx.noalias": True})
                with T.launch_thread("blockIdx.x", num_blocks) as i_0:
                    with T.launch_thread("threadIdx.x", 4) as i_1:
                        B[i_0 * 4 + i_1] = A[i_0 * 4 + i_1] + T.Broadcast(T.Cast(dtype, 1), lanes)

        fun = tvm_tirx.compile(Module, target="rocm")

        def run_and_check():
            dev = tvm_tirx.rocm(0)
            a = tvm_tirx.runtime.empty((n,), vec_dtype, dev).copyfrom(
                np.random.uniform(size=(n, lanes))
            )
            c = tvm_tirx.runtime.empty((n,), vec_dtype, dev)
            fun(a, c)
            tvm_tirx.testing.assert_allclose(c.numpy(), a.numpy() + 1)

        tvm_tirx.testing.run_with_gpu_lock(run_and_check)

    check_rocm("float32", 64, 2)
    check_rocm("float16", 64, 2)


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_rocm(), reason="need rocm")
def test_rocm_warp_shuffle():
    @T.function
    def func(
        A: T.Tensor((32,), dtype="float32"),
    ):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 32) as tx:
                A_local = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
                mask = T.alloc_tensor(ty_args=[T.Tensor((1,), "uint32", scope="local")])
                t0 = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
                A_local[0] = A[tx]
                A_local[0] = T.gpu_warp_shuffle(mask[0], A_local[0], 0, 32, 32)
                A[tx] = A_local[0]

    mod = tvm_tirx.compile(func, target="rocm")

    def run_and_check():
        dev = tvm_tirx.rocm(0)
        a = tvm_tirx.runtime.tensor(np.random.uniform(size=(32,)).astype("float32"), dev)
        mod(a)
        tvm_tirx.testing.assert_allclose(a.numpy(), np.ones((32,)) * a.numpy()[0])

    tvm_tirx.testing.run_with_gpu_lock(run_and_check)


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_rocm(), reason="need rocm")
def test_rocm_vectorized_exp():
    @T.function
    def func(
        A: T.Tensor((4,), dtype="float32"),
        B: T.Tensor((4,), dtype="float32"),
    ):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 1) as tx:
                for i in T.vectorized(0, 4):
                    B[i] = T.exp2(A[i])

    mod = tvm_tirx.compile(func, target="rocm")

    def run_and_check():
        dev = tvm_tirx.rocm(0)
        a = tvm_tirx.runtime.tensor(np.ones((4,)).astype("float32"), dev)
        b = tvm_tirx.runtime.tensor(np.zeros((4,)).astype("float32"), dev)
        mod(a, b)
        tvm_tirx.testing.assert_allclose(b.numpy(), np.exp2(a.numpy()))

    tvm_tirx.testing.run_with_gpu_lock(run_and_check)


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_rocm(), reason="need rocm")
def test_rocm_warp_shuffle_xor_wave64():
    @T.function
    def func(A: T.Tensor((64,), dtype="float32"), B: T.Tensor((64,), dtype="float32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 64) as tx:
                v = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
                mask = T.alloc_tensor(ty_args=[T.Tensor((1,), "uint32", scope="local")])
                v[0] = A[tx]
                for s in T.unroll(6):
                    v[0] = v[0] + T.gpu_warp_shuffle_xor(mask[0], v[0], 32 >> s, 64, 64)
                B[tx] = v[0]

    mod = tvm_tirx.compile(func, target="rocm")

    def run_and_check():
        dev = tvm_tirx.rocm(0)
        a_np = np.random.uniform(size=(64,)).astype("float32")
        a = tvm_tirx.runtime.tensor(a_np, dev)
        b = tvm_tirx.runtime.tensor(np.zeros((64,), "float32"), dev)
        mod(a, b)
        tvm_tirx.testing.assert_allclose(b.numpy(), np.full((64,), a_np.sum()), rtol=1e-5)

    tvm_tirx.testing.run_with_gpu_lock(run_and_check)


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_rocm(), reason="need rocm")
def test_rocm_masked_load_store():
    """Predicated vector accesses lower to llvm.masked.load / store: a masked-off lane of a
    store leaves memory untouched; a masked-off lane of a load is undefined (LLVM's passthru
    is poison), so only the enabled lanes are checked."""
    mask = [True, False, True, True]

    @T.function
    def func(A: T.Tensor((16,), "float32"), B: T.Tensor((16,), "float32")):
        with T.launch_thread("threadIdx.x", 4) as t:
            T.evaluate(
                T.call_intrin(
                    "tirx.masked_store",
                    B,
                    T.call_intrin(
                        "tirx.masked_load",
                        A,
                        T.Ramp(t * 4, 1, 4),
                        T.Ramp(0, 1, 4) != T.Broadcast(1, 4),
                        ty="float32x4",
                    ),
                    T.Ramp(t * 4, 1, 4),
                    T.Ramp(0, 1, 4) != T.Broadcast(1, 4),  # lane 1 masked off
                    ty="void",
                )
            )

    f = tvm_tirx.compile(func, target="rocm")

    def run_and_check():
        dev = tvm_tirx.rocm(0)
        a_np = np.arange(16, dtype="float32") + 1
        a = tvm_tirx.runtime.tensor(a_np, dev)
        b = tvm_tirx.runtime.tensor(np.full(16, -7, dtype="float32"), dev)
        f(a, b)
        expect = np.where(np.tile(mask, 4), a_np, -7)
        np.testing.assert_array_equal(b.numpy(), expect)

    tvm_tirx.testing.run_with_gpu_lock(run_and_check)


def test_rocm_gfx950_target_tag():
    target = tvm_tirx.target.Target("amd/instinct-mi355x")
    assert str(target.attrs["mcpu"]) == "gfx950"
    assert int(target.attrs["max_shared_memory_per_block"]) == 163840
    assert int(target.attrs["max_threads_per_block"]) == 1024
    assert int(target.attrs["thread_warp_size"]) == 64


@pytest.mark.skipif(not tvm_tirx.testing.device_enabled("rocm"), reason="need rocm codegen")
def test_rocm_launch_bounds_and_code_object_version():
    @T.function
    def func(A: T.Tensor((256,), "float32"), B: T.Tensor((256,), "float32")):
        with T.launch_thread("blockIdx.x", 1) as bx:
            with T.launch_thread("threadIdx.x", 256) as tx:
                B[tx] = A[tx] + T.float32(1)

    mod = tvm_tirx.compile(func, target={"kind": "rocm", "mcpu": "gfx950"})
    dev_mod = mod.mod.imports[0]
    # The workgroup bound comes from the kernel's own launch extent, not the device max.
    assert '"amdgpu-flat-work-group-size"="1,256"' in dev_mod.inspect_source("hip")
    # The code object version is pinned by a module flag (not LLVM's global option).
    assert "amdhsa_code_object_version" in dev_mod.inspect_source("hip")


if __name__ == "__main__":
    tvm_tirx.testing.main()
