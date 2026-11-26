# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

_level_zero = pytest.importorskip(
    "cuda.tile._backends.xpu._level_zero", reason="needs the Level Zero extension")


@pytest.mark.parametrize("grid, block", [
    ((-1, 1, 1), (1, 1, 1)),
    ((1 << 32, 1, 1), (1, 1, 1)),
    ((1, 1, 1), (0, 1, 1)),
    ((1, 1, 1), (1 << 32, 1, 1)),
])
def test_invalid_dimensions_do_not_initialize_runtime(grid, block):
    with pytest.raises(ValueError, match="dimensions"):
        _level_zero.Kernel(b"module", "kernel", block, ()).launch(b"", grid, None)


def test_zero_grid_does_not_initialize_runtime():
    _level_zero.Kernel(b"module", "kernel", (1, 1, 1), ()).launch(b"", (0, 1, 1), None)


_FAKE_LOADER = r"""
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/detail/impl_utils.hpp>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

static std::atomic<int> nativeConversions{0};

namespace sycl {
inline namespace _V1 {
static constexpr auto levelZero = backend::ext_oneapi_level_zero;
static int alternateContext;
static queue *alternateQueue;
static context fakeContext(bool alternate) {
  std::shared_ptr<detail::context_impl> impl;
  if (alternate)
    impl = std::shared_ptr<detail::context_impl>(impl,
        reinterpret_cast<detail::context_impl *>(&alternateContext));
  return detail::createSyclObjFromImpl<context>(std::move(impl));
}
backend queue::get_backend() const noexcept { return levelZero; }
backend context::get_backend() const noexcept { return levelZero; }
backend device::get_backend() const noexcept { return levelZero; }
context queue::get_context() const {
  return fakeContext(this == alternateQueue);
}
device::device() {}
device queue::get_device() const { return device(); }
ur_native_handle_t context::getNative() const {
  ++nativeConversions;
  return *this == fakeContext(false) ? 1 : 3;
}
ur_native_handle_t device::getNative() const { ++nativeConversions; return 2; }
void queue::wait_and_throw_proxy(const detail::code_location &) {}
} // namespace _V1
} // namespace sycl

struct Resource {
  std::atomic<unsigned> next{0};
  unsigned arguments = 2;
  bool mixed = false, record = false;
};
static std::atomic<int> live{0};
static size_t recordedSizes[16];
static unsigned char recordedBytes[16][8];
static bool fails(const char *name) {
  const char *failure = std::getenv("CUTILE_TEST_ZE_FAIL");
  return failure && (std::strcmp(name, failure) == 0 ||
      (std::strcmp(failure, "moduleAndLog") == 0 &&
       (std::strcmp(name, "zeModuleCreate") == 0 ||
        std::strcmp(name, "zeModuleBuildLogGetString") == 0)));
}
template <typename T> static ze_result_t make(const char *name, T *out) {
  if (fails(name)) return ZE_RESULT_ERROR_UNKNOWN;
  *out = reinterpret_cast<T>(new Resource);
  ++live;
  return ZE_RESULT_SUCCESS;
}
template <typename T> static ze_result_t destroy(const char *name, T handle) {
  delete reinterpret_cast<Resource *>(handle);
  --live;
  return fails(name) ? ZE_RESULT_ERROR_UNKNOWN : ZE_RESULT_SUCCESS;
}
#define FAIL(name) if (fails(name)) return ZE_RESULT_ERROR_UNKNOWN
#define DESTROY(type, name) \
  ZE_APIEXPORT ze_result_t ZE_APICALL name(type handle) { return destroy(#name, handle); }
extern "C" {
int cutile_test_live_handles() { return live.load(); }
int cutile_test_native_conversions() { return nativeConversions.load(); }
size_t cutile_test_recorded_size(unsigned index) { return recordedSizes[index]; }
const unsigned char *cutile_test_recorded_bytes(unsigned index) { return recordedBytes[index]; }
sycl::queue *cutile_test_queue() {
  static auto queue = sycl::detail::createSyclObjFromImpl<sycl::queue>(
      std::shared_ptr<sycl::detail::queue_impl>{});
  return &queue;
}
sycl::queue *cutile_test_other_context_queue() {
  static auto queue = sycl::detail::createSyclObjFromImpl<sycl::queue>(
      std::shared_ptr<sycl::detail::queue_impl>{});
  sycl::alternateQueue = &queue;
  return &queue;
}
ZE_APIEXPORT ze_result_t ZE_APICALL zeModuleCreate(ze_context_handle_t context, ze_device_handle_t device, const ze_module_desc_t *, ze_module_handle_t *out, ze_module_build_log_handle_t *log) {
  if (reinterpret_cast<uintptr_t>(context) != 1 || reinterpret_cast<uintptr_t>(device) != 2)
    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
  make("", log);
  return make("zeModuleCreate", out);
}
DESTROY(ze_module_handle_t, zeModuleDestroy)
DESTROY(ze_module_build_log_handle_t, zeModuleBuildLogDestroy)
ZE_APIEXPORT ze_result_t ZE_APICALL zeModuleBuildLogGetString(ze_module_build_log_handle_t, size_t *size, char *out) {
  FAIL("zeModuleBuildLogGetString");
  const char text[] = "test module build log";
  *size = sizeof(text);
  if (out) std::memcpy(out, text, sizeof(text));
  return ZE_RESULT_SUCCESS;
}
ZE_APIEXPORT ze_result_t ZE_APICALL zeKernelCreate(ze_module_handle_t, const ze_kernel_desc_t *desc, ze_kernel_handle_t *out) {
  ze_result_t result = make("zeKernelCreate", out);
  if (result == ZE_RESULT_SUCCESS) {
    auto *kernel = reinterpret_cast<Resource *>(*out);
    kernel->mixed = std::strcmp(desc->pKernelName, "mixed") == 0;
    kernel->record = std::strcmp(desc->pKernelName, "formats") == 0;
    kernel->arguments = kernel->mixed ? 6 : kernel->record ? 11 : 2;
  }
  return result;
}
DESTROY(ze_kernel_handle_t, zeKernelDestroy)
ZE_APIEXPORT ze_result_t ZE_APICALL zeKernelGetProperties(ze_kernel_handle_t handle, ze_kernel_properties_t *out) {
  FAIL("zeKernelGetProperties");
  out->numKernelArgs = reinterpret_cast<Resource *>(handle)->arguments;
  return ZE_RESULT_SUCCESS;
}
ZE_APIEXPORT ze_result_t ZE_APICALL zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t, uint32_t *count, ze_command_queue_group_properties_t *out) {
  FAIL("zeDeviceGetCommandQueueGroupProperties");
  if (!out && *count != 0) return ZE_RESULT_ERROR_INVALID_NULL_HANDLE;
  *count = 1;
  if (out) { out->flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE; out->numQueues = 1; }
  return ZE_RESULT_SUCCESS;
}
ZE_APIEXPORT ze_result_t ZE_APICALL zeCommandListCreateImmediate(ze_context_handle_t context, ze_device_handle_t device, const ze_command_queue_desc_t *, ze_command_list_handle_t *out) {
  if (reinterpret_cast<uintptr_t>(context) != 1 || reinterpret_cast<uintptr_t>(device) != 2)
    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
  return make("zeCommandListCreateImmediate", out);
}
DESTROY(ze_command_list_handle_t, zeCommandListDestroy)
ZE_APIEXPORT ze_result_t ZE_APICALL zeKernelSetGroupSize(ze_kernel_handle_t, uint32_t x, uint32_t y, uint32_t z) {
  return x == 32 && y == 1 && z == 1 ? ZE_RESULT_SUCCESS : ZE_RESULT_ERROR_INVALID_ARGUMENT;
}
ZE_APIEXPORT ze_result_t ZE_APICALL zeKernelSetArgumentValue(ze_kernel_handle_t handle, uint32_t index, size_t size, const void *value) {
  FAIL("zeKernelSetArgumentValue");
  auto *kernel = reinterpret_cast<Resource *>(handle);
  if (kernel->record) {
    if (index != kernel->next++ || index >= kernel->arguments || size > 8)
      return ZE_RESULT_ERROR_INVALID_ARGUMENT;
    recordedSizes[index] = size;
    std::memcpy(recordedBytes[index], value, size);
    return ZE_RESULT_SUCCESS;
  }
  size_t expected = kernel->mixed ? (index < 5 ? 8 : 4) : (index == 0 ? 4 : 1);
  if (index != kernel->next++ || size != expected) return ZE_RESULT_ERROR_INVALID_ARGUMENT;
  const uint64_t mixedValues[] = {1234, 1234, 0, 13, 1, 7};
  const uint64_t scalarValues[] = {7, 1};
  uint64_t actual = 0;
  std::memcpy(&actual, value, size);
  if (actual != (kernel->mixed ? mixedValues[index] : scalarValues[index]))
    return ZE_RESULT_ERROR_INVALID_ARGUMENT;
  if (index == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  return ZE_RESULT_SUCCESS;
}
ZE_APIEXPORT ze_result_t ZE_APICALL zeCommandListAppendLaunchKernel(ze_command_list_handle_t, ze_kernel_handle_t handle, const ze_group_count_t *, ze_event_handle_t, uint32_t, ze_event_handle_t *) {
  FAIL("zeCommandListAppendLaunchKernel");
  auto *kernel = reinterpret_cast<Resource *>(handle);
  return kernel->next.exchange(0) == kernel->arguments ? ZE_RESULT_SUCCESS : ZE_RESULT_ERROR_INVALID_ARGUMENT;
}
ZE_APIEXPORT ze_result_t ZE_APICALL zeCommandListHostSynchronize(ze_command_list_handle_t, uint64_t) {
  FAIL("zeCommandListHostSynchronize"); return ZE_RESULT_SUCCESS;
}
}
"""

_LOADER_PROBE = """
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import importlib.util
import json
import os
import struct
import sys
from types import SimpleNamespace
import torch.xpu

spec = importlib.util.spec_from_file_location("_level_zero", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
mode = sys.argv[3]
loader = ctypes.CDLL(sys.argv[2])
loader.cutile_test_queue.restype = ctypes.c_void_p
loader.cutile_test_other_context_queue.restype = ctypes.c_void_p
loader.cutile_test_recorded_size.restype = ctypes.c_size_t
loader.cutile_test_recorded_bytes.restype = ctypes.c_void_p
stream = SimpleNamespace(sycl_queue=loader.cutile_test_queue(), device=SimpleNamespace(index=0))
torch.xpu.Stream = SimpleNamespace
torch.xpu.current_stream = lambda _: stream
formats = "?bBhHiIqQfd"
sizes = ((8, 8, 8, 8, 8, 4) if mode == "mixed" else (4,) if mode == "count"
         else tuple(map(struct.calcsize, formats)) if mode == "formats" else (4, 1))
kernel = module.Kernel(b"binary", mode if mode in ("mixed", "formats") else "scalar",
                       (32, 1, 1), sizes)
args = (struct.pack("@QQqqqi4x", 1234, 1234, 0, 13, 1, 7) if mode == "mixed"
  else struct.pack("@i4x", 7) if mode == "count" else struct.pack("@i4x?7x", 7, True))
result = {}
try:
    if mode == "retry":
        try:
            kernel.launch(args, (1, 1, 1), stream)
        except RuntimeError as error:
            result["first_error"] = str(error)
        os.environ["CUTILE_TEST_ZE_FAIL"] = ""
        kernel.launch(args, (1, 1, 1), stream)
    elif mode == "threads":
        cache = module.LaunchCache((False, False), 1, 16)
        values = (7, True)
        try:
            cache.insert(values, SimpleNamespace(kernel=kernel, native_plan=("i",)))
        except ValueError as error:
            assert "argument count" in str(error)
        else:
            raise AssertionError("cache accepted an incompatible argument plan")
        cache.insert(values, SimpleNamespace(kernel=kernel, native_plan=("i", "?")))
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: cache.launch(values, None, (1,), {}), range(16)))
        assert all(launched is True for launched in results)
        assert loader.cutile_test_native_conversions() == 2
        other = SimpleNamespace(sycl_queue=loader.cutile_test_other_context_queue(),
                    device=stream.device)
        try:
          cache.launch(values, other, (1,), {})
        except ValueError as error:
          assert "different context or device" in str(error)
        else:
          raise AssertionError("launch accepted a different context")
        del cache
    elif mode == "formats":
        values = (True, -2, 254, -300, 65000, -70000, 4000000000, -(1 << 40),
                  (1 << 64) - 1, 1.5, -2.25)
        cache = module.LaunchCache((False,) * len(formats), 1, 16)
        cache.insert(values, SimpleNamespace(kernel=kernel, native_plan=tuple(formats)))
        assert cache.launch(values, None, (1,), {}) is True
        for index, (fmt, value) in enumerate(zip(formats, values)):
            expected = struct.pack("@" + fmt, value)
            assert loader.cutile_test_recorded_size(index) == len(expected), fmt
            assert ctypes.string_at(loader.cutile_test_recorded_bytes(index),
                                    len(expected)) == expected, fmt
        del cache
    else:
        kernel.launch(args, (1, 1, 1), stream)
except (RuntimeError, ValueError) as error:
    result = {"error": type(error).__name__, "message": str(error)}
del kernel
gc.collect()
result["live"] = loader.cutile_test_live_handles()
print(json.dumps(result))
"""


@pytest.fixture(scope="module")
def fake_loader(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    include = Path(os.environ.get("LEVEL_ZERO_DIR", "/usr")) / "include"
    sycl_include = Path(os.environ.get("CMPLR_ROOT", "/usr")) / "include"
    if (compiler is None or not (include / "level_zero" / "ze_api.h").is_file()
        or not (sycl_include / "sycl/ext/oneapi/backend/level_zero.hpp").is_file()):
      pytest.skip("fake loader tests require C++ and the Level Zero and SYCL SDKs")
    library = tmp_path_factory.mktemp("level-zero-loader") / "fake_loader.so"
    subprocess.run([compiler, "-shared", "-fPIC", "-pthread", "-std=c++17",
                    f"-I{include}", "-isystem", str(sycl_include),
                    "-isystem", str(sycl_include / "sycl"),
                    "-x", "c++", "-", "-L", str(sycl_include.parent / "lib"),
                    "-lsycl", "-o", str(library)],
                   input=_FAKE_LOADER.encode(), check=True, timeout=60)

    def run(*, failure="", mode="scalar"):
        environment = {**os.environ, "CUTILE_TEST_ZE_FAIL": failure,
                       "LD_PRELOAD": f"{library} {os.environ.get('LD_PRELOAD', '')}".strip()}
        process = subprocess.run(
            [sys.executable, "-c", _LOADER_PROBE, _level_zero.__file__, str(library), mode],
          env=environment, capture_output=True, text=True, timeout=30)
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout), process.stderr

    return run


@pytest.mark.parametrize("operation", [
    "zeModuleCreate", "zeCommandListCreateImmediate", "zeCommandListHostSynchronize",
])
def test_driver_failures_raise_and_release_resources(fake_loader, operation):
    result, _ = fake_loader(failure=operation)
    assert result["error"] == "RuntimeError"
    assert operation in result["message"]
    assert result["live"] == 0
    if operation == "zeModuleCreate":
        assert "test module build log" in result["message"]


def test_module_error_survives_build_log_failure(fake_loader):
    result, _ = fake_loader(failure="moduleAndLog")
    assert result["error"] == "RuntimeError"
    assert "zeModuleCreate" in result["message"]
    assert "zeModuleBuildLogGetString" not in result["message"]
    assert result["live"] == 0


@pytest.mark.parametrize("mode", ["scalar", "mixed", "threads", "formats"])
def test_launch_argument_sizes_cleanup_and_serialization(fake_loader, mode):
    result, stderr = fake_loader(mode=mode)
    assert result == {"live": 0}
    assert stderr == ""


def test_argument_count_mismatch_raises(fake_loader):
    result, _ = fake_loader(mode="count")
    assert result["error"] == "ValueError"
    assert "argument count" in result["message"]
    assert result["live"] == 0


def test_cleanup_errors_are_reported_without_aborting(fake_loader):
    result, stderr = fake_loader(failure="zeCommandListDestroy")
    assert result == {"live": 0}
    assert "resource cleanup failed" in stderr


def test_failed_load_can_retry_after_driver_recovers(fake_loader):
    result, _ = fake_loader(failure="zeCommandListCreateImmediate", mode="retry")
    assert "zeCommandListCreateImmediate" in result["first_error"]
    assert "error" not in result
    assert result["live"] == 0
