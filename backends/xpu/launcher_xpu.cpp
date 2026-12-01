// SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights
// reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include <level_zero/ze_api.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/device_architecture.hpp>

#include "../launch.h"

#include <array>
#include <cstdio>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

void check(ze_result_t status, const char *operation,
           const std::string &detail = {}) {
  if (status == ZE_RESULT_SUCCESS)
    return;
  std::ostringstream message;
  message << "XPU backend: " << operation << " failed (Level Zero status 0x"
          << std::hex << static_cast<uint32_t>(status) << ")";
  if (!detail.empty())
    message << '\n' << detail;
  throw std::runtime_error(message.str());
}

#define ZE_CHECK(call) check(call, #call)

template <typename T, ze_result_t (*Destroy)(T)> class Handle {
public:
  Handle() = default;
  Handle(const Handle &) = delete;
  Handle &operator=(const Handle &) = delete;
  ~Handle() {
    if (value) {
      ze_result_t result = Destroy(value);
      if (result != ZE_RESULT_SUCCESS)
        std::fprintf(stderr,
                     "XPU backend: resource cleanup failed (Level Zero "
                     "status 0x%x)\n",
                     static_cast<uint32_t>(result));
    }
  }
  T get() const { return value; }
  T *put() { return &value; }
  void swap(Handle &other) { std::swap(value, other.value); }

private:
  T value = nullptr;
};

nb::object resolveStream(nb::handle stream) {
  nb::object xpu = nb::module_::import_("torch.xpu");
  if (stream.is_none() ||
      (PyLong_Check(stream.ptr()) && cutile::launch::index(stream) == 0))
    return xpu.attr("current_stream")(0);
  if (!nb::isinstance(stream, xpu.attr("Stream")))
    throw nb::type_error("XPU stream must be a torch.xpu.Stream, None, or 0");
  if (nb::cast<int>(stream.attr("device").attr("index")) != 0)
    throw nb::value_error("XPU stream must be on xpu:0");
  return nb::borrow(stream);
}

class XpuKernel {
public:
  static constexpr bool memref = true;
  static constexpr int device = nb::device::oneapi::value;
  using Arguments = std::vector<uint64_t>;

  XpuKernel(nb::bytes moduleBlob, std::string kernelName,
            const std::array<int64_t, 3> &blockSize,
            std::vector<size_t> argumentSizes)
      : blob(moduleBlob.c_str(), moduleBlob.size()),
        name(std::move(kernelName)), sizes(std::move(argumentSizes)) {
    for (size_t axis = 0; axis < block.size(); ++axis) {
      if (blockSize[axis] <= 0 ||
          blockSize[axis] > std::numeric_limits<uint32_t>::max())
        throw nb::value_error(
            "XPU block dimensions must be positive uint32 values");
      block[axis] = static_cast<uint32_t>(blockSize[axis]);
    }
    for (size_t size : sizes)
      if (size != 1 && size != 2 && size != 4 && size != 8)
        throw nb::value_error("invalid XPU argument slot size");
  }

  void launch(nb::bytes arguments, const std::array<int64_t, 3> &grid,
              nb::handle stream) {
    if (arguments.size() % 8 || arguments.size() / 8 != sizes.size())
      throw nb::value_error(
          "XPU argument buffer size does not match the kernel");
    const char *data = arguments.c_str();
    run(grid, stream, [&](size_t index) { return data + 8 * index; });
  }

  void launchNative(const Arguments &params, const std::array<int64_t, 3> &grid,
                    nb::handle, nb::handle stream) {
    run(grid, stream, [&](size_t index) { return &params[index]; });
  }

  size_t argumentSlots() const { return sizes.size(); }

private:
  template <typename ArgumentAt>
  void run(const std::array<int64_t, 3> &grid, nb::handle stream,
           ArgumentAt argumentAt) {
    for (int64_t value : grid)
      if (value < 0 || value > std::numeric_limits<uint32_t>::max())
        throw nb::value_error(
            "XPU grid dimensions must be nonnegative uint32 values");
    if (grid[0] == 0 || grid[1] == 0 || grid[2] == 0)
      return;

    auto owner = resolveStream(stream);
    auto queuePointer = nb::cast<uintptr_t>(owner.attr("sycl_queue"));
    if (!queuePointer)
      throw nb::value_error("XPU stream has no SYCL queue");
    auto &queue = *reinterpret_cast<sycl::queue *>(queuePointer);
    nb::gil_scoped_release release;
    constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
    if (queue.get_backend() != backend)
      throw nb::value_error("XPU stream must use the Level Zero backend");
    auto syclContext = queue.get_context();
    auto syclDevice = queue.get_device();
    queue.wait_and_throw();
    std::lock_guard<std::mutex> lock(mutex);
    ensureLoaded(syclContext, syclDevice);
    for (uint32_t index = 0; index < sizes.size(); ++index)
      ZE_CHECK(zeKernelSetArgumentValue(function.get(), index, sizes[index],
                                        argumentAt(index)));
    ze_group_count_t groups{static_cast<uint32_t>(grid[0]),
                            static_cast<uint32_t>(grid[1]),
                            static_cast<uint32_t>(grid[2])};
    ZE_CHECK(zeCommandListAppendLaunchKernel(commands.get(), function.get(),
                                             &groups, nullptr, 0, nullptr));
    ZE_CHECK(zeCommandListHostSynchronize(commands.get(), UINT64_MAX));
  }

  void ensureLoaded(const sycl::context &syclContext,
                    const sycl::device &syclDevice) {
    if (function.get() && syclContext == *contextOwner &&
        syclDevice == *deviceOwner)
      return;
    constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
    auto context = sycl::get_native<backend>(syclContext);
    auto device = sycl::get_native<backend>(syclDevice);
    if (function.get()) {
      if (context != loadedContext || device != loadedDevice)
        throw nb::value_error(
            "XPU kernel was loaded for a different context or device");
      return;
    }

    Handle<ze_module_handle_t, zeModuleDestroy> newModule;
    Handle<ze_module_build_log_handle_t, zeModuleBuildLogDestroy> buildLog;
    ze_module_desc_t moduleDesc{};
    moduleDesc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    moduleDesc.format = ZE_MODULE_FORMAT_NATIVE;
    moduleDesc.inputSize = blob.size();
    moduleDesc.pInputModule = reinterpret_cast<const uint8_t *>(blob.data());
    ze_result_t result = zeModuleCreate(context, device, &moduleDesc,
                                        newModule.put(), buildLog.put());
    if (result != ZE_RESULT_SUCCESS) {
      std::string detail;
      if (buildLog.get()) {
        size_t size = 0;
        if (zeModuleBuildLogGetString(buildLog.get(), &size, nullptr) ==
                ZE_RESULT_SUCCESS &&
            size) {
          detail.resize(size);
          if (zeModuleBuildLogGetString(buildLog.get(), &size, detail.data()) !=
              ZE_RESULT_SUCCESS)
            detail.clear();
          else if (!detail.empty() && detail.back() == '\0')
            detail.pop_back();
        }
      }
      check(result, "zeModuleCreate", detail);
    }
    Handle<ze_kernel_handle_t, zeKernelDestroy> newFunction;
    ze_kernel_desc_t kernelDesc{};
    kernelDesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kernelDesc.pKernelName = name.c_str();
    ZE_CHECK(zeKernelCreate(newModule.get(), &kernelDesc, newFunction.put()));
    ze_kernel_properties_t properties{};
    properties.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    ZE_CHECK(zeKernelGetProperties(newFunction.get(), &properties));
    if (properties.numKernelArgs != sizes.size())
      throw nb::value_error(
          "XPU argument count does not match the compiled kernel");
    ZE_CHECK(
        zeKernelSetGroupSize(newFunction.get(), block[0], block[1], block[2]));

    uint32_t count = 0;
    ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(device, &count, nullptr));
    std::vector<ze_command_queue_group_properties_t> queues(count);
    for (auto &queue : queues)
      queue.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
    ZE_CHECK(
        zeDeviceGetCommandQueueGroupProperties(device, &count, queues.data()));
    uint32_t ordinal = 0;
    while (ordinal < count && !(queues[ordinal].flags &
                                ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
      ++ordinal;
    if (ordinal == count)
      throw std::runtime_error(
          "XPU backend: no compute command queue is available");
    Handle<ze_command_list_handle_t, zeCommandListDestroy> newCommands;
    ze_command_queue_desc_t queueDesc{};
    queueDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    queueDesc.ordinal = ordinal;
    queueDesc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
    queueDesc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ZE_CHECK(zeCommandListCreateImmediate(context, device, &queueDesc,
                                          newCommands.put()));
    contextOwner.emplace(syclContext);
    deviceOwner.emplace(syclDevice);
    loadedContext = context;
    loadedDevice = device;
    module.swap(newModule);
    function.swap(newFunction);
    commands.swap(newCommands);
  }

  std::string blob;
  std::string name;
  std::array<uint32_t, 3> block;
  std::vector<size_t> sizes;
  std::mutex mutex;
  std::optional<sycl::context> contextOwner;
  std::optional<sycl::device> deviceOwner;
  ze_context_handle_t loadedContext = nullptr;
  ze_device_handle_t loadedDevice = nullptr;
  Handle<ze_module_handle_t, zeModuleDestroy> module;
  Handle<ze_kernel_handle_t, zeKernelDestroy> function;
  Handle<ze_command_list_handle_t, zeCommandListDestroy> commands;
};

} // namespace

NB_MODULE(_level_zero, module) {
  cutile::launch::bindCache<XpuKernel>(module);
  module.def("chip_for_architecture", [](uint64_t value) {
    using Architecture = sycl::ext::oneapi::experimental::architecture;
    switch (static_cast<Architecture>(value)) {
    case Architecture::intel_gpu_bmg_g21:
    case Architecture::intel_gpu_bmg_g31:
      return "bmg";
    case Architecture::intel_gpu_pvc:
      return "pvc";
    default:
      return "";
    }
  });
  module.def(
      "synchronize",
      [](nb::handle stream) { resolveStream(stream).attr("synchronize")(); },
      "stream"_a.none());
  nb::class_<XpuKernel>(module, "Kernel")
      .def(nb::init<nb::bytes, std::string, std::array<int64_t, 3>,
                    std::vector<size_t>>(),
           "module_blob"_a, "kernel_name"_a, "block_size"_a, "argument_sizes"_a)
      .def("launch", &XpuKernel::launch, "arguments"_a, "grid_size"_a,
           "stream"_a.none());
}
