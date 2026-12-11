# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

if(NOT OCLOC_FOUND OR LLVM_BUILD_LLVM_DYLIB)
    message(FATAL_ERROR "The XPU compiler requires MLIR's in-process libocloc support")
endif()
target_sources(_compiler PRIVATE xpu/compiler_xpu.cpp xpu/PreparePrefetch.cpp)
target_include_directories(_compiler PRIVATE "${OCLOC_INCLUDE_DIR}")
target_link_libraries(_compiler PRIVATE
    MLIRGPUPipelines MLIRXeVMTarget
    MLIRGPUToLLVMIRTranslation
    "${OCLOC_LIBRARY}")
