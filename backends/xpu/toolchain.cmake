# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

find_path(OCLOC_INCLUDE_DIR NAMES ocloc_api.h
    HINTS ${OCLOC_PACKAGE_DIR} ENV CPATH ENV CPLUS_INCLUDE_PATH
    PATH_SUFFIXES include REQUIRED)
# LLVM's ocloc finder requires the executable even for in-process compilation.
find_program(OCLOC_EXECUTABLE NAMES ocloc
    HINTS ${OCLOC_PACKAGE_DIR}
    PATH_SUFFIXES bin REQUIRED)
find_library(OCLOC_LIBRARY NAMES ocloc
    HINTS ${OCLOC_PACKAGE_DIR} ENV LIBRARY_PATH ENV LD_LIBRARY_PATH
    PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu REQUIRED)

set(_cutile_llvm_targets host)
set(_cutile_llvm_projects mlir)
set(_cutile_llvm_experimental_targets SPIRV)
set(_cutile_disable_ocloc OFF)
set(_cutile_backend_cmake_args
    "-DOCLOC_INCLUDE_DIR:PATH=${OCLOC_INCLUDE_DIR}"
    "-DOCLOC_EXECUTABLE:FILEPATH=${OCLOC_EXECUTABLE}"
    "-DOCLOC_LIBRARY:FILEPATH=${OCLOC_LIBRARY}")
