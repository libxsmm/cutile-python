# SPDX-FileCopyrightText: Copyright (c) <2026> Intel Corporation. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import os
import shutil
import subprocess

import pytest


@pytest.fixture
def ocloc_package(tmp_path):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("compiler build tests require CMake")
    package = tmp_path / "ocloc package"
    (package / "include").mkdir(parents=True)
    (package / "include" / "ocloc_api.h").write_text("")
    (package / "bin").mkdir()
    executable = package / "bin" / "ocloc"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    (package / "lib64").mkdir()
    (package / "lib64" / "libocloc.so").write_text("")
    return package


@pytest.mark.parametrize("library_path", [None, "LIBRARY_PATH", "LD_LIBRARY_PATH"])
def test_xpu_toolchain_discovers_ocloc(tmp_path, ocloc_package, library_path):
    cmake = shutil.which("cmake")
    package = ocloc_package
    toolchain = Path(__file__).resolve().parents[1] / "toolchain.cmake"
    environment = os.environ.copy()
    environment["CPATH"] = ""
    environment["CPLUS_INCLUDE_PATH"] = ""
    environment["LIBRARY_PATH"] = ""
    environment["LD_LIBRARY_PATH"] = ""
    prefix = f'set(OCLOC_PACKAGE_DIR "{package}")\n'
    if library_path:
        prefix = ""
        environment["PATH"] = f"{package / 'bin'}{os.pathsep}{environment['PATH']}"
        environment["CPATH"] = str(package / "include")
        environment[library_path] = f"{tmp_path / 'missing'}{os.pathsep}{package / 'lib64'}"
    script = tmp_path / "environment.cmake"
    script.write_text(f'cmake_minimum_required(VERSION 3.24)\n{prefix}include("{toolchain}")\n' + f"""
if(NOT OCLOC_INCLUDE_DIR STREQUAL "{package}/include" OR
   NOT OCLOC_EXECUTABLE STREQUAL "{package}/bin/ocloc" OR
   NOT OCLOC_LIBRARY STREQUAL "{package}/lib64/libocloc.so")
    message(FATAL_ERROR "XPU compiler SDK was not discovered from the environment")
endif()
set(expected_args
    "-DOCLOC_INCLUDE_DIR:PATH=${{OCLOC_INCLUDE_DIR}}"
    "-DOCLOC_EXECUTABLE:FILEPATH=${{OCLOC_EXECUTABLE}}"
    "-DOCLOC_LIBRARY:FILEPATH=${{OCLOC_LIBRARY}}")
if(NOT _cutile_backend_cmake_args STREQUAL expected_args OR
   NOT _cutile_llvm_targets STREQUAL "host" OR
   NOT _cutile_llvm_projects STREQUAL "mlir" OR
   NOT _cutile_llvm_experimental_targets STREQUAL "SPIRV" OR _cutile_disable_ocloc)
    message(FATAL_ERROR "XPU compiler configuration changed")
endif()
""")
    subprocess.run([cmake, "-P", str(script)], check=True, env=environment,
                   capture_output=True, text=True, timeout=60)
