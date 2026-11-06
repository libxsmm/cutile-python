from pathlib import Path
import shutil
import subprocess

import pytest


def test_xpu_toolchain_settings(tmp_path):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("compiler build tests require CMake")
    package = tmp_path / "ocloc package"
    (package / "include").mkdir(parents=True)
    (package / "include" / "ocloc_api.h").write_text("")
    toolchain = Path(__file__).resolve().parents[1] / "toolchain.cmake"
    script = tmp_path / "toolchain.cmake"
    script.write_text(f'set(OCLOC_PACKAGE_DIR "{package}")\n'
                      f'include("{toolchain}")\n' + """
if(NOT _cutile_llvm_targets STREQUAL "host" OR
   NOT _cutile_llvm_projects STREQUAL "mlir" OR
   NOT _cutile_llvm_experimental_targets STREQUAL "SPIRV" OR
   _cutile_disable_ocloc OR
   NOT OCLOC_INCLUDE_DIR STREQUAL "${OCLOC_PACKAGE_DIR}/include")
    message(FATAL_ERROR "XPU toolchain settings changed")
endif()
set(expected_args
    "-DOCLOC_INCLUDE_DIR:PATH=${OCLOC_INCLUDE_DIR}"
    "-DOCLOC_PACKAGE_DIR:PATH=${OCLOC_PACKAGE_DIR}")
if(NOT _cutile_backend_cmake_args STREQUAL expected_args)
    message(FATAL_ERROR "XPU compiler SDK paths changed")
endif()
""")
    subprocess.run([cmake, "-P", str(script)], check=True,
                   capture_output=True, text=True, timeout=60)