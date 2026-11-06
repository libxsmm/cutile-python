find_path(OCLOC_INCLUDE_DIR NAMES ocloc_api.h
    HINTS ${OCLOC_PACKAGE_DIR} ENV CPATH ENV CPLUS_INCLUDE_PATH
    PATH_SUFFIXES include REQUIRED)

set(_cutile_llvm_targets host)
set(_cutile_llvm_projects mlir)
set(_cutile_llvm_experimental_targets SPIRV)
set(_cutile_disable_ocloc OFF)
set(_cutile_backend_cmake_args
    "-DOCLOC_INCLUDE_DIR:PATH=${OCLOC_INCLUDE_DIR}"
    "-DOCLOC_PACKAGE_DIR:PATH=${OCLOC_PACKAGE_DIR}")