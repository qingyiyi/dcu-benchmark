# Central path configuration for rocblas-test operator builds.
#
# Operator CMakeLists.txt files should include this module and consume the
# ROCBLAS_TEST_* variables below instead of hardcoding machine paths.

if(DEFINED ROCBLAS_TEST_PATHS_INCLUDED)
  return()
endif()
set(ROCBLAS_TEST_PATHS_INCLUDED TRUE)

function(rocblas_test_cache_path variable default_value help_text)
  if(NOT DEFINED ${variable} OR "${${variable}}" STREQUAL "")
    if(DEFINED ENV{${variable}} AND NOT "$ENV{${variable}}" STREQUAL "")
      set(${variable} "$ENV{${variable}}" CACHE PATH "${help_text}" FORCE)
    else()
      set(${variable} "${default_value}" CACHE PATH "${help_text}")
    endif()
  endif()
endfunction()

function(rocblas_test_cache_file variable default_value help_text)
  if(NOT DEFINED ${variable} OR "${${variable}}" STREQUAL "")
    if(DEFINED ENV{${variable}} AND NOT "$ENV{${variable}}" STREQUAL "")
      set(${variable} "$ENV{${variable}}" CACHE FILEPATH "${help_text}" FORCE)
    else()
      set(${variable} "${default_value}" CACHE FILEPATH "${help_text}")
    endif()
  endif()
endfunction()

rocblas_test_cache_path(ROCM_PATH "/opt/rocm-5.7.0" "ROCm installation prefix")
rocblas_test_cache_path(ROCBLAS_INCLUDE_DIR "/usr/local/include" "Directory containing rocblas/rocblas.h")
rocblas_test_cache_path(ROCBLAS_LIBRARY_DIR "/opt/rocm-5.7.0/lib" "Directory containing librocblas")
rocblas_test_cache_path(CBLAS_INCLUDE_DIR "/usr/include" "Directory containing cblas.h")
rocblas_test_cache_file(CBLAS_LIBRARY "/lib64/libblas.so" "CBLAS/BLAS library used for CPU reference checks")
rocblas_test_cache_file(CMAKE_BIN "/home/hulijuan/cmake-3.31.2/bin/cmake" "CMake executable path used by run.sh")
rocblas_test_cache_file(HIPCC "/usr/bin/hipcc" "hipcc compiler path")

set(ROCBLAS_TEST_ROCM_PATH "${ROCM_PATH}")
set(ROCBLAS_TEST_ROCBLAS_INCLUDE_DIR "${ROCBLAS_INCLUDE_DIR}")
set(ROCBLAS_TEST_ROCBLAS_LIBRARY_DIR "${ROCBLAS_LIBRARY_DIR}")
set(ROCBLAS_TEST_CBLAS_INCLUDE_DIR "${CBLAS_INCLUDE_DIR}")
set(ROCBLAS_TEST_CBLAS_LIBRARY "${CBLAS_LIBRARY}")
set(ROCBLAS_TEST_CMAKE_BIN "${CMAKE_BIN}")
set(ROCBLAS_TEST_HIPCC "${HIPCC}")

find_library(
  ROCBLAS_TEST_ROCBLAS_LIBRARY
  NAMES rocblas
  HINTS "${ROCBLAS_TEST_ROCBLAS_LIBRARY_DIR}"
  NO_DEFAULT_PATH
)

if(NOT ROCBLAS_TEST_ROCBLAS_LIBRARY)
  find_library(ROCBLAS_TEST_ROCBLAS_LIBRARY NAMES rocblas)
endif()

set(ROCBLAS_TEST_INCLUDE_DIRS
  "${ROCBLAS_TEST_ROCBLAS_INCLUDE_DIR}"
  "${ROCBLAS_TEST_CBLAS_INCLUDE_DIR}"
)

set(ROCBLAS_TEST_LIBRARY_DIRS
  "${ROCBLAS_TEST_ROCBLAS_LIBRARY_DIR}"
)

set(ROCBLAS_TEST_LINK_LIBRARIES
  "${ROCBLAS_TEST_ROCBLAS_LIBRARY}"
  "${ROCBLAS_TEST_CBLAS_LIBRARY}"
)

set(ROCBLAS_TEST_REFERENCE_BACKEND "fortran_blas" CACHE STRING
    "CPU reference backend used by common/reference_blas.hpp")

function(rocblas_test_apply_paths target_name)
  if(NOT TARGET "${target_name}")
    message(FATAL_ERROR "rocblas_test_apply_paths target does not exist: ${target_name}")
  endif()

  target_include_directories("${target_name}" PRIVATE ${ROCBLAS_TEST_INCLUDE_DIRS})
  target_link_directories("${target_name}" PRIVATE ${ROCBLAS_TEST_LIBRARY_DIRS})
  target_link_libraries("${target_name}" PRIVATE ${ROCBLAS_TEST_LINK_LIBRARIES})
  target_compile_definitions("${target_name}" PRIVATE
    ROCBLAS_TEST_REFERENCE_BACKEND="${ROCBLAS_TEST_REFERENCE_BACKEND}"
  )
endfunction()

message(STATUS "rocblas-test ROCM_PATH=${ROCBLAS_TEST_ROCM_PATH}")
message(STATUS "rocblas-test ROCBLAS_INCLUDE_DIR=${ROCBLAS_TEST_ROCBLAS_INCLUDE_DIR}")
message(STATUS "rocblas-test ROCBLAS_LIBRARY_DIR=${ROCBLAS_TEST_ROCBLAS_LIBRARY_DIR}")
message(STATUS "rocblas-test ROCBLAS_LIBRARY=${ROCBLAS_TEST_ROCBLAS_LIBRARY}")
message(STATUS "rocblas-test CBLAS_INCLUDE_DIR=${ROCBLAS_TEST_CBLAS_INCLUDE_DIR}")
message(STATUS "rocblas-test CBLAS_LIBRARY=${ROCBLAS_TEST_CBLAS_LIBRARY}")
message(STATUS "rocblas-test CMAKE_BIN=${ROCBLAS_TEST_CMAKE_BIN}")
message(STATUS "rocblas-test HIPCC=${ROCBLAS_TEST_HIPCC}")
message(STATUS "rocblas-test REFERENCE_BACKEND=${ROCBLAS_TEST_REFERENCE_BACKEND}")
