cmake_minimum_required(VERSION 3.18)

set(_rocblas_test_root "${CMAKE_CURRENT_LIST_DIR}/../..")
set(_rocblas_test_paths "${_rocblas_test_root}/cmake/rocblas_test_paths.cmake")

if(NOT EXISTS "${_rocblas_test_paths}")
    message(FATAL_ERROR "Missing shared path configuration: ${_rocblas_test_paths}")
endif()

include("${_rocblas_test_paths}")

if(DEFINED ROCM_PATH AND NOT "${ROCM_PATH}" STREQUAL "")
    list(PREPEND CMAKE_PREFIX_PATH
        "${ROCM_PATH}"
        "${ROCM_PATH}/hip"
        "${ROCM_PATH}/lib/cmake"
    )
endif()

project(rocblas_common_selftest LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

add_executable(common_selftest common_selftest.cpp)

set_source_files_properties(common_selftest.cpp PROPERTIES LANGUAGE HIP)

target_include_directories(common_selftest PRIVATE
    "${_rocblas_test_root}/common"
)

rocblas_test_apply_paths(common_selftest)

if(DEFINED ROCBLAS_TEST_ROCBLAS_LIBRARY_DIR AND
   NOT "${ROCBLAS_TEST_ROCBLAS_LIBRARY_DIR}" STREQUAL "")
    set_target_properties(common_selftest PROPERTIES
        BUILD_RPATH "${ROCBLAS_TEST_ROCBLAS_LIBRARY_DIR}"
        INSTALL_RPATH "${ROCBLAS_TEST_ROCBLAS_LIBRARY_DIR}"
    )
endif()
