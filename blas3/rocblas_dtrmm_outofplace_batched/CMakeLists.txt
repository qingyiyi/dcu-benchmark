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

project(rocblas_dtrmm_outofplace_batched_test LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

if(DEFINED ROCBLAS_LIBRARY AND NOT "${ROCBLAS_LIBRARY}" STREQUAL "")
    set(_rocblas_library "${ROCBLAS_LIBRARY}")
elseif(DEFINED ROCBLAS_LIBRARY_DIR AND NOT "${ROCBLAS_LIBRARY_DIR}" STREQUAL "")
    set(_rocblas_library "${ROCBLAS_LIBRARY_DIR}/librocblas.so")
else()
    message(FATAL_ERROR "Shared path configuration must define ROCBLAS_LIBRARY or ROCBLAS_LIBRARY_DIR.")
endif()

add_executable(rocblas_dtrmm_outofplace_batched_test rocblas_dtrmm_outofplace_batched_test.cpp)

set_source_files_properties(rocblas_dtrmm_outofplace_batched_test.cpp PROPERTIES LANGUAGE HIP)

target_include_directories(rocblas_dtrmm_outofplace_batched_test PRIVATE
    "${_rocblas_test_root}/common"
    "${_rocblas_test_root}/blas3/common"
    "${ROCBLAS_INCLUDE_DIR}"
)

target_compile_definitions(rocblas_dtrmm_outofplace_batched_test PRIVATE
    ROCBLAS_OPERATOR_NAME="rocblas_dtrmm_outofplace_batched"
    ROCBLAS_OPERATOR_LEVEL="blas3"
    ROCBLAS_OPERATOR_BASE_OP="trmm_outofplace"
    ROCBLAS_OPERATOR_VARIANT="batched"
    ROCBLAS_OPERATOR_PRECISION_PREFIX="d"
)

rocblas_test_apply_paths(rocblas_dtrmm_outofplace_batched_test)

if(DEFINED ROCBLAS_LIBRARY_DIR AND NOT "${ROCBLAS_LIBRARY_DIR}" STREQUAL "")
    set_target_properties(rocblas_dtrmm_outofplace_batched_test PROPERTIES
        BUILD_RPATH "${ROCBLAS_LIBRARY_DIR}"
        INSTALL_RPATH "${ROCBLAS_LIBRARY_DIR}"
    )
endif()
