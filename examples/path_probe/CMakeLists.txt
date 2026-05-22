cmake_minimum_required(VERSION 3.18)

set(_rocblas_test_root "${CMAKE_CURRENT_LIST_DIR}/../..")
set(_rocblas_test_paths "${_rocblas_test_root}/cmake/rocblas_test_paths.cmake")

if(NOT EXISTS "${_rocblas_test_paths}")
    message(FATAL_ERROR
        "Missing shared path configuration: ${_rocblas_test_paths}\n"
        "Run this probe after the M0 implementation worker creates cmake/rocblas_test_paths.cmake.")
endif()

include("${_rocblas_test_paths}")

if(DEFINED BLAS_LIBRARY AND NOT DEFINED CBLAS_LIBRARY)
    set(CBLAS_LIBRARY "${BLAS_LIBRARY}")
endif()

if(DEFINED ROCM_PATH AND NOT "${ROCM_PATH}" STREQUAL "")
    list(PREPEND CMAKE_PREFIX_PATH
        "${ROCM_PATH}"
        "${ROCM_PATH}/hip"
        "${ROCM_PATH}/lib/cmake"
    )
endif()

project(rocblas_path_probe LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

set(_required_path_vars
    ROCM_PATH
    ROCBLAS_INCLUDE_DIR
    CBLAS_INCLUDE_DIR
    CBLAS_LIBRARY
)

foreach(_var IN LISTS _required_path_vars)
    if(NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
        message(FATAL_ERROR
            "Shared path configuration did not define ${_var}. "
            "Update cmake/rocblas_test_paths.cmake or config/rocblas-test.env.")
    endif()
endforeach()

if(DEFINED ROCBLAS_LIBRARY AND NOT "${ROCBLAS_LIBRARY}" STREQUAL "")
    set(_rocblas_library "${ROCBLAS_LIBRARY}")
elseif(DEFINED ROCBLAS_LIBRARY_DIR AND NOT "${ROCBLAS_LIBRARY_DIR}" STREQUAL "")
    set(_rocblas_library "${ROCBLAS_LIBRARY_DIR}/librocblas.so")
else()
    message(FATAL_ERROR
        "Shared path configuration must define ROCBLAS_LIBRARY or ROCBLAS_LIBRARY_DIR.")
endif()

if(NOT DEFINED ROCBLAS_LIBRARY_DIR OR "${ROCBLAS_LIBRARY_DIR}" STREQUAL "")
    get_filename_component(ROCBLAS_LIBRARY_DIR "${_rocblas_library}" DIRECTORY)
endif()

foreach(_path
    "${ROCM_PATH}"
    "${ROCBLAS_INCLUDE_DIR}"
    "${ROCBLAS_LIBRARY_DIR}"
    "${CBLAS_INCLUDE_DIR}"
    "${CBLAS_LIBRARY}"
    "${_rocblas_library}"
)
    if(NOT EXISTS "${_path}")
        message(FATAL_ERROR "Configured path does not exist: ${_path}")
    endif()
endforeach()

add_executable(path_probe path_probe.hip)

target_include_directories(path_probe PRIVATE
    "${ROCBLAS_INCLUDE_DIR}"
    "${CBLAS_INCLUDE_DIR}"
)

target_compile_definitions(path_probe PRIVATE
    ROCM_PATH_VALUE="${ROCM_PATH}"
    ROCBLAS_INCLUDE_DIR_VALUE="${ROCBLAS_INCLUDE_DIR}"
    ROCBLAS_LIBRARY_VALUE="${_rocblas_library}"
    CBLAS_INCLUDE_DIR_VALUE="${CBLAS_INCLUDE_DIR}"
    CBLAS_LIBRARY_VALUE="${CBLAS_LIBRARY}"
)

target_link_libraries(path_probe PRIVATE
    "${_rocblas_library}"
    "${CBLAS_LIBRARY}"
)

set_target_properties(path_probe PROPERTIES
    BUILD_RPATH "${ROCBLAS_LIBRARY_DIR}"
    INSTALL_RPATH "${ROCBLAS_LIBRARY_DIR}"
)

message(STATUS "rocBLAS test path probe configuration")
message(STATUS "  ROCM_PATH=${ROCM_PATH}")
message(STATUS "  ROCBLAS_INCLUDE_DIR=${ROCBLAS_INCLUDE_DIR}")
message(STATUS "  ROCBLAS_LIBRARY=${_rocblas_library}")
message(STATUS "  CBLAS_INCLUDE_DIR=${CBLAS_INCLUDE_DIR}")
message(STATUS "  CBLAS_LIBRARY=${CBLAS_LIBRARY}")
