#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

OPERATOR_NAME="rocblas_strmm_outofplace_batched"
OPERATOR_LEVEL="blas3"
OPERATOR_BASE_OP="trmm_outofplace"
OPERATOR_VARIANT="batched"
OPERATOR_PRECISION_PREFIX="s"

SIZE_N="${SIZE_N:-1024}"
BATCH_COUNT="${BATCH_COUNT:-8}"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"

if [ -f "${REPO_ROOT}/config/rocblas-test.env" ]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/config/rocblas-test.env"
fi

CMAKE_BIN="${CMAKE_BIN:-cmake}"

"${CMAKE_BIN}" -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${ROCBLAS_TEST_BUILD_TYPE:-Release}"
"${CMAKE_BIN}" --build "${BUILD_DIR}"
"${BUILD_DIR}/rocblas_strmm_outofplace_batched_test"
