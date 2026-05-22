# rocblas-benchmark

Per-operator rocBLAS benchmark suite for AMD GPU systems, with generated BLAS1/BLAS2/BLAS3 C++/HIP runners, terminal summary tables, and centralized ROCm path configuration.

## Overview

`rocblas-benchmark` is a lightweight benchmark harness for rocBLAS operator coverage and performance checks. It generates one standalone test program per rocBLAS operator, so every operator can be built and run independently while still sharing common timing, reporting, path configuration, and validation utilities.

The current generated manifest is based on local rocBLAS headers reporting version `2.47.0`.

## Features

- 368 generated first-scope rocBLAS operator benchmarks.
- BLAS1, BLAS2, and BLAS3 directory layout.
- Standard and batched API coverage.
- Half and bfloat16 coverage where those APIs exist.
- One `CMakeLists.txt`, C++/HIP source file, and `run.sh` per operator.
- Centralized ROCm, rocBLAS, HIPCC, CMake, and BLAS path configuration.
- Warmup-aware timing: by default, 1 warmup call and 9 timed calls.
- Terminal-only output by default; no benchmark result files are written.
- Top-level `run_all.sh` runner with filtering and final grouped summary table.
- Coverage audit tool to verify manifest, directories, sources, CMake files, and run scripts.

## Coverage

Generated first-scope coverage:

```text
BLAS1 operators: 114
BLAS2 operators: 148
BLAS3 operators: 106
Total operators: 368
Variants: 184 standard, 184 batched
```

Deferred for later work:

```text
strided_batched APIs
ILP64/_64 APIs
ex APIs
auxiliary device memory/query APIs
kernel name/version/workspace helpers
```

## Repository Layout

```text
blas1/
  common/
  rocblas_<operator>/
    CMakeLists.txt
    run.sh
    rocblas_<operator>_test.cpp
blas2/
  common/
  rocblas_<operator>/
blas3/
  common/
  rocblas_<operator>/
common/
  shared benchmark, HIP, rocBLAS, reference, and reporting helpers
cmake/
  centralized CMake path configuration
config/
  rocblas-test.env
tools/
  generate_operators.py
  check_coverage.py
tests/
  generator and runner coverage tests
operator_manifest.json
run_all.sh
```

## Requirements

- AMD GPU with ROCm.
- rocBLAS headers and library.
- HIP compiler.
- CMake 3.18 or newer.
- Python 3.
- A CPU BLAS library for reference checks where applicable.

This repository was generated and validated in a ROCm 5.7.0 environment, but all machine-specific paths are centralized so they can be changed in one file.

## Configuration

Edit the central environment file before running benchmarks on a new system:

```bash
config/rocblas-test.env
```

Important variables:

```bash
ROCM_PATH=/opt/rocm-5.7.0
ROCBLAS_INCLUDE_DIR=/usr/local/include
ROCBLAS_LIBRARY_DIR=/opt/rocm-5.7.0/lib
CBLAS_INCLUDE_DIR=/usr/include
CBLAS_LIBRARY=/lib64/libblas.so
CMAKE_BIN=/path/to/cmake
HIPCC=/path/to/hipcc
```

Benchmark defaults are also configured there:

```bash
ROCBLAS_TEST_M=512
ROCBLAS_TEST_N=1024
ROCBLAS_TEST_K=256
ROCBLAS_TEST_BATCH_COUNT=8
ROCBLAS_TEST_WARMUP_ITERS=1
ROCBLAS_TEST_ITERS=9
ROCBLAS_TEST_TOLERANCE=1e-4
```

The default timing policy performs 10 total calls per operator: one warmup call followed by nine timed calls. Reported time and error are based on the timed calls.

## Run One Operator

Each operator directory is independently runnable:

```bash
source config/rocblas-test.env
cd blas3/rocblas_sgemm
./run.sh
```

Example output:

```text
operator=rocblas_sgemm
level=blas3
precision=s
variant=standard
size=m=8,n=8,k=4,lda=8,ldb=4,ldc=8
elapsed_ms=0.004800
gflops=0.106667
relative_error=0.000000e+00
status=pass
```

Override problem sizes without editing source files:

```bash
ROCBLAS_TEST_M=8 ROCBLAS_TEST_N=8 ROCBLAS_TEST_K=4 ./run.sh
```

## Run Multiple Operators

List all generated operators:

```bash
./run_all.sh --list
```

List only selected operators:

```bash
./run_all.sh --list --level blas3 --operator sgemm
```

Run selected operators:

```bash
ROCBLAS_TEST_M=8 ROCBLAS_TEST_N=8 ROCBLAS_TEST_K=4 ./run_all.sh --level blas3 --operator sgemm
```

`run_all.sh` continues after individual operator failures. At the end, it prints a grouped terminal summary table:

```text
Summary
group       operator               precision  variant   size                                         elapsed_ms  gflops    relative_error  status
----------  ---------------------  ---------  --------  -------------------------------------------  ----------  --------  --------------  ------
blas3/gemm  rocblas_sgemm          s          standard  m=8,n=8,k=4,lda=8,ldb=4,ldc=8                0.004800    0.106667  0.000000e+00    pass
blas3/gemm  rocblas_sgemm_batched  s          batched   m=8,n=8,k=4,lda=8,ldb=4,ldc=8,batch_count=2  0.004800    0.213333  0.000000e+00    pass
```

Rows are grouped by `level/base_op`, such as `blas3/gemm`. If any operator fails, its row is marked `fail`, the remaining operators still run, and the final `run_all.sh` exit code is non-zero.

## Coverage Audit

Run the coverage checker:

```bash
python3 tools/check_coverage.py
```

The checker verifies:

- `operator_manifest.json` counts.
- Required operator directories.
- Required source files.
- Required `CMakeLists.txt` files.
- Required `run.sh` files.
- Deferred and hard-excluded API categories.

Expected pass signal:

```text
coverage=pass
generated_operator_total=368
blas1=114
blas2=148
blas3=106
```

## Validation Commands

Useful smoke checks:

```bash
bash -n run_all.sh
python3 tools/check_coverage.py
./run_all.sh --list --level blas3 --operator sgemm
PYTHONDONTWRITEBYTECODE=1 python3 tests/m6/test_coverage_and_runner.py
```

Run a real small SGEMM benchmark:

```bash
ROCBLAS_TEST_M=8 \
ROCBLAS_TEST_N=8 \
ROCBLAS_TEST_K=4 \
ROCBLAS_TEST_BATCH_COUNT=2 \
ROCBLAS_TEST_WARMUP_ITERS=1 \
ROCBLAS_TEST_ITERS=9 \
./run_all.sh --level blas3 --operator sgemm
```

## Migration To Another Server

1. Install ROCm, rocBLAS, HIP, CMake, Python, and a CPU BLAS library.
2. Edit `config/rocblas-test.env`.
3. Run `python3 tools/check_coverage.py`.
4. Run `./run_all.sh --list`.
5. Run one small real operator smoke test:

```bash
source config/rocblas-test.env
ROCBLAS_TEST_M=8 ROCBLAS_TEST_N=8 ROCBLAS_TEST_K=4 ./blas3/rocblas_sgemm/run.sh
```

## Notes

- The benchmark harness is intended for terminal-driven development and validation.
- It does not replace rocBLAS' official benchmarking tools.
- Full project runs can take a long time because every operator keeps its own configure/build/run path.
- Use `--level` and `--operator` filters for daily smoke tests.

