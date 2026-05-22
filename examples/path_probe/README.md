# rocBLAS Path Probe

This probe validates the shared M0 path configuration from the consumer side. It includes the top-level `cmake/rocblas_test_paths.cmake` file and expects that file to provide the ROCm, rocBLAS, CBLAS, and BLAS paths used by generated operator tests.

Run from the repository root:

```bash
source config/rocblas-test.env
${CMAKE_BIN:-cmake} -S examples/path_probe -B build/path_probe
${CMAKE_BIN:-cmake} --build build/path_probe
./build/path_probe/path_probe
```

Expected signal:

- CMake finds the configured rocBLAS header and library paths.
- CMake finds the configured CBLAS header and BLAS library paths.
- The executable prints the path summary, `ROCBLAS_VERSION_*` macros, HIP runtime version, rocBLAS runtime version, a CBLAS header probe, and a small BLAS dot-product result.
