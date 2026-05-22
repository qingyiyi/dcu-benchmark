#ifndef ROCBLAS_TEST_COMMON_BENCH_CONFIG_HPP_
#define ROCBLAS_TEST_COMMON_BENCH_CONFIG_HPP_

#include <cstdlib>
#include <string>

namespace rocblas_test {

struct BenchConfig {
  int n = 1024;
  int m = 512;
  int k = 256;
  int incx = 1;
  int incy = 1;
  int lda = 0;
  int ldb = 0;
  int ldc = 0;
  int batch_count = 8;
  int warmup_iters = 1;
  int iters = 9;
  double tolerance = 1.0e-4;
  unsigned int seed = 12345;

  int effective_lda() const { return lda > 0 ? lda : m; }
  int effective_ldb() const { return ldb > 0 ? ldb : k; }
  int effective_ldc() const { return ldc > 0 ? ldc : m; }
};

inline int env_int(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return fallback;
  }
  return std::atoi(value);
}

inline double env_double(const char* name, double fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return fallback;
  }
  return std::atof(value);
}

inline BenchConfig bench_config_from_env() {
  BenchConfig config;
  config.n = env_int("ROCBLAS_TEST_N", config.n);
  config.m = env_int("ROCBLAS_TEST_M", config.m);
  config.k = env_int("ROCBLAS_TEST_K", config.k);
  config.incx = env_int("ROCBLAS_TEST_INCX", config.incx);
  config.incy = env_int("ROCBLAS_TEST_INCY", config.incy);
  config.lda = env_int("ROCBLAS_TEST_LDA", config.lda);
  config.ldb = env_int("ROCBLAS_TEST_LDB", config.ldb);
  config.ldc = env_int("ROCBLAS_TEST_LDC", config.ldc);
  config.batch_count = env_int("ROCBLAS_TEST_BATCH_COUNT", config.batch_count);
  config.warmup_iters = env_int("ROCBLAS_TEST_WARMUP_ITERS", config.warmup_iters);
  config.iters = env_int("ROCBLAS_TEST_ITERS", config.iters);
  config.tolerance = env_double("ROCBLAS_TEST_TOLERANCE", config.tolerance);
  config.seed = static_cast<unsigned int>(env_int("ROCBLAS_TEST_SEED", static_cast<int>(config.seed)));
  return config;
}

}  // namespace rocblas_test

#endif  // ROCBLAS_TEST_COMMON_BENCH_CONFIG_HPP_
