#ifndef ROCBLAS_TEST_BLAS3_TEST_COMMON_HPP_
#define ROCBLAS_TEST_BLAS3_TEST_COMMON_HPP_

#include <algorithm>
#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include "bench_config.hpp"
#include "reference_blas.hpp"
#include "rocblas_test_common.hpp"
#include "terminal_report.hpp"

namespace rocblas_blas3_bench {

using rocblas_test::BenchConfig;
using rocblas_test::DeviceBuffer;
using rocblas_test::HipEventTimer;
using rocblas_test::RocblasHandle;
using rocblas_test::bench_config_from_env;
using rocblas_test::check_hip;
using rocblas_test::check_rocblas;
using rocblas_test::gflops_from_flops;
using rocblas_test::print_terminal_report;

inline int positive_or(int value, int fallback) {
  return value > 0 ? value : fallback;
}

inline std::size_t matrix_storage_size(int rows, int cols, int ld) {
  if (rows <= 0 || cols <= 0 || ld <= 0) {
    return 0;
  }
  return static_cast<std::size_t>(ld) * static_cast<std::size_t>(cols);
}

inline std::size_t vector_storage_size(int n, int inc) {
  if (n <= 0 || inc <= 0) {
    return 0;
  }
  return static_cast<std::size_t>(1 + (n - 1) * inc);
}

inline std::string size_string(int m,
                               int n,
                               int k,
                               int lda,
                               int ldb,
                               int ldc,
                               int batch_count = 1) {
  std::ostringstream out;
  out << "m=" << m << ",n=" << n << ",k=" << k << ",lda=" << lda << ",ldb=" << ldb
      << ",ldc=" << ldc;
  if (batch_count > 1) {
    out << ",batch_count=" << batch_count;
  }
  return out.str();
}

template <typename T>
inline T zero_value() {
  return T{};
}

template <typename T>
inline T one_value() {
  return static_cast<T>(1);
}

template <>
inline rocblas_float_complex one_value<rocblas_float_complex>() {
  return rocblas_float_complex{1.0F, 0.0F};
}

template <>
inline rocblas_double_complex one_value<rocblas_double_complex>() {
  return rocblas_double_complex{1.0, 0.0};
}

template <>
inline rocblas_half one_value<rocblas_half>() {
  return rocblas_test::rocblas_half_from_float(1.0F);
}

template <typename T>
inline T make_value(int index, int salt) {
  const double value = 0.125 * static_cast<double>((index % 17) + 1) +
                       0.03125 * static_cast<double>((salt % 13) + 1);
  return static_cast<T>(value);
}

template <>
inline rocblas_float_complex make_value<rocblas_float_complex>(int index, int salt) {
  return rocblas_float_complex{make_value<float>(index, salt),
                               make_value<float>(index + 3, salt + 5) * 0.5F};
}

template <>
inline rocblas_double_complex make_value<rocblas_double_complex>(int index, int salt) {
  return rocblas_double_complex{make_value<double>(index, salt),
                                make_value<double>(index + 3, salt + 5) * 0.5};
}

template <>
inline rocblas_half make_value<rocblas_half>(int index, int salt) {
  return rocblas_test::rocblas_half_from_float(make_value<float>(index, salt));
}

template <typename T>
inline std::vector<T> make_matrix(int rows, int cols, int ld, int salt) {
  std::vector<T> values(matrix_storage_size(rows, cols, ld), T{});
  for (int col = 0; col < cols; ++col) {
    for (int row = 0; row < rows; ++row) {
      values[static_cast<std::size_t>(row) + static_cast<std::size_t>(col) * ld] =
          make_value<T>(row + col * rows, salt);
    }
  }
  return values;
}

template <typename T>
inline std::vector<T> make_vector(int n, int inc, int salt) {
  std::vector<T> values(vector_storage_size(n, inc), T{});
  for (int i = 0; i < n; ++i) {
    values[static_cast<std::size_t>(i * inc)] = make_value<T>(i, salt);
  }
  return values;
}

template <typename T>
inline std::vector<T> make_ones_vector(int n, int inc) {
  std::vector<T> values(vector_storage_size(n, inc), T{});
  for (int i = 0; i < n; ++i) {
    values[static_cast<std::size_t>(i * inc)] = one_value<T>();
  }
  return values;
}

template <typename T>
inline std::vector<T> make_identity_matrix(int n, int ld) {
  std::vector<T> values(matrix_storage_size(n, n, ld), T{});
  for (int i = 0; i < n; ++i) {
    values[static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * ld] = one_value<T>();
  }
  return values;
}

template <typename T>
inline std::vector<T> make_batched(int batch_count, std::size_t stride, int salt) {
  std::vector<T> values(static_cast<std::size_t>(batch_count) * stride, T{});
  for (int batch = 0; batch < batch_count; ++batch) {
    for (std::size_t i = 0; i < stride; ++i) {
      values[static_cast<std::size_t>(batch) * stride + i] =
          make_value<T>(static_cast<int>(i), salt + batch * 17);
    }
  }
  return values;
}

template <typename T>
inline std::vector<T> make_batched_identity(int batch_count, int n, int ld) {
  const std::size_t stride = matrix_storage_size(n, n, ld);
  std::vector<T> values(static_cast<std::size_t>(batch_count) * stride, T{});
  for (int batch = 0; batch < batch_count; ++batch) {
    for (int i = 0; i < n; ++i) {
      values[static_cast<std::size_t>(batch) * stride + static_cast<std::size_t>(i) +
             static_cast<std::size_t>(i) * ld] = one_value<T>();
    }
  }
  return values;
}

template <typename T>
inline std::vector<T> copy_matrix_layout(const std::vector<T>& source,
                                         int rows,
                                         int cols,
                                         int source_ld,
                                         int dest_ld) {
  std::vector<T> dest(matrix_storage_size(rows, cols, dest_ld), T{});
  for (int col = 0; col < cols; ++col) {
    for (int row = 0; row < rows; ++row) {
      dest[static_cast<std::size_t>(row) + static_cast<std::size_t>(col) * dest_ld] =
          source[static_cast<std::size_t>(row) + static_cast<std::size_t>(col) * source_ld];
    }
  }
  return dest;
}

template <typename T>
inline std::vector<T> copy_batched_matrix_layout(const std::vector<T>& source,
                                                 int batch_count,
                                                 int rows,
                                                 int cols,
                                                 int source_ld,
                                                 int dest_ld) {
  const std::size_t source_stride = matrix_storage_size(rows, cols, source_ld);
  const std::size_t dest_stride = matrix_storage_size(rows, cols, dest_ld);
  std::vector<T> dest(static_cast<std::size_t>(batch_count) * dest_stride, T{});
  for (int batch = 0; batch < batch_count; ++batch) {
    for (int col = 0; col < cols; ++col) {
      for (int row = 0; row < rows; ++row) {
        dest[static_cast<std::size_t>(batch) * dest_stride + static_cast<std::size_t>(row) +
             static_cast<std::size_t>(col) * dest_ld] =
            source[static_cast<std::size_t>(batch) * source_stride +
                   static_cast<std::size_t>(row) + static_cast<std::size_t>(col) * source_ld];
      }
    }
  }
  return dest;
}

template <typename T>
inline DeviceBuffer<T*> make_pointer_array(DeviceBuffer<T>& buffer,
                                           std::size_t stride,
                                           int batch_count) {
  std::vector<T*> host_ptrs(static_cast<std::size_t>(batch_count), nullptr);
  for (int batch = 0; batch < batch_count; ++batch) {
    host_ptrs[static_cast<std::size_t>(batch)] =
        buffer.data() + static_cast<std::size_t>(batch) * stride;
  }
  DeviceBuffer<T*> device_ptrs(host_ptrs.size());
  device_ptrs.copy_from_host(host_ptrs.data(), host_ptrs.size());
  return device_ptrs;
}

template <typename T>
inline double matrix_error(const std::vector<T>& actual, const std::vector<T>& expected) {
  return rocblas_test::max_relative_error(actual.data(), expected.data(), expected.size());
}

inline void emit_report(const char* operator_name,
                        const char* precision,
                        const char* variant,
                        const std::string& size,
                        double elapsed_ms,
                        double flops,
                        double relative_error,
                        bool passed) {
  rocblas_test::TerminalReport report(operator_name,
                                      "blas3",
                                      precision,
                                      variant,
                                      size,
                                      elapsed_ms,
                                      gflops_from_flops(flops, elapsed_ms),
                                      relative_error,
                                      passed);
  print_terminal_report(report);
}

template <typename T, typename ScalarT, typename Call>
int run_gemm(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int k = positive_or(config.k, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, k), k);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_matrix<T>(m, k, lda, static_cast<int>(config.seed));
  const std::vector<T> host_b = make_matrix<T>(k, n, ldb, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c = make_matrix<T>(m, n, ldc, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_c = initial_c;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_operation_none, rocblas_operation_none, m, n, k,
                       &alpha, da.data(), lda, db.data(), ldb, &beta, dc.data(), ldc),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_operation_none, rocblas_operation_none, m, n, k,
                     &alpha, da.data(), lda, db.data(), ldb, &beta, dc.data(), ldc),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, k, lda, ldb, ldc), elapsed_ms,
              2.0 * m * n * k, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_gemm_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int k = positive_or(config.k, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, k), k);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(m, k, lda);
  const std::size_t b_stride = matrix_storage_size(k, n, ldb);
  const std::size_t c_stride = matrix_storage_size(m, n, ldc);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> host_b =
      make_batched<T>(batch_count, b_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c =
      make_batched<T>(batch_count, c_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_c = initial_c;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> db_ptrs = make_pointer_array(db, b_stride, batch_count);
  DeviceBuffer<T*> dc_ptrs = make_pointer_array(dc, c_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* b_array = reinterpret_cast<const T* const*>(db_ptrs.data());
  T* const* c_array = reinterpret_cast<T* const*>(dc_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_operation_none, rocblas_operation_none, m, n, k,
                       &alpha, a_array, lda, b_array, ldb, &beta, c_array, ldc, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_operation_none, rocblas_operation_none, m, n, k,
                     &alpha, a_array, lda, b_array, ldb, &beta, c_array, ldc, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, k, lda, ldb, ldc, batch_count),
              elapsed_ms, 2.0 * m * n * k * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_symm(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, m), m);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_matrix<T>(m, m, lda, static_cast<int>(config.seed));
  const std::vector<T> host_b = make_matrix<T>(m, n, ldb, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c = make_matrix<T>(m, n, ldc, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_c = initial_c;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, m, n, &alpha,
                       da.data(), lda, db.data(), ldb, &beta, dc.data(), ldc),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, m, n, &alpha,
                     da.data(), lda, db.data(), ldb, &beta, dc.data(), ldc),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, m, lda, ldb, ldc), elapsed_ms,
              2.0 * m * m * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_symm_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, m), m);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(m, m, lda);
  const std::size_t b_stride = matrix_storage_size(m, n, ldb);
  const std::size_t c_stride = matrix_storage_size(m, n, ldc);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> host_b =
      make_batched<T>(batch_count, b_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c =
      make_batched<T>(batch_count, c_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_c = initial_c;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> db_ptrs = make_pointer_array(db, b_stride, batch_count);
  DeviceBuffer<T*> dc_ptrs = make_pointer_array(dc, c_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* b_array = reinterpret_cast<const T* const*>(db_ptrs.data());
  T* const* c_array = reinterpret_cast<T* const*>(dc_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, m, n, &alpha,
                       a_array, lda, b_array, ldb, &beta, c_array, ldc, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, m, n, &alpha,
                     a_array, lda, b_array, ldb, &beta, c_array, ldc, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, m, lda, ldb, ldc, batch_count),
              elapsed_ms, 2.0 * m * m * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename AlphaT, typename BetaT, typename Call>
int run_rankk(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int k = positive_or(config.k, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int ldc = std::max(positive_or(config.ldc, n), n);
  const AlphaT alpha = zero_value<AlphaT>();
  const BetaT beta = one_value<BetaT>();
  const std::vector<T> host_a = make_matrix<T>(n, k, lda, static_cast<int>(config.seed));
  const std::vector<T> initial_c(matrix_storage_size(n, n, ldc), T{});
  const std::vector<T> expected_c = initial_c;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dc(initial_c.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                       da.data(), lda, &beta, dc.data(), ldc),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                     da.data(), lda, &beta, dc.data(), ldc),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(n, n, k, lda, 0, ldc), elapsed_ms,
              2.0 * n * n * k, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename AlphaT, typename BetaT, typename Call>
int run_rankk_batched(const char* operator_name,
                      const char* precision,
                      const char* variant,
                      Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int k = positive_or(config.k, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int ldc = std::max(positive_or(config.ldc, n), n);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(n, k, lda);
  const std::size_t c_stride = matrix_storage_size(n, n, ldc);
  const AlphaT alpha = zero_value<AlphaT>();
  const BetaT beta = one_value<BetaT>();
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> initial_c(static_cast<std::size_t>(batch_count) * c_stride, T{});
  const std::vector<T> expected_c = initial_c;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dc(initial_c.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dc_ptrs = make_pointer_array(dc, c_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  T* const* c_array = reinterpret_cast<T* const*>(dc_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                       a_array, lda, &beta, c_array, ldc, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                     a_array, lda, &beta, c_array, ldc, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(n, n, k, lda, 0, ldc, batch_count),
              elapsed_ms, 2.0 * n * n * k * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename AlphaT, typename BetaT, typename Call>
int run_rank2k(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int k = positive_or(config.k, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int ldb = std::max(positive_or(config.ldb, n), n);
  const int ldc = std::max(positive_or(config.ldc, n), n);
  const AlphaT alpha = zero_value<AlphaT>();
  const BetaT beta = one_value<BetaT>();
  const std::vector<T> host_a = make_matrix<T>(n, k, lda, static_cast<int>(config.seed));
  const std::vector<T> host_b = make_matrix<T>(n, k, ldb, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c(matrix_storage_size(n, n, ldc), T{});
  const std::vector<T> expected_c = initial_c;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                       da.data(), lda, db.data(), ldb, &beta, dc.data(), ldc),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                     da.data(), lda, db.data(), ldb, &beta, dc.data(), ldc),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(n, n, k, lda, ldb, ldc), elapsed_ms,
              4.0 * n * n * k, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename AlphaT, typename BetaT, typename Call>
int run_rank2k_batched(const char* operator_name,
                       const char* precision,
                       const char* variant,
                       Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int k = positive_or(config.k, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int ldb = std::max(positive_or(config.ldb, n), n);
  const int ldc = std::max(positive_or(config.ldc, n), n);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(n, k, lda);
  const std::size_t b_stride = matrix_storage_size(n, k, ldb);
  const std::size_t c_stride = matrix_storage_size(n, n, ldc);
  const AlphaT alpha = zero_value<AlphaT>();
  const BetaT beta = one_value<BetaT>();
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> host_b =
      make_batched<T>(batch_count, b_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c(static_cast<std::size_t>(batch_count) * c_stride, T{});
  const std::vector<T> expected_c = initial_c;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> db_ptrs = make_pointer_array(db, b_stride, batch_count);
  DeviceBuffer<T*> dc_ptrs = make_pointer_array(dc, c_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* b_array = reinterpret_cast<const T* const*>(db_ptrs.data());
  T* const* c_array = reinterpret_cast<T* const*>(dc_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                       a_array, lda, b_array, ldb, &beta, c_array, ldc, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                     a_array, lda, b_array, ldb, &beta, c_array, ldc, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(n, n, k, lda, ldb, ldc, batch_count),
              elapsed_ms, 4.0 * n * n * k * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_trmm(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, m), m);
  const ScalarT alpha = one_value<ScalarT>();
  const std::vector<T> host_a = make_identity_matrix<T>(m, lda);
  const std::vector<T> initial_b = make_matrix<T>(m, n, ldb, static_cast<int>(config.seed) + 11);
  const std::vector<T> expected_b = initial_b;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(initial_b.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    db.copy_from_host(initial_b.data(), initial_b.size());
    check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_non_unit, m, n, &alpha, da.data(), lda, db.data(), ldb),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  db.copy_from_host(initial_b.data(), initial_b.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_non_unit, m, n, &alpha, da.data(), lda, db.data(), ldb),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_b(initial_b.size());
  db.copy_to_host(actual_b.data(), actual_b.size());
  const double error = matrix_error(actual_b, expected_b);
  emit_report(operator_name, precision, variant, size_string(m, n, m, lda, ldb, ldb), elapsed_ms,
              2.0 * m * m * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_trmm_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, m), m);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(m, m, lda);
  const std::size_t b_stride = matrix_storage_size(m, n, ldb);
  const ScalarT alpha = one_value<ScalarT>();
  const std::vector<T> host_a = make_batched_identity<T>(batch_count, m, lda);
  const std::vector<T> initial_b =
      make_batched<T>(batch_count, b_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> expected_b = initial_b;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(initial_b.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> db_ptrs = make_pointer_array(db, b_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  T* const* b_array = reinterpret_cast<T* const*>(db_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    db.copy_from_host(initial_b.data(), initial_b.size());
    check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_non_unit, m, n, &alpha, a_array, lda, b_array, ldb,
                       batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  db.copy_from_host(initial_b.data(), initial_b.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_non_unit, m, n, &alpha, a_array, lda, b_array, ldb,
                     batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_b(initial_b.size());
  db.copy_to_host(actual_b.data(), actual_b.size());
  const double error = matrix_error(actual_b, expected_b);
  emit_report(operator_name, precision, variant, size_string(m, n, m, lda, ldb, ldb, batch_count),
              elapsed_ms, 2.0 * m * m * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_trmm_outofplace(const char* operator_name,
                        const char* precision,
                        const char* variant,
                        Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, m), m);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const ScalarT alpha = one_value<ScalarT>();
  const std::vector<T> host_a = make_identity_matrix<T>(m, lda);
  const std::vector<T> host_b = make_matrix<T>(m, n, ldb, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c(matrix_storage_size(m, n, ldc), T{});
  const std::vector<T> expected_c = copy_matrix_layout(host_b, m, n, ldb, ldc);
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_non_unit, m, n, &alpha, da.data(), lda, db.data(), ldb,
                       dc.data(), ldc),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_non_unit, m, n, &alpha, da.data(), lda, db.data(), ldb,
                     dc.data(), ldc),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, m, lda, ldb, ldc), elapsed_ms,
              2.0 * m * m * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_trmm_outofplace_batched(const char* operator_name,
                                const char* precision,
                                const char* variant,
                                Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, m), m);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(m, m, lda);
  const std::size_t b_stride = matrix_storage_size(m, n, ldb);
  const std::size_t c_stride = matrix_storage_size(m, n, ldc);
  const ScalarT alpha = one_value<ScalarT>();
  const std::vector<T> host_a = make_batched_identity<T>(batch_count, m, lda);
  const std::vector<T> host_b =
      make_batched<T>(batch_count, b_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c(static_cast<std::size_t>(batch_count) * c_stride, T{});
  const std::vector<T> expected_c =
      copy_batched_matrix_layout(host_b, batch_count, m, n, ldb, ldc);
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> db_ptrs = make_pointer_array(db, b_stride, batch_count);
  DeviceBuffer<T*> dc_ptrs = make_pointer_array(dc, c_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* b_array = reinterpret_cast<const T* const*>(db_ptrs.data());
  T* const* c_array = reinterpret_cast<T* const*>(dc_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_non_unit, m, n, &alpha, a_array, lda, b_array, ldb,
                       c_array, ldc, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_side_left, rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_non_unit, m, n, &alpha, a_array, lda, b_array, ldb, c_array,
                     ldc, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, m, lda, ldb, ldc, batch_count),
              elapsed_ms, 2.0 * m * m * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_trsm(const char* operator_name, const char* precision, const char* variant, Call call) {
  return run_trmm<T, ScalarT>(operator_name, precision, variant, call);
}

template <typename T, typename ScalarT, typename Call>
int run_trsm_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  return run_trmm_batched<T, ScalarT>(operator_name, precision, variant, call);
}

template <typename T, typename Call>
int run_trtri(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int ldinv = std::max(positive_or(config.ldc, n), n);
  const std::vector<T> host_a = make_identity_matrix<T>(n, lda);
  const std::vector<T> initial_inv(matrix_storage_size(n, n, ldinv), T{});
  const std::vector<T> expected_inv = make_identity_matrix<T>(n, ldinv);
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dinv(initial_inv.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dinv.copy_from_host(initial_inv.data(), initial_inv.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_diagonal_non_unit, n, da.data(),
                       lda, dinv.data(), ldinv),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dinv.copy_from_host(initial_inv.data(), initial_inv.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_diagonal_non_unit, n, da.data(),
                     lda, dinv.data(), ldinv),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_inv(initial_inv.size());
  dinv.copy_to_host(actual_inv.data(), actual_inv.size());
  const double error = matrix_error(actual_inv, expected_inv);
  emit_report(operator_name, precision, variant, size_string(n, n, n, lda, 0, ldinv), elapsed_ms,
              1.0 * n * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_trtri_batched(const char* operator_name,
                      const char* precision,
                      const char* variant,
                      Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int ldinv = std::max(positive_or(config.ldc, n), n);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(n, n, lda);
  const std::size_t inv_stride = matrix_storage_size(n, n, ldinv);
  const std::vector<T> host_a = make_batched_identity<T>(batch_count, n, lda);
  const std::vector<T> initial_inv(static_cast<std::size_t>(batch_count) * inv_stride, T{});
  std::vector<T> expected_inv(static_cast<std::size_t>(batch_count) * inv_stride, T{});
  const std::vector<T> one_inv = make_identity_matrix<T>(n, ldinv);
  for (int batch = 0; batch < batch_count; ++batch) {
    std::copy(one_inv.begin(),
              one_inv.end(),
              expected_inv.begin() + static_cast<std::size_t>(batch) * inv_stride);
  }
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dinv(initial_inv.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dinv_ptrs = make_pointer_array(dinv, inv_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  T* const* inv_array = reinterpret_cast<T* const*>(dinv_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dinv.copy_from_host(initial_inv.data(), initial_inv.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_diagonal_non_unit, n, a_array,
                       lda, inv_array, ldinv, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dinv.copy_from_host(initial_inv.data(), initial_inv.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_diagonal_non_unit, n, a_array, lda,
                     inv_array, ldinv, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_inv(initial_inv.size());
  dinv.copy_to_host(actual_inv.data(), actual_inv.size());
  const double error = matrix_error(actual_inv, expected_inv);
  emit_report(operator_name, precision, variant, size_string(n, n, n, lda, 0, ldinv, batch_count),
              elapsed_ms, 1.0 * n * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_dgmm(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const int incx = positive_or(config.incx, 1);
  const std::vector<T> host_a = make_matrix<T>(m, n, lda, static_cast<int>(config.seed));
  const std::vector<T> host_x = make_ones_vector<T>(n, incx);
  const std::vector<T> initial_c(matrix_storage_size(m, n, ldc), T{});
  const std::vector<T> expected_c = copy_matrix_layout(host_a, m, n, lda, ldc);
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dc(initial_c.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_side_right, m, n, da.data(), lda, dx.data(), incx,
                       dc.data(), ldc),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_side_right, m, n, da.data(), lda, dx.data(), incx,
                     dc.data(), ldc),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, n, lda, 0, ldc), elapsed_ms,
              1.0 * m * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_dgmm_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(m, n, lda);
  const std::size_t c_stride = matrix_storage_size(m, n, ldc);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  std::vector<T> host_x(static_cast<std::size_t>(batch_count) * x_stride, T{});
  for (int batch = 0; batch < batch_count; ++batch) {
    for (int i = 0; i < n; ++i) {
      host_x[static_cast<std::size_t>(batch) * x_stride + static_cast<std::size_t>(i * incx)] =
          one_value<T>();
    }
  }
  const std::vector<T> initial_c(static_cast<std::size_t>(batch_count) * c_stride, T{});
  const std::vector<T> expected_c =
      copy_batched_matrix_layout(host_a, batch_count, m, n, lda, ldc);
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dc(initial_c.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dc_ptrs = make_pointer_array(dc, c_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* c_array = reinterpret_cast<T* const*>(dc_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_side_right, m, n, a_array, lda, x_array, incx,
                       c_array, ldc, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_side_right, m, n, a_array, lda, x_array, incx, c_array,
                     ldc, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, n, lda, 0, ldc, batch_count),
              elapsed_ms, 1.0 * m * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_geam(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, m), m);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_matrix<T>(m, n, lda, static_cast<int>(config.seed));
  const std::vector<T> host_b = make_matrix<T>(m, n, ldb, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c(matrix_storage_size(m, n, ldc), T{});
  const std::vector<T> expected_c = copy_matrix_layout(host_b, m, n, ldb, ldc);
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_operation_none, rocblas_operation_none, m, n, &alpha,
                       da.data(), lda, &beta, db.data(), ldb, dc.data(), ldc),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_operation_none, rocblas_operation_none, m, n, &alpha,
                     da.data(), lda, &beta, db.data(), ldb, dc.data(), ldc),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, 0, lda, ldb, ldc), elapsed_ms,
              2.0 * m * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_geam_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int ldb = std::max(positive_or(config.ldb, m), m);
  const int ldc = std::max(positive_or(config.ldc, m), m);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(m, n, lda);
  const std::size_t b_stride = matrix_storage_size(m, n, ldb);
  const std::size_t c_stride = matrix_storage_size(m, n, ldc);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> host_b =
      make_batched<T>(batch_count, b_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_c(static_cast<std::size_t>(batch_count) * c_stride, T{});
  const std::vector<T> expected_c =
      copy_batched_matrix_layout(host_b, batch_count, m, n, ldb, ldc);
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> db(host_b.size());
  DeviceBuffer<T> dc(initial_c.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> db_ptrs = make_pointer_array(db, b_stride, batch_count);
  DeviceBuffer<T*> dc_ptrs = make_pointer_array(dc, c_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* b_array = reinterpret_cast<const T* const*>(db_ptrs.data());
  T* const* c_array = reinterpret_cast<T* const*>(dc_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  db.copy_from_host(host_b.data(), host_b.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dc.copy_from_host(initial_c.data(), initial_c.size());
    check_rocblas(call(handle.get(), rocblas_operation_none, rocblas_operation_none, m, n, &alpha,
                       a_array, lda, &beta, b_array, ldb, c_array, ldc, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dc.copy_from_host(initial_c.data(), initial_c.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_operation_none, rocblas_operation_none, m, n, &alpha,
                     a_array, lda, &beta, b_array, ldb, c_array, ldc, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_c(initial_c.size());
  dc.copy_to_host(actual_c.data(), actual_c.size());
  const double error = matrix_error(actual_c, expected_c);
  emit_report(operator_name, precision, variant, size_string(m, n, 0, lda, ldb, ldc, batch_count),
              elapsed_ms, 2.0 * m * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

}  // namespace rocblas_blas3_bench

#endif  // ROCBLAS_TEST_BLAS3_TEST_COMMON_HPP_
