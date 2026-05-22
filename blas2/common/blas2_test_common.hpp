#ifndef ROCBLAS_TEST_BLAS2_TEST_COMMON_HPP_
#define ROCBLAS_TEST_BLAS2_TEST_COMMON_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include "bench_config.hpp"
#include "reference_blas.hpp"
#include "rocblas_test_common.hpp"
#include "terminal_report.hpp"

namespace rocblas_blas2_bench {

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

inline std::size_t vector_storage_size(int n, int inc) {
  if (n <= 0) {
    return 0;
  }
  return static_cast<std::size_t>(1 + (n - 1) * inc);
}

inline std::size_t matrix_storage_size(int rows, int cols, int ld) {
  if (rows <= 0 || cols <= 0 || ld <= 0) {
    return 0;
  }
  return static_cast<std::size_t>(ld) * static_cast<std::size_t>(cols);
}

inline std::size_t packed_storage_size(int n) {
  return n <= 0 ? 0 : static_cast<std::size_t>(n) * static_cast<std::size_t>(n + 1) / 2U;
}

inline std::string size_string(int m, int n, int lda, int incx, int incy, int batch_count = 1) {
  std::ostringstream out;
  out << "m=" << m << ",n=" << n << ",lda=" << lda << ",incx=" << incx
      << ",incy=" << incy;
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

template <typename T>
inline std::vector<T> make_vector(int n, int inc, int salt) {
  std::vector<T> values(vector_storage_size(n, inc), T{});
  for (int i = 0; i < n; ++i) {
    values[static_cast<std::size_t>(i * inc)] = make_value<T>(i, salt);
  }
  return values;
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
inline std::vector<T> make_packed(int n, int salt) {
  std::vector<T> values(packed_storage_size(n), T{});
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = make_value<T>(static_cast<int>(i), salt);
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
inline std::vector<T> make_batched_zero(int batch_count, std::size_t stride) {
  return std::vector<T>(static_cast<std::size_t>(batch_count) * stride, T{});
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
inline double vector_error(const std::vector<T>& actual, const std::vector<T>& expected) {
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
                                      "blas2",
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
int run_gemv(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();

  const std::vector<T> host_a = make_matrix<T>(m, n, lda, static_cast<int>(config.seed));
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y = make_vector<T>(m, incy, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;

  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_operation_none, m, n, &alpha, da.data(), lda,
                       dx.data(), incx, &beta, dy.data(), incy),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_operation_none, m, n, &alpha, da.data(), lda,
                     dx.data(), incx, &beta, dy.data(), incy),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(m, n, lda, incx, incy), elapsed_ms,
              2.0 * m * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_gemv_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(m, n, lda);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t y_stride = vector_storage_size(m, incy);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();

  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y =
      make_batched<T>(batch_count, y_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;

  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, y_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* y_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_operation_none, m, n, &alpha, a_array, lda, x_array,
                       incx, &beta, y_array, incy, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_operation_none, m, n, &alpha, a_array, lda, x_array,
                     incx, &beta, y_array, incy, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(m, n, lda, incx, incy, batch_count),
              elapsed_ms, 2.0 * m * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_gbmv(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 2);
  const int n = positive_or(config.n, 2);
  const int kl = std::min(1, std::max(0, m - 1));
  const int ku = std::min(1, std::max(0, n - 1));
  const int lda = kl + ku + 1;
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_matrix<T>(lda, n, lda, static_cast<int>(config.seed));
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y = make_vector<T>(m, incy, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;

  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_operation_none, m, n, kl, ku, &alpha, da.data(), lda,
                       dx.data(), incx, &beta, dy.data(), incy),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_operation_none, m, n, kl, ku, &alpha, da.data(), lda,
                     dx.data(), incx, &beta, dy.data(), incy),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());
  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(m, n, lda, incx, incy), elapsed_ms,
              2.0 * m * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_gbmv_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 2);
  const int n = positive_or(config.n, 2);
  const int kl = std::min(1, std::max(0, m - 1));
  const int ku = std::min(1, std::max(0, n - 1));
  const int lda = kl + ku + 1;
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(lda, n, lda);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t y_stride = vector_storage_size(m, incy);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y =
      make_batched<T>(batch_count, y_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;

  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, y_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* y_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_operation_none, m, n, kl, ku, &alpha, a_array, lda,
                       x_array, incx, &beta, y_array, incy, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_operation_none, m, n, kl, ku, &alpha, a_array, lda,
                     x_array, incx, &beta, y_array, incy, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());
  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(m, n, lda, incx, incy, batch_count),
              elapsed_ms, 2.0 * m * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_symv(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_matrix<T>(n, n, lda, static_cast<int>(config.seed));
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, da.data(), lda, dx.data(),
                       incx, &beta, dy.data(), incy),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, da.data(), lda, dx.data(), incx,
                     &beta, dy.data(), incy),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());
  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incy), elapsed_ms,
              2.0 * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_symv_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(n, n, lda);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t y_stride = vector_storage_size(n, incy);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y =
      make_batched<T>(batch_count, y_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, y_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* y_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, a_array, lda, x_array, incx,
                       &beta, y_array, incy, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, a_array, lda, x_array, incx,
                     &beta, y_array, incy, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());
  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incy, batch_count),
              elapsed_ms, 2.0 * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_band_symv(const char* operator_name,
                  const char* precision,
                  const char* variant,
                  Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 2);
  const int k = std::min(1, std::max(0, n - 1));
  const int lda = k + 1;
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_matrix<T>(lda, n, lda, static_cast<int>(config.seed));
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, k, &alpha, da.data(), lda, dx.data(),
                       incx, &beta, dy.data(), incy),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, k, &alpha, da.data(), lda, dx.data(),
                     incx, &beta, dy.data(), incy),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());
  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incy), elapsed_ms,
              2.0 * n * (k + 1), error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_band_symv_batched(const char* operator_name,
                          const char* precision,
                          const char* variant,
                          Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 2);
  const int k = std::min(1, std::max(0, n - 1));
  const int lda = k + 1;
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(lda, n, lda);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t y_stride = vector_storage_size(n, incy);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_a = make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y =
      make_batched<T>(batch_count, y_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, y_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* y_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, k, &alpha, a_array, lda, x_array,
                       incx, &beta, y_array, incy, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, k, &alpha, a_array, lda, x_array, incx,
                     &beta, y_array, incy, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());
  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incy, batch_count),
              elapsed_ms, 2.0 * n * (k + 1) * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_packed_mv(const char* operator_name,
                  const char* precision,
                  const char* variant,
                  Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_ap = make_packed<T>(n, static_cast<int>(config.seed));
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;
  DeviceBuffer<T> dap(host_ap.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  RocblasHandle handle;
  dap.copy_from_host(host_ap.data(), host_ap.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dap.data(), dx.data(), incx,
                       &beta, dy.data(), incy),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dap.data(), dx.data(), incx,
                     &beta, dy.data(), incy),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());
  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(n, n, 0, incx, incy), elapsed_ms,
              2.0 * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_packed_mv_batched(const char* operator_name,
                          const char* precision,
                          const char* variant,
                          Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t ap_stride = packed_storage_size(n);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t y_stride = vector_storage_size(n, incy);
  const ScalarT alpha = zero_value<ScalarT>();
  const ScalarT beta = one_value<ScalarT>();
  const std::vector<T> host_ap =
      make_batched<T>(batch_count, ap_stride, static_cast<int>(config.seed));
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_y =
      make_batched<T>(batch_count, y_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> expected_y = initial_y;
  DeviceBuffer<T> dap(host_ap.size());
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  DeviceBuffer<T*> dap_ptrs = make_pointer_array(dap, ap_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, y_stride, batch_count);
  const T* const* ap_array = reinterpret_cast<const T* const*>(dap_ptrs.data());
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* y_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  dap.copy_from_host(host_ap.data(), host_ap.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, ap_array, x_array, incx,
                       &beta, y_array, incy, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, ap_array, x_array, incx, &beta,
                     y_array, incy, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());
  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, size_string(n, n, 0, incx, incy, batch_count),
              elapsed_ms, 2.0 * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_ger(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x = make_vector<T>(m, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> host_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 23);
  const std::vector<T> initial_a = make_matrix<T>(m, n, lda, static_cast<int>(config.seed));
  const std::vector<T> expected_a = initial_a;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(host_y.size());
  DeviceBuffer<T> da(initial_a.size());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  dy.copy_from_host(host_y.data(), host_y.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    da.copy_from_host(initial_a.data(), initial_a.size());
    check_rocblas(call(handle.get(), m, n, &alpha, dx.data(), incx, dy.data(), incy, da.data(),
                       lda),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  da.copy_from_host(initial_a.data(), initial_a.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), m, n, &alpha, dx.data(), incx, dy.data(), incy, da.data(), lda),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_a(initial_a.size());
  da.copy_to_host(actual_a.data(), actual_a.size());
  const double error = vector_error(actual_a, expected_a);
  emit_report(operator_name, precision, variant, size_string(m, n, lda, incx, incy), elapsed_ms,
              2.0 * m * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_ger_batched(const char* operator_name,
                    const char* precision,
                    const char* variant,
                    Call call) {
  const BenchConfig config = bench_config_from_env();
  const int m = positive_or(config.m, 1);
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, m), m);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t x_stride = vector_storage_size(m, incx);
  const std::size_t y_stride = vector_storage_size(n, incy);
  const std::size_t a_stride = matrix_storage_size(m, n, lda);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> host_y =
      make_batched<T>(batch_count, y_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> initial_a =
      make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> expected_a = initial_a;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(host_y.size());
  DeviceBuffer<T> da(initial_a.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, y_stride, batch_count);
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  const T* const* y_array = reinterpret_cast<const T* const*>(dy_ptrs.data());
  T* const* a_array = reinterpret_cast<T* const*>(da_ptrs.data());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  dy.copy_from_host(host_y.data(), host_y.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    da.copy_from_host(initial_a.data(), initial_a.size());
    check_rocblas(call(handle.get(), m, n, &alpha, x_array, incx, y_array, incy, a_array, lda,
                       batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  da.copy_from_host(initial_a.data(), initial_a.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), m, n, &alpha, x_array, incx, y_array, incy, a_array, lda,
                     batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_a(initial_a.size());
  da.copy_to_host(actual_a.data(), actual_a.size());
  const double error = vector_error(actual_a, expected_a);
  emit_report(operator_name, precision, variant, size_string(m, n, lda, incx, incy, batch_count),
              elapsed_ms, 2.0 * m * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_rank1(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int incx = positive_or(config.incx, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_a = make_matrix<T>(n, n, lda, static_cast<int>(config.seed));
  const std::vector<T> expected_a = initial_a;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> da(initial_a.size());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    da.copy_from_host(initial_a.data(), initial_a.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dx.data(), incx, da.data(),
                       lda),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  da.copy_from_host(initial_a.data(), initial_a.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dx.data(), incx, da.data(), lda),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_a(initial_a.size());
  da.copy_to_host(actual_a.data(), actual_a.size());
  const double error = vector_error(actual_a, expected_a);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incx), elapsed_ms,
              2.0 * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_rank1_batched(const char* operator_name,
                      const char* precision,
                      const char* variant,
                      Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t a_stride = matrix_storage_size(n, n, lda);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_a =
      make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> expected_a = initial_a;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> da(initial_a.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* a_array = reinterpret_cast<T* const*>(da_ptrs.data());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    da.copy_from_host(initial_a.data(), initial_a.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, x_array, incx, a_array, lda,
                       batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  da.copy_from_host(initial_a.data(), initial_a.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, x_array, incx, a_array, lda,
                     batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_a(initial_a.size());
  da.copy_to_host(actual_a.data(), actual_a.size());
  const double error = vector_error(actual_a, expected_a);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incx, batch_count),
              elapsed_ms, 2.0 * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_rank2(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> host_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 23);
  const std::vector<T> initial_a = make_matrix<T>(n, n, lda, static_cast<int>(config.seed));
  const std::vector<T> expected_a = initial_a;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(host_y.size());
  DeviceBuffer<T> da(initial_a.size());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  dy.copy_from_host(host_y.data(), host_y.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    da.copy_from_host(initial_a.data(), initial_a.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dx.data(), incx, dy.data(),
                       incy, da.data(), lda),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  da.copy_from_host(initial_a.data(), initial_a.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dx.data(), incx, dy.data(), incy,
                     da.data(), lda),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_a(initial_a.size());
  da.copy_to_host(actual_a.data(), actual_a.size());
  const double error = vector_error(actual_a, expected_a);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incy), elapsed_ms,
              4.0 * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_rank2_batched(const char* operator_name,
                      const char* precision,
                      const char* variant,
                      Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t y_stride = vector_storage_size(n, incy);
  const std::size_t a_stride = matrix_storage_size(n, n, lda);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> host_y =
      make_batched<T>(batch_count, y_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> initial_a =
      make_batched<T>(batch_count, a_stride, static_cast<int>(config.seed));
  const std::vector<T> expected_a = initial_a;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(host_y.size());
  DeviceBuffer<T> da(initial_a.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, y_stride, batch_count);
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  const T* const* y_array = reinterpret_cast<const T* const*>(dy_ptrs.data());
  T* const* a_array = reinterpret_cast<T* const*>(da_ptrs.data());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  dy.copy_from_host(host_y.data(), host_y.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    da.copy_from_host(initial_a.data(), initial_a.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, x_array, incx, y_array, incy,
                       a_array, lda, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  da.copy_from_host(initial_a.data(), initial_a.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, x_array, incx, y_array, incy,
                     a_array, lda, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_a(initial_a.size());
  da.copy_to_host(actual_a.data(), actual_a.size());
  const double error = vector_error(actual_a, expected_a);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incy, batch_count),
              elapsed_ms, 4.0 * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_packed_rank1(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_ap = make_packed<T>(n, static_cast<int>(config.seed));
  const std::vector<T> expected_ap = initial_ap;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dap(initial_ap.size());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dap.copy_from_host(initial_ap.data(), initial_ap.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dx.data(), incx, dap.data()),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dap.copy_from_host(initial_ap.data(), initial_ap.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dx.data(), incx, dap.data()),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_ap(initial_ap.size());
  dap.copy_to_host(actual_ap.data(), actual_ap.size());
  const double error = vector_error(actual_ap, expected_ap);
  emit_report(operator_name, precision, variant, size_string(n, n, 0, incx, incx), elapsed_ms,
              2.0 * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_packed_rank1_batched(const char* operator_name,
                             const char* precision,
                             const char* variant,
                             Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t ap_stride = packed_storage_size(n);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> initial_ap =
      make_batched<T>(batch_count, ap_stride, static_cast<int>(config.seed));
  const std::vector<T> expected_ap = initial_ap;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dap(initial_ap.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dap_ptrs = make_pointer_array(dap, ap_stride, batch_count);
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* ap_array = reinterpret_cast<T* const*>(dap_ptrs.data());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dap.copy_from_host(initial_ap.data(), initial_ap.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, x_array, incx, ap_array,
                       batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dap.copy_from_host(initial_ap.data(), initial_ap.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, x_array, incx, ap_array,
                     batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_ap(initial_ap.size());
  dap.copy_to_host(actual_ap.data(), actual_ap.size());
  const double error = vector_error(actual_ap, expected_ap);
  emit_report(operator_name, precision, variant, size_string(n, n, 0, incx, incx, batch_count),
              elapsed_ms, 2.0 * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_packed_rank2(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> host_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 23);
  const std::vector<T> initial_ap = make_packed<T>(n, static_cast<int>(config.seed));
  const std::vector<T> expected_ap = initial_ap;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(host_y.size());
  DeviceBuffer<T> dap(initial_ap.size());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  dy.copy_from_host(host_y.data(), host_y.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dap.copy_from_host(initial_ap.data(), initial_ap.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dx.data(), incx, dy.data(),
                       incy, dap.data()),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dap.copy_from_host(initial_ap.data(), initial_ap.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, dx.data(), incx, dy.data(), incy,
                     dap.data()),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_ap(initial_ap.size());
  dap.copy_to_host(actual_ap.data(), actual_ap.size());
  const double error = vector_error(actual_ap, expected_ap);
  emit_report(operator_name, precision, variant, size_string(n, n, 0, incx, incy), elapsed_ms,
              4.0 * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ScalarT, typename Call>
int run_packed_rank2_batched(const char* operator_name,
                             const char* precision,
                             const char* variant,
                             Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::size_t y_stride = vector_storage_size(n, incy);
  const std::size_t ap_stride = packed_storage_size(n);
  const ScalarT alpha = zero_value<ScalarT>();
  const std::vector<T> host_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> host_y =
      make_batched<T>(batch_count, y_stride, static_cast<int>(config.seed) + 23);
  const std::vector<T> initial_ap =
      make_batched<T>(batch_count, ap_stride, static_cast<int>(config.seed));
  const std::vector<T> expected_ap = initial_ap;
  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(host_y.size());
  DeviceBuffer<T> dap(initial_ap.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, y_stride, batch_count);
  DeviceBuffer<T*> dap_ptrs = make_pointer_array(dap, ap_stride, batch_count);
  const T* const* x_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  const T* const* y_array = reinterpret_cast<const T* const*>(dy_ptrs.data());
  T* const* ap_array = reinterpret_cast<T* const*>(dap_ptrs.data());
  RocblasHandle handle;
  dx.copy_from_host(host_x.data(), host_x.size());
  dy.copy_from_host(host_y.data(), host_y.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dap.copy_from_host(initial_ap.data(), initial_ap.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, x_array, incx, y_array, incy,
                       ap_array, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dap.copy_from_host(initial_ap.data(), initial_ap.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, n, &alpha, x_array, incx, y_array, incy,
                     ap_array, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_ap(initial_ap.size());
  dap.copy_to_host(actual_ap.data(), actual_ap.size());
  const double error = vector_error(actual_ap, expected_ap);
  emit_report(operator_name, precision, variant, size_string(n, n, 0, incx, incy, batch_count),
              elapsed_ms, 4.0 * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_trx(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int incx = positive_or(config.incx, 1);
  const std::vector<T> host_a(matrix_storage_size(n, n, lda), T{});
  const std::vector<T> initial_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> expected_x = initial_x;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(initial_x.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_unit, n, da.data(), lda, dx.data(), incx),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dx.copy_from_host(initial_x.data(), initial_x.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_unit, n, da.data(), lda, dx.data(), incx),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  const double error = vector_error(actual_x, expected_x);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incx), elapsed_ms,
              1.0 * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_trx_batched(const char* operator_name,
                    const char* precision,
                    const char* variant,
                    Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int lda = std::max(positive_or(config.lda, n), n);
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(n, n, lda);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::vector<T> host_a = make_batched_zero<T>(batch_count, a_stride);
  const std::vector<T> initial_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> expected_x = initial_x;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(initial_x.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  T* const* x_array = reinterpret_cast<T* const*>(dx_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_unit, n, a_array, lda, x_array, incx, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dx.copy_from_host(initial_x.data(), initial_x.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_unit, n, a_array, lda, x_array, incx, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  const double error = vector_error(actual_x, expected_x);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incx, batch_count),
              elapsed_ms, 1.0 * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_tbx(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int k = 0;
  const int lda = 1;
  const int incx = positive_or(config.incx, 1);
  const std::vector<T> host_a(matrix_storage_size(lda, n, lda), T{});
  const std::vector<T> initial_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> expected_x = initial_x;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(initial_x.size());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_unit, n, k, da.data(), lda, dx.data(), incx),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dx.copy_from_host(initial_x.data(), initial_x.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_unit, n, k, da.data(), lda, dx.data(), incx),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  const double error = vector_error(actual_x, expected_x);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incx), elapsed_ms,
              1.0 * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_tbx_batched(const char* operator_name,
                    const char* precision,
                    const char* variant,
                    Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int k = 0;
  const int lda = 1;
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t a_stride = matrix_storage_size(lda, n, lda);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::vector<T> host_a = make_batched_zero<T>(batch_count, a_stride);
  const std::vector<T> initial_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> expected_x = initial_x;
  DeviceBuffer<T> da(host_a.size());
  DeviceBuffer<T> dx(initial_x.size());
  DeviceBuffer<T*> da_ptrs = make_pointer_array(da, a_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  const T* const* a_array = reinterpret_cast<const T* const*>(da_ptrs.data());
  T* const* x_array = reinterpret_cast<T* const*>(dx_ptrs.data());
  RocblasHandle handle;
  da.copy_from_host(host_a.data(), host_a.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_unit, n, k, a_array, lda, x_array, incx, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dx.copy_from_host(initial_x.data(), initial_x.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_unit, n, k, a_array, lda, x_array, incx, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  const double error = vector_error(actual_x, expected_x);
  emit_report(operator_name, precision, variant, size_string(n, n, lda, incx, incx, batch_count),
              elapsed_ms, 1.0 * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_tpx(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const std::vector<T> host_ap(packed_storage_size(n), T{});
  const std::vector<T> initial_x = make_vector<T>(n, incx, static_cast<int>(config.seed) + 11);
  const std::vector<T> expected_x = initial_x;
  DeviceBuffer<T> dap(host_ap.size());
  DeviceBuffer<T> dx(initial_x.size());
  RocblasHandle handle;
  dap.copy_from_host(host_ap.data(), host_ap.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_unit, n, dap.data(), dx.data(), incx),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dx.copy_from_host(initial_x.data(), initial_x.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_unit, n, dap.data(), dx.data(), incx),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  const double error = vector_error(actual_x, expected_x);
  emit_report(operator_name, precision, variant, size_string(n, n, 0, incx, incx), elapsed_ms,
              1.0 * n * n, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_tpx_batched(const char* operator_name,
                    const char* precision,
                    const char* variant,
                    Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t ap_stride = packed_storage_size(n);
  const std::size_t x_stride = vector_storage_size(n, incx);
  const std::vector<T> host_ap = make_batched_zero<T>(batch_count, ap_stride);
  const std::vector<T> initial_x =
      make_batched<T>(batch_count, x_stride, static_cast<int>(config.seed) + 11);
  const std::vector<T> expected_x = initial_x;
  DeviceBuffer<T> dap(host_ap.size());
  DeviceBuffer<T> dx(initial_x.size());
  DeviceBuffer<T*> dap_ptrs = make_pointer_array(dap, ap_stride, batch_count);
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, x_stride, batch_count);
  const T* const* ap_array = reinterpret_cast<const T* const*>(dap_ptrs.data());
  T* const* x_array = reinterpret_cast<T* const*>(dx_ptrs.data());
  RocblasHandle handle;
  dap.copy_from_host(host_ap.data(), host_ap.size());
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                       rocblas_diagonal_unit, n, ap_array, x_array, incx, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");
  dx.copy_from_host(initial_x.data(), initial_x.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), rocblas_fill_upper, rocblas_operation_none,
                     rocblas_diagonal_unit, n, ap_array, x_array, incx, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  const double error = vector_error(actual_x, expected_x);
  emit_report(operator_name, precision, variant, size_string(n, n, 0, incx, incx, batch_count),
              elapsed_ms, 1.0 * n * n * batch_count, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

}  // namespace rocblas_blas2_bench

#endif  // ROCBLAS_TEST_BLAS2_TEST_COMMON_HPP_
