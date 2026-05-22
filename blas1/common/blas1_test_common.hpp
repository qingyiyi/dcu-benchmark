#ifndef ROCBLAS_TEST_BLAS1_TEST_COMMON_HPP_
#define ROCBLAS_TEST_BLAS1_TEST_COMMON_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include "bench_config.hpp"
#include "reference_blas.hpp"
#include "rocblas_test_common.hpp"
#include "terminal_report.hpp"

namespace rocblas_blas1_bench {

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

inline std::string vector_size_string(int n, int incx, int incy, int batch_count = 1) {
  std::ostringstream out;
  out << "n=" << n << ",incx=" << incx << ",incy=" << incy;
  if (batch_count > 1) {
    out << ",batch_count=" << batch_count;
  }
  return out.str();
}

template <typename T>
inline T make_value(int index, int salt) {
  const double value = 0.125 * static_cast<double>((index % 17) + 1) +
                       0.03125 * static_cast<double>((salt % 13) + 1);
  return static_cast<T>(value);
}

template <>
inline rocblas_half make_value<rocblas_half>(int index, int salt) {
  return rocblas_test::rocblas_half_from_float(make_value<float>(index, salt));
}

template <>
inline rocblas_bfloat16 make_value<rocblas_bfloat16>(int index, int salt) {
  return rocblas_test::rocblas_bfloat16_from_float(make_value<float>(index, salt));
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
inline std::vector<T> make_batched_vectors(int batch_count, int n, int inc, int salt) {
  const std::size_t stride = vector_storage_size(n, inc);
  std::vector<T> values(static_cast<std::size_t>(batch_count) * stride, T{});
  for (int batch = 0; batch < batch_count; ++batch) {
    for (int i = 0; i < n; ++i) {
      values[static_cast<std::size_t>(batch) * stride + static_cast<std::size_t>(i * inc)] =
          make_value<T>(i, salt + batch * 17);
    }
  }
  return values;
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
inline double scalar_error(const T& actual, const T& expected) {
  const double numerator = rocblas_test::scalar_abs(actual - expected);
  const double denominator =
      std::max(rocblas_test::scalar_abs(expected), std::numeric_limits<double>::epsilon());
  return numerator / denominator;
}

inline double scalar_error(const rocblas_half& actual, const rocblas_half& expected) {
  return rocblas_test::guarded_relative_error(rocblas_test::to_float(actual),
                                              rocblas_test::to_float(expected));
}

inline double scalar_error(const rocblas_bfloat16& actual, const rocblas_bfloat16& expected) {
  return rocblas_test::guarded_relative_error(rocblas_test::to_float(actual),
                                              rocblas_test::to_float(expected));
}

template <typename T>
inline double vector_error(const std::vector<T>& actual, const std::vector<T>& expected) {
  return rocblas_test::max_relative_error(actual.data(), expected.data(), expected.size());
}

template <typename T>
inline double scalar_array_error(const std::vector<T>& actual, const std::vector<T>& expected) {
  double result = 0.0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    result = std::max(result, scalar_error(actual[i], expected[i]));
  }
  return result;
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
                                      "blas1",
                                      precision,
                                      variant,
                                      size,
                                      elapsed_ms,
                                      gflops_from_flops(flops, elapsed_ms),
                                      relative_error,
                                      passed);
  print_terminal_report(report);
}

template <typename T, typename AlphaT, typename Call>
int run_scal(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const AlphaT alpha = make_value<AlphaT>(3, 7);

  const std::vector<T> initial_x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  std::vector<T> expected_x = initial_x;
  rocblas_test::cpu_scal(n, alpha, expected_x.data(), incx);

  DeviceBuffer<T> dx(initial_x.size());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    check_rocblas(call(handle.get(), n, &alpha, dx.data(), incx), operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dx.copy_from_host(initial_x.data(), initial_x.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, &alpha, dx.data(), incx), operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());

  const double error = vector_error(actual_x, expected_x);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incx), elapsed_ms,
              static_cast<double>(n), error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename AlphaT, typename Call>
int run_scal_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride = vector_storage_size(n, incx);
  const AlphaT alpha = make_value<AlphaT>(3, 7);

  const std::vector<T> initial_x =
      make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  std::vector<T> expected_x = initial_x;
  for (int batch = 0; batch < batch_count; ++batch) {
    rocblas_test::cpu_scal(n, alpha,
                           expected_x.data() + static_cast<std::size_t>(batch) * stride, incx);
  }

  DeviceBuffer<T> dx(initial_x.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride, batch_count);
  T* const* x_ptr_array = reinterpret_cast<T* const*>(dx_ptrs.data());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    check_rocblas(call(handle.get(), n, &alpha, x_ptr_array, incx, batch_count), operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dx.copy_from_host(initial_x.data(), initial_x.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, &alpha, x_ptr_array, incx, batch_count), operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());

  const double error = vector_error(actual_x, expected_x);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incx, batch_count),
              elapsed_ms, static_cast<double>(n) * batch_count, error,
              error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_copy(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  const std::vector<T> initial_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> expected_y = initial_y;
  rocblas_test::cpu_copy(n, host_x.data(), incx, expected_y.data(), incy);

  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy), operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy), operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy), elapsed_ms,
              0.0, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_copy_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride_x = vector_storage_size(n, incx);
  const std::size_t stride_y = vector_storage_size(n, incy);
  const std::vector<T> host_x =
      make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  const std::vector<T> initial_y =
      make_batched_vectors<T>(batch_count, n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> expected_y = initial_y;
  for (int batch = 0; batch < batch_count; ++batch) {
    rocblas_test::cpu_copy(n, host_x.data() + static_cast<std::size_t>(batch) * stride_x, incx,
                           expected_y.data() + static_cast<std::size_t>(batch) * stride_y, incy);
  }

  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride_x, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, stride_y, batch_count);
  const T* const* x_ptr_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* y_ptr_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy, batch_count),
              elapsed_ms, 0.0, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename AlphaT, typename Call>
int run_axpy(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const AlphaT alpha = make_value<AlphaT>(3, 7);
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  const std::vector<T> initial_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> expected_y = initial_y;
  rocblas_test::cpu_axpy(n, alpha, host_x.data(), incx, expected_y.data(), incy);

  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), n, &alpha, dx.data(), incx, dy.data(), incy),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, &alpha, dx.data(), incx, dy.data(), incy), operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy), elapsed_ms,
              static_cast<double>(2 * n), error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename AlphaT, typename Call>
int run_axpy_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride_x = vector_storage_size(n, incx);
  const std::size_t stride_y = vector_storage_size(n, incy);
  const AlphaT alpha = make_value<AlphaT>(3, 7);
  const std::vector<T> host_x =
      make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  const std::vector<T> initial_y =
      make_batched_vectors<T>(batch_count, n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> expected_y = initial_y;
  for (int batch = 0; batch < batch_count; ++batch) {
    rocblas_test::cpu_axpy(n, alpha, host_x.data() + static_cast<std::size_t>(batch) * stride_x,
                           incx, expected_y.data() + static_cast<std::size_t>(batch) * stride_y,
                           incy);
  }

  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride_x, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, stride_y, batch_count);
  const T* const* x_ptr_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  T* const* y_ptr_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), n, &alpha, x_ptr_array, incx, y_ptr_array, incy,
                       batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, &alpha, x_ptr_array, incx, y_ptr_array, incy,
                     batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_y(initial_y.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = vector_error(actual_y, expected_y);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy, batch_count),
              elapsed_ms, static_cast<double>(2 * n) * batch_count, error,
              error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_swap(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const std::vector<T> initial_x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  const std::vector<T> initial_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> expected_x = initial_x;
  std::vector<T> expected_y = initial_y;
  rocblas_test::cpu_swap(n, expected_x.data(), incx, expected_y.data(), incy);

  DeviceBuffer<T> dx(initial_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy), operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dx.copy_from_host(initial_x.data(), initial_x.size());
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy), operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  std::vector<T> actual_y(initial_y.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = std::max(vector_error(actual_x, expected_x), vector_error(actual_y, expected_y));
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy), elapsed_ms,
              0.0, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_swap_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride_x = vector_storage_size(n, incx);
  const std::size_t stride_y = vector_storage_size(n, incy);
  const std::vector<T> initial_x =
      make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  const std::vector<T> initial_y =
      make_batched_vectors<T>(batch_count, n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> expected_x = initial_x;
  std::vector<T> expected_y = initial_y;
  for (int batch = 0; batch < batch_count; ++batch) {
    rocblas_test::cpu_swap(n, expected_x.data() + static_cast<std::size_t>(batch) * stride_x,
                           incx, expected_y.data() + static_cast<std::size_t>(batch) * stride_y,
                           incy);
  }

  DeviceBuffer<T> dx(initial_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride_x, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, stride_y, batch_count);
  T* const* x_ptr_array = reinterpret_cast<T* const*>(dx_ptrs.data());
  T* const* y_ptr_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dx.copy_from_host(initial_x.data(), initial_x.size());
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  std::vector<T> actual_y(initial_y.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = std::max(vector_error(actual_x, expected_x), vector_error(actual_y, expected_y));
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy, batch_count),
              elapsed_ms, 0.0, error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ResultT, typename Call>
int run_dot(const char* operator_name,
            const char* precision,
            const char* variant,
            bool conjugate_x,
            Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  const std::vector<T> host_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 91);
  ResultT expected{};
  if constexpr (std::is_same<T, float>::value && std::is_same<ResultT, float>::value) {
    expected = rocblas_test::reference_sdot(n, host_x.data(), incx, host_y.data(), incy);
  } else if constexpr (std::is_same<T, double>::value && std::is_same<ResultT, double>::value) {
    expected = rocblas_test::reference_ddot(n, host_x.data(), incx, host_y.data(), incy);
  } else if constexpr (std::is_same<T, rocblas_half>::value) {
    expected = rocblas_test::reference_hdot(n, host_x.data(), incx, host_y.data(), incy);
  } else if constexpr (std::is_same<T, rocblas_bfloat16>::value) {
    expected = rocblas_test::reference_bfdot(n, host_x.data(), incx, host_y.data(), incy);
  } else {
    expected = rocblas_test::cpu_dot(n, host_x.data(), incx, host_y.data(), incy, conjugate_x);
  }

  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(host_y.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  dy.copy_from_host(host_y.data(), host_y.size());
  ResultT actual{};
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy, &actual), operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy, &actual), operator_name);
  const double elapsed_ms = timer.stop();

  const double error = scalar_error(actual, expected);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy), elapsed_ms,
              static_cast<double>(2 * n), error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ResultT, typename Call>
int run_dot_batched(const char* operator_name,
                    const char* precision,
                    const char* variant,
                    bool conjugate_x,
                    Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride_x = vector_storage_size(n, incx);
  const std::size_t stride_y = vector_storage_size(n, incy);
  const std::vector<T> host_x =
      make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  const std::vector<T> host_y =
      make_batched_vectors<T>(batch_count, n, incy, static_cast<int>(config.seed) + 91);
  std::vector<ResultT> expected(static_cast<std::size_t>(batch_count), ResultT{});
  for (int batch = 0; batch < batch_count; ++batch) {
    const T* x = host_x.data() + static_cast<std::size_t>(batch) * stride_x;
    const T* y = host_y.data() + static_cast<std::size_t>(batch) * stride_y;
    if constexpr (std::is_same<T, float>::value && std::is_same<ResultT, float>::value) {
      expected[static_cast<std::size_t>(batch)] = rocblas_test::reference_sdot(n, x, incx, y, incy);
    } else if constexpr (std::is_same<T, double>::value && std::is_same<ResultT, double>::value) {
      expected[static_cast<std::size_t>(batch)] = rocblas_test::reference_ddot(n, x, incx, y, incy);
    } else if constexpr (std::is_same<T, rocblas_half>::value) {
      expected[static_cast<std::size_t>(batch)] = rocblas_test::reference_hdot(n, x, incx, y, incy);
    } else if constexpr (std::is_same<T, rocblas_bfloat16>::value) {
      expected[static_cast<std::size_t>(batch)] = rocblas_test::reference_bfdot(n, x, incx, y, incy);
    } else {
      expected[static_cast<std::size_t>(batch)] =
          rocblas_test::cpu_dot(n, x, incx, y, incy, conjugate_x);
    }
  }

  DeviceBuffer<T> dx(host_x.size());
  DeviceBuffer<T> dy(host_y.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  dy.copy_from_host(host_y.data(), host_y.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride_x, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, stride_y, batch_count);
  const T* const* x_ptr_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  const T* const* y_ptr_array = reinterpret_cast<const T* const*>(dy_ptrs.data());
  std::vector<ResultT> actual(static_cast<std::size_t>(batch_count), ResultT{});
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, batch_count,
                       actual.data()),
                  operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, batch_count,
                     actual.data()),
                operator_name);
  const double elapsed_ms = timer.stop();

  const double error = scalar_array_error(actual, expected);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy, batch_count),
              elapsed_ms, static_cast<double>(2 * n) * batch_count, error,
              error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ResultT, typename Call>
int run_reduction(const char* operator_name,
                  const char* precision,
                  const char* variant,
                  const char* reduction,
                  Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  ResultT expected{};
  if (std::string(reduction) == "asum") {
    expected = rocblas_test::cpu_asum<T, ResultT>(n, host_x.data(), incx);
  } else {
    expected = rocblas_test::cpu_nrm2<T, ResultT>(n, host_x.data(), incx);
  }

  DeviceBuffer<T> dx(host_x.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  ResultT actual{};
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), n, dx.data(), incx, &actual), operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, dx.data(), incx, &actual), operator_name);
  const double elapsed_ms = timer.stop();

  const double error = scalar_error(actual, expected);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incx), elapsed_ms,
              static_cast<double>(2 * n), error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename ResultT, typename Call>
int run_reduction_batched(const char* operator_name,
                          const char* precision,
                          const char* variant,
                          const char* reduction,
                          Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride = vector_storage_size(n, incx);
  const std::vector<T> host_x =
      make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  std::vector<ResultT> expected(static_cast<std::size_t>(batch_count), ResultT{});
  for (int batch = 0; batch < batch_count; ++batch) {
    const T* x = host_x.data() + static_cast<std::size_t>(batch) * stride;
    if (std::string(reduction) == "asum") {
      expected[static_cast<std::size_t>(batch)] = rocblas_test::cpu_asum<T, ResultT>(n, x, incx);
    } else {
      expected[static_cast<std::size_t>(batch)] = rocblas_test::cpu_nrm2<T, ResultT>(n, x, incx);
    }
  }

  DeviceBuffer<T> dx(host_x.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride, batch_count);
  const T* const* x_ptr_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  std::vector<ResultT> actual(static_cast<std::size_t>(batch_count), ResultT{});
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), n, x_ptr_array, incx, batch_count, actual.data()),
                  operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, x_ptr_array, incx, batch_count, actual.data()),
                operator_name);
  const double elapsed_ms = timer.stop();

  const double error = scalar_array_error(actual, expected);
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incx, batch_count),
              elapsed_ms, static_cast<double>(2 * n) * batch_count, error,
              error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename Call>
int run_index_reduction(const char* operator_name,
                        const char* precision,
                        const char* variant,
                        const char* reduction,
                        Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const std::vector<T> host_x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  const rocblas_int expected =
      std::string(reduction) == "amax" ? rocblas_test::cpu_iamax(n, host_x.data(), incx)
                                       : rocblas_test::cpu_iamin(n, host_x.data(), incx);
  DeviceBuffer<T> dx(host_x.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  rocblas_int actual = 0;
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), n, dx.data(), incx, &actual), operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, dx.data(), incx, &actual), operator_name);
  const double elapsed_ms = timer.stop();

  const double error = rocblas_test::guarded_relative_error(static_cast<double>(actual),
                                                            static_cast<double>(expected));
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incx), elapsed_ms,
              static_cast<double>(n), error, actual == expected);
  return actual == expected ? 0 : 1;
}

template <typename T, typename Call>
int run_index_reduction_batched(const char* operator_name,
                                const char* precision,
                                const char* variant,
                                const char* reduction,
                                Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride = vector_storage_size(n, incx);
  const std::vector<T> host_x =
      make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  std::vector<rocblas_int> expected(static_cast<std::size_t>(batch_count), 0);
  for (int batch = 0; batch < batch_count; ++batch) {
    const T* x = host_x.data() + static_cast<std::size_t>(batch) * stride;
    expected[static_cast<std::size_t>(batch)] =
        std::string(reduction) == "amax" ? rocblas_test::cpu_iamax(n, x, incx)
                                         : rocblas_test::cpu_iamin(n, x, incx);
  }

  DeviceBuffer<T> dx(host_x.size());
  dx.copy_from_host(host_x.data(), host_x.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride, batch_count);
  const T* const* x_ptr_array = reinterpret_cast<const T* const*>(dx_ptrs.data());
  std::vector<rocblas_int> actual(static_cast<std::size_t>(batch_count), 0);
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), n, x_ptr_array, incx, batch_count, actual.data()),
                  operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, x_ptr_array, incx, batch_count, actual.data()),
                operator_name);
  const double elapsed_ms = timer.stop();

  double error = 0.0;
  bool passed = true;
  for (int batch = 0; batch < batch_count; ++batch) {
    const std::size_t index = static_cast<std::size_t>(batch);
    error = std::max(error,
                     rocblas_test::guarded_relative_error(static_cast<double>(actual[index]),
                                                          static_cast<double>(expected[index])));
    passed = passed && actual[index] == expected[index];
  }
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incx, batch_count),
              elapsed_ms, static_cast<double>(n) * batch_count, error, passed);
  return passed ? 0 : 1;
}

template <typename T, typename C, typename S, typename Call>
int run_rot(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const C c = make_value<C>(2, 4);
  const S s = make_value<S>(5, 8);
  const std::vector<T> initial_x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  const std::vector<T> initial_y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> expected_x = initial_x;
  std::vector<T> expected_y = initial_y;
  rocblas_test::cpu_rot(n, expected_x.data(), incx, expected_y.data(), incy, c, s);

  DeviceBuffer<T> dx(initial_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy, &c, &s), operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dx.copy_from_host(initial_x.data(), initial_x.size());
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy, &c, &s), operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  std::vector<T> actual_y(initial_y.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = std::max(vector_error(actual_x, expected_x), vector_error(actual_y, expected_y));
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy), elapsed_ms,
              static_cast<double>(6 * n), error, error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename T, typename C, typename S, typename Call>
int run_rot_batched(const char* operator_name,
                    const char* precision,
                    const char* variant,
                    Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride_x = vector_storage_size(n, incx);
  const std::size_t stride_y = vector_storage_size(n, incy);
  const C c = make_value<C>(2, 4);
  const S s = make_value<S>(5, 8);
  const std::vector<T> initial_x =
      make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  const std::vector<T> initial_y =
      make_batched_vectors<T>(batch_count, n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> expected_x = initial_x;
  std::vector<T> expected_y = initial_y;
  for (int batch = 0; batch < batch_count; ++batch) {
    rocblas_test::cpu_rot(n, expected_x.data() + static_cast<std::size_t>(batch) * stride_x,
                          incx, expected_y.data() + static_cast<std::size_t>(batch) * stride_y,
                          incy, c, s);
  }

  DeviceBuffer<T> dx(initial_x.size());
  DeviceBuffer<T> dy(initial_y.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride_x, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, stride_y, batch_count);
  T* const* x_ptr_array = reinterpret_cast<T* const*>(dx_ptrs.data());
  T* const* y_ptr_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    dx.copy_from_host(initial_x.data(), initial_x.size());
    dy.copy_from_host(initial_y.data(), initial_y.size());
    check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, &c, &s,
                       batch_count),
                  operator_name);
  }
  check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

  dx.copy_from_host(initial_x.data(), initial_x.size());
  dy.copy_from_host(initial_y.data(), initial_y.size());
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, &c, &s,
                     batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  std::vector<T> actual_x(initial_x.size());
  std::vector<T> actual_y(initial_y.size());
  dx.copy_to_host(actual_x.data(), actual_x.size());
  dy.copy_to_host(actual_y.data(), actual_y.size());

  const double error = std::max(vector_error(actual_x, expected_x), vector_error(actual_y, expected_y));
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy, batch_count),
              elapsed_ms, static_cast<double>(6 * n) * batch_count, error,
              error <= config.tolerance);
  return error <= config.tolerance ? 0 : 1;
}

template <typename A, typename C, typename S, typename Call>
int run_rotg(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  A a = make_value<A>(1, 3);
  A b = make_value<A>(2, 5);
  C c = make_value<C>(3, 7);
  S s = make_value<S>(4, 9);
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    A wa = a;
    A wb = b;
    C wc = c;
    S ws = s;
    check_rocblas(call(handle.get(), &wa, &wb, &wc, &ws), operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), &a, &b, &c, &s), operator_name);
  const double elapsed_ms = timer.stop();
  emit_report(operator_name, precision, variant, "scalar", elapsed_ms, 0.0, 0.0, true);
  return 0;
}

template <typename A, typename C, typename S, typename Call>
int run_rotg_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int batch_count = positive_or(config.batch_count, 1);
  std::vector<A> a = make_batched_vectors<A>(batch_count, 1, 1, static_cast<int>(config.seed));
  std::vector<A> b = make_batched_vectors<A>(batch_count, 1, 1, static_cast<int>(config.seed) + 3);
  std::vector<C> c = make_batched_vectors<C>(batch_count, 1, 1, static_cast<int>(config.seed) + 5);
  std::vector<S> s = make_batched_vectors<S>(batch_count, 1, 1, static_cast<int>(config.seed) + 7);
  DeviceBuffer<A> da(a.size());
  DeviceBuffer<A> db(b.size());
  DeviceBuffer<C> dc(c.size());
  DeviceBuffer<S> ds(s.size());
  da.copy_from_host(a.data(), a.size());
  db.copy_from_host(b.data(), b.size());
  dc.copy_from_host(c.data(), c.size());
  ds.copy_from_host(s.data(), s.size());
  DeviceBuffer<A*> da_ptrs = make_pointer_array(da, 1, batch_count);
  DeviceBuffer<A*> db_ptrs = make_pointer_array(db, 1, batch_count);
  DeviceBuffer<C*> dc_ptrs = make_pointer_array(dc, 1, batch_count);
  DeviceBuffer<S*> ds_ptrs = make_pointer_array(ds, 1, batch_count);
  A* const* a_ptr_array = reinterpret_cast<A* const*>(da_ptrs.data());
  A* const* b_ptr_array = reinterpret_cast<A* const*>(db_ptrs.data());
  C* const* c_ptr_array = reinterpret_cast<C* const*>(dc_ptrs.data());
  S* const* s_ptr_array = reinterpret_cast<S* const*>(ds_ptrs.data());

  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), a_ptr_array, b_ptr_array, c_ptr_array, s_ptr_array,
                       batch_count),
                  operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), a_ptr_array, b_ptr_array, c_ptr_array, s_ptr_array,
                     batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  emit_report(operator_name, precision, variant, "batch_count=" + std::to_string(batch_count),
              elapsed_ms, 0.0, 0.0, true);
  return 0;
}

template <typename T, typename Call>
int run_rotm(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  std::vector<T> x = make_vector<T>(n, incx, static_cast<int>(config.seed));
  std::vector<T> y = make_vector<T>(n, incy, static_cast<int>(config.seed) + 91);
  const std::vector<T> param{static_cast<T>(-1), static_cast<T>(1), static_cast<T>(0),
                             static_cast<T>(0), static_cast<T>(1)};
  DeviceBuffer<T> dx(x.size());
  DeviceBuffer<T> dy(y.size());
  dx.copy_from_host(x.data(), x.size());
  dy.copy_from_host(y.data(), y.size());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy, param.data()),
                  operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, dx.data(), incx, dy.data(), incy, param.data()),
                operator_name);
  const double elapsed_ms = timer.stop();
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy), elapsed_ms,
              static_cast<double>(6 * n), 0.0, true);
  return 0;
}

template <typename T, typename Call>
int run_rotm_batched(const char* operator_name,
                     const char* precision,
                     const char* variant,
                     Call call) {
  const BenchConfig config = bench_config_from_env();
  const int n = positive_or(config.n, 1);
  const int incx = positive_or(config.incx, 1);
  const int incy = positive_or(config.incy, 1);
  const int batch_count = positive_or(config.batch_count, 1);
  const std::size_t stride_x = vector_storage_size(n, incx);
  const std::size_t stride_y = vector_storage_size(n, incy);
  std::vector<T> x = make_batched_vectors<T>(batch_count, n, incx, static_cast<int>(config.seed));
  std::vector<T> y =
      make_batched_vectors<T>(batch_count, n, incy, static_cast<int>(config.seed) + 91);
  std::vector<T> param(static_cast<std::size_t>(batch_count) * 5, T{});
  for (int batch = 0; batch < batch_count; ++batch) {
    const std::size_t base = static_cast<std::size_t>(batch) * 5;
    param[base] = static_cast<T>(-1);
    param[base + 1] = static_cast<T>(1);
    param[base + 4] = static_cast<T>(1);
  }
  DeviceBuffer<T> dx(x.size());
  DeviceBuffer<T> dy(y.size());
  DeviceBuffer<T> dparam(param.size());
  dx.copy_from_host(x.data(), x.size());
  dy.copy_from_host(y.data(), y.size());
  dparam.copy_from_host(param.data(), param.size());
  DeviceBuffer<T*> dx_ptrs = make_pointer_array(dx, stride_x, batch_count);
  DeviceBuffer<T*> dy_ptrs = make_pointer_array(dy, stride_y, batch_count);
  DeviceBuffer<T*> dparam_ptrs = make_pointer_array(dparam, 5, batch_count);
  T* const* x_ptr_array = reinterpret_cast<T* const*>(dx_ptrs.data());
  T* const* y_ptr_array = reinterpret_cast<T* const*>(dy_ptrs.data());
  const T* const* param_ptr_array = reinterpret_cast<const T* const*>(dparam_ptrs.data());
  RocblasHandle handle;
  check_rocblas(rocblas_set_pointer_mode(handle.get(), rocblas_pointer_mode_device),
                "rocblas_set_pointer_mode device");
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, param_ptr_array,
                       batch_count),
                  operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), n, x_ptr_array, incx, y_ptr_array, incy, param_ptr_array,
                     batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  emit_report(operator_name, precision, variant, vector_size_string(n, incx, incy, batch_count),
              elapsed_ms, static_cast<double>(6 * n) * batch_count, 0.0, true);
  return 0;
}

template <typename T, typename Call>
int run_rotmg(const char* operator_name, const char* precision, const char* variant, Call call) {
  const BenchConfig config = bench_config_from_env();
  T d1 = make_value<T>(1, 3) + static_cast<T>(1);
  T d2 = make_value<T>(2, 5) + static_cast<T>(1);
  T x1 = make_value<T>(3, 7);
  const T y1 = make_value<T>(4, 9);
  std::vector<T> param(5, T{});
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    T wd1 = d1;
    T wd2 = d2;
    T wx1 = x1;
    std::vector<T> wparam(5, T{});
    check_rocblas(call(handle.get(), &wd1, &wd2, &wx1, &y1, wparam.data()), operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), &d1, &d2, &x1, &y1, param.data()), operator_name);
  const double elapsed_ms = timer.stop();
  emit_report(operator_name, precision, variant, "scalar", elapsed_ms, 0.0, 0.0, true);
  return 0;
}

template <typename T, typename Call>
int run_rotmg_batched(const char* operator_name,
                      const char* precision,
                      const char* variant,
                      Call call) {
  const BenchConfig config = bench_config_from_env();
  const int batch_count = positive_or(config.batch_count, 1);
  std::vector<T> d1 = make_batched_vectors<T>(batch_count, 1, 1, static_cast<int>(config.seed));
  std::vector<T> d2 = make_batched_vectors<T>(batch_count, 1, 1, static_cast<int>(config.seed) + 3);
  std::vector<T> x1 = make_batched_vectors<T>(batch_count, 1, 1, static_cast<int>(config.seed) + 5);
  std::vector<T> y1 = make_batched_vectors<T>(batch_count, 1, 1, static_cast<int>(config.seed) + 7);
  std::vector<T> param(static_cast<std::size_t>(batch_count) * 5, T{});
  for (int batch = 0; batch < batch_count; ++batch) {
    d1[static_cast<std::size_t>(batch)] += static_cast<T>(1);
    d2[static_cast<std::size_t>(batch)] += static_cast<T>(1);
  }
  DeviceBuffer<T> dd1(d1.size());
  DeviceBuffer<T> dd2(d2.size());
  DeviceBuffer<T> dx1(x1.size());
  DeviceBuffer<T> dy1(y1.size());
  DeviceBuffer<T> dparam(param.size());
  dd1.copy_from_host(d1.data(), d1.size());
  dd2.copy_from_host(d2.data(), d2.size());
  dx1.copy_from_host(x1.data(), x1.size());
  dy1.copy_from_host(y1.data(), y1.size());
  dparam.copy_from_host(param.data(), param.size());
  DeviceBuffer<T*> dd1_ptrs = make_pointer_array(dd1, 1, batch_count);
  DeviceBuffer<T*> dd2_ptrs = make_pointer_array(dd2, 1, batch_count);
  DeviceBuffer<T*> dx1_ptrs = make_pointer_array(dx1, 1, batch_count);
  DeviceBuffer<T*> dy1_ptrs = make_pointer_array(dy1, 1, batch_count);
  DeviceBuffer<T*> dparam_ptrs = make_pointer_array(dparam, 5, batch_count);
  T* const* d1_ptr_array = reinterpret_cast<T* const*>(dd1_ptrs.data());
  T* const* d2_ptr_array = reinterpret_cast<T* const*>(dd2_ptrs.data());
  T* const* x1_ptr_array = reinterpret_cast<T* const*>(dx1_ptrs.data());
  const T* const* y1_ptr_array = reinterpret_cast<const T* const*>(dy1_ptrs.data());
  T* const* param_ptr_array = reinterpret_cast<T* const*>(dparam_ptrs.data());
  RocblasHandle handle;
  for (int i = 0; i < config.warmup_iters; ++i) {
    check_rocblas(call(handle.get(), d1_ptr_array, d2_ptr_array, x1_ptr_array, y1_ptr_array,
                       param_ptr_array, batch_count),
                  operator_name);
  }
  HipEventTimer timer;
  timer.start();
  check_rocblas(call(handle.get(), d1_ptr_array, d2_ptr_array, x1_ptr_array, y1_ptr_array,
                     param_ptr_array, batch_count),
                operator_name);
  const double elapsed_ms = timer.stop();
  emit_report(operator_name, precision, variant, "batch_count=" + std::to_string(batch_count),
              elapsed_ms, 0.0, 0.0, true);
  return 0;
}

}  // namespace rocblas_blas1_bench

#endif  // ROCBLAS_TEST_BLAS1_TEST_COMMON_HPP_
