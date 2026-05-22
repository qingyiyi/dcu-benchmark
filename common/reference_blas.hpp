#ifndef ROCBLAS_TEST_COMMON_REFERENCE_BLAS_HPP_
#define ROCBLAS_TEST_COMMON_REFERENCE_BLAS_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include <rocblas/rocblas.h>

extern "C" {
float sdot_(const int* n, const float* x, const int* incx, const float* y, const int* incy);
double ddot_(const int* n, const double* x, const int* incx, const double* y, const int* incy);

void sgemm_(const char* transa,
            const char* transb,
            const int* m,
            const int* n,
            const int* k,
            const float* alpha,
            const float* a,
            const int* lda,
            const float* b,
            const int* ldb,
            const float* beta,
            float* c,
            const int* ldc);
void dgemm_(const char* transa,
            const char* transb,
            const int* m,
            const int* n,
            const int* k,
            const double* alpha,
            const double* a,
            const int* lda,
            const double* b,
            const int* ldb,
            const double* beta,
            double* c,
            const int* ldc);
}

namespace rocblas_test {

inline const char* reference_backend_name() {
#ifdef ROCBLAS_TEST_REFERENCE_BACKEND
  return ROCBLAS_TEST_REFERENCE_BACKEND;
#else
  return "fortran_blas";
#endif
}

inline float half_bits_to_float(std::uint16_t value) {
  const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16U;
  std::uint32_t exponent = static_cast<std::uint32_t>(value & 0x7C00U) >> 10U;
  std::uint32_t mantissa = static_cast<std::uint32_t>(value & 0x03FFU);
  std::uint32_t bits = 0;

  if (exponent == 0U) {
    if (mantissa == 0U) {
      bits = sign;
    } else {
      exponent = 1U;
      while ((mantissa & 0x0400U) == 0U) {
        mantissa <<= 1U;
        --exponent;
      }
      mantissa &= 0x03FFU;
      bits = sign | ((exponent + 112U) << 23U) | (mantissa << 13U);
    }
  } else if (exponent == 0x1FU) {
    bits = sign | 0x7F800000U | (mantissa << 13U);
  } else {
    bits = sign | ((exponent + 112U) << 23U) | (mantissa << 13U);
  }

  float result = 0.0F;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

inline std::uint16_t float_to_half_bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));

  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  const std::int32_t exponent = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127;
  const std::uint32_t mantissa = bits & 0x7FFFFFU;

  if (exponent > 15) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  if (exponent < -14) {
    if (exponent < -24) {
      return static_cast<std::uint16_t>(sign);
    }
    const std::uint32_t shifted = (mantissa | 0x800000U) >> static_cast<unsigned>(-exponent - 1);
    return static_cast<std::uint16_t>(sign | ((shifted + 0x1000U) >> 13U));
  }

  const std::uint32_t half_exponent = static_cast<std::uint32_t>(exponent + 15) << 10U;
  const std::uint32_t half_mantissa = (mantissa + 0x1000U) >> 13U;
  return static_cast<std::uint16_t>(sign | half_exponent | half_mantissa);
}

inline float to_float(float value) { return value; }
inline float to_float(double value) { return static_cast<float>(value); }

inline float to_float(rocblas_half value) {
#ifdef ROCM_USE_FLOAT16
  return static_cast<float>(value);
#else
  return half_bits_to_float(value.data);
#endif
}

inline float to_float(rocblas_bfloat16 value) { return static_cast<float>(value); }

inline rocblas_half rocblas_half_from_float(float value) {
#ifdef ROCM_USE_FLOAT16
  return static_cast<rocblas_half>(value);
#else
  rocblas_half result{};
  result.data = float_to_half_bits(value);
  return result;
#endif
}

inline rocblas_bfloat16 rocblas_bfloat16_from_float(float value) {
  return rocblas_bfloat16(value);
}

template <typename T>
inline double scalar_abs(const T& value) {
  using std::abs;
  return static_cast<double>(abs(value));
}

inline double scalar_abs(rocblas_half value) {
  return std::abs(static_cast<double>(to_float(value)));
}

inline double scalar_abs(rocblas_bfloat16 value) {
  return std::abs(static_cast<double>(to_float(value)));
}

inline double scalar_abs(const rocblas_float_complex& value) {
  using std::abs;
  return static_cast<double>(abs(value));
}

inline double scalar_abs(const rocblas_double_complex& value) {
  using std::abs;
  return abs(value);
}

template <typename T>
inline double scalar_asum_abs(const T& value) {
  return scalar_abs(value);
}

inline double scalar_asum_abs(const rocblas_float_complex& value) {
  using std::abs;
  using std::imag;
  using std::real;
  return static_cast<double>(abs(real(value)) + abs(imag(value)));
}

inline double scalar_asum_abs(const rocblas_double_complex& value) {
  using std::abs;
  using std::imag;
  using std::real;
  return abs(real(value)) + abs(imag(value));
}

template <typename T>
inline T maybe_conjugate(const T& value, bool) {
  return value;
}

inline rocblas_float_complex maybe_conjugate(const rocblas_float_complex& value, bool conjugate) {
  return conjugate ? std::conj(value) : value;
}

inline rocblas_double_complex maybe_conjugate(const rocblas_double_complex& value, bool conjugate) {
  return conjugate ? std::conj(value) : value;
}

template <typename T>
inline T cpu_dot(int n, const T* x, int incx, const T* y, int incy, bool conjugate_x = false) {
  T result{};
  for (int i = 0; i < n; ++i) {
    result += maybe_conjugate(x[i * incx], conjugate_x) * y[i * incy];
  }
  return result;
}

inline float cpu_half_dot_as_float(int n,
                                   const rocblas_half* x,
                                   int incx,
                                   const rocblas_half* y,
                                   int incy) {
  float result = 0.0F;
  for (int i = 0; i < n; ++i) {
    result += to_float(x[i * incx]) * to_float(y[i * incy]);
  }
  return result;
}

inline float cpu_bfloat16_dot_as_float(int n,
                                       const rocblas_bfloat16* x,
                                       int incx,
                                       const rocblas_bfloat16* y,
                                       int incy) {
  float result = 0.0F;
  for (int i = 0; i < n; ++i) {
    result += to_float(x[i * incx]) * to_float(y[i * incy]);
  }
  return result;
}

inline float reference_sdot(int n, const float* x, int incx, const float* y, int incy) {
  return sdot_(&n, x, &incx, y, &incy);
}

inline double reference_ddot(int n, const double* x, int incx, const double* y, int incy) {
  return ddot_(&n, x, &incx, y, &incy);
}

inline rocblas_half reference_hdot(int n,
                                   const rocblas_half* x,
                                   int incx,
                                   const rocblas_half* y,
                                   int incy) {
  return rocblas_half_from_float(cpu_half_dot_as_float(n, x, incx, y, incy));
}

inline rocblas_bfloat16 reference_bfdot(int n,
                                        const rocblas_bfloat16* x,
                                        int incx,
                                        const rocblas_bfloat16* y,
                                        int incy) {
  return rocblas_bfloat16_from_float(cpu_bfloat16_dot_as_float(n, x, incx, y, incy));
}

inline rocblas_float_complex reference_cdotu(int n,
                                             const rocblas_float_complex* x,
                                             int incx,
                                             const rocblas_float_complex* y,
                                             int incy) {
  return cpu_dot(n, x, incx, y, incy, false);
}

inline rocblas_double_complex reference_zdotu(int n,
                                              const rocblas_double_complex* x,
                                              int incx,
                                              const rocblas_double_complex* y,
                                              int incy) {
  return cpu_dot(n, x, incx, y, incy, false);
}

inline rocblas_float_complex reference_cdotc(int n,
                                             const rocblas_float_complex* x,
                                             int incx,
                                             const rocblas_float_complex* y,
                                             int incy) {
  return cpu_dot(n, x, incx, y, incy, true);
}

inline rocblas_double_complex reference_zdotc(int n,
                                              const rocblas_double_complex* x,
                                              int incx,
                                              const rocblas_double_complex* y,
                                              int incy) {
  return cpu_dot(n, x, incx, y, incy, true);
}

template <typename T, typename AlphaT>
inline void cpu_scal(int n, const AlphaT& alpha, T* x, int incx) {
  for (int i = 0; i < n; ++i) {
    x[i * incx] = alpha * x[i * incx];
  }
}

inline void cpu_scal(int n, const rocblas_half& alpha, rocblas_half* x, int incx) {
  const float alpha_f = to_float(alpha);
  for (int i = 0; i < n; ++i) {
    x[i * incx] = rocblas_half_from_float(alpha_f * to_float(x[i * incx]));
  }
}

template <typename T>
inline void cpu_copy(int n, const T* x, int incx, T* y, int incy) {
  for (int i = 0; i < n; ++i) {
    y[i * incy] = x[i * incx];
  }
}

template <typename T>
inline void cpu_swap(int n, T* x, int incx, T* y, int incy) {
  for (int i = 0; i < n; ++i) {
    std::swap(x[i * incx], y[i * incy]);
  }
}

template <typename T, typename AlphaT>
inline void cpu_axpy(int n, const AlphaT& alpha, const T* x, int incx, T* y, int incy) {
  for (int i = 0; i < n; ++i) {
    y[i * incy] = alpha * x[i * incx] + y[i * incy];
  }
}

inline void cpu_axpy(int n,
                     const rocblas_half& alpha,
                     const rocblas_half* x,
                     int incx,
                     rocblas_half* y,
                     int incy) {
  const float alpha_f = to_float(alpha);
  for (int i = 0; i < n; ++i) {
    y[i * incy] = rocblas_half_from_float(alpha_f * to_float(x[i * incx]) +
                                          to_float(y[i * incy]));
  }
}

template <typename T, typename ResultT>
inline ResultT cpu_asum(int n, const T* x, int incx) {
  double result = 0.0;
  for (int i = 0; i < n; ++i) {
    result += scalar_asum_abs(x[i * incx]);
  }
  return static_cast<ResultT>(result);
}

template <typename T, typename ResultT>
inline ResultT cpu_nrm2(int n, const T* x, int incx) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const double value = scalar_abs(x[i * incx]);
    sum += value * value;
  }
  return static_cast<ResultT>(std::sqrt(sum));
}

template <typename T>
inline rocblas_int cpu_iamax(int n, const T* x, int incx) {
  if (n <= 0 || incx <= 0) {
    return 0;
  }
  rocblas_int result = 1;
  double best = scalar_abs(x[0]);
  for (int i = 1; i < n; ++i) {
    const double value = scalar_abs(x[i * incx]);
    if (value > best) {
      best = value;
      result = static_cast<rocblas_int>(i + 1);
    }
  }
  return result;
}

template <typename T>
inline rocblas_int cpu_iamin(int n, const T* x, int incx) {
  if (n <= 0 || incx <= 0) {
    return 0;
  }
  rocblas_int result = 1;
  double best = scalar_abs(x[0]);
  for (int i = 1; i < n; ++i) {
    const double value = scalar_abs(x[i * incx]);
    if (value < best) {
      best = value;
      result = static_cast<rocblas_int>(i + 1);
    }
  }
  return result;
}

template <typename T, typename RealT, typename SinT>
inline void cpu_rot(int n, T* x, int incx, T* y, int incy, const RealT& c, const SinT& s) {
  for (int i = 0; i < n; ++i) {
    const T xi = x[i * incx];
    const T yi = y[i * incy];
    x[i * incx] = c * xi + s * yi;
    y[i * incy] = c * yi - maybe_conjugate(s, true) * xi;
  }
}

inline void cpu_rot(int n,
                    rocblas_half* x,
                    int incx,
                    rocblas_half* y,
                    int incy,
                    const rocblas_half& c,
                    const rocblas_half& s) {
  const float c_f = to_float(c);
  const float s_f = to_float(s);
  for (int i = 0; i < n; ++i) {
    const float xi = to_float(x[i * incx]);
    const float yi = to_float(y[i * incy]);
    x[i * incx] = rocblas_half_from_float(c_f * xi + s_f * yi);
    y[i * incy] = rocblas_half_from_float(c_f * yi - s_f * xi);
  }
}

template <typename T>
inline double max_relative_error(const T* actual, const T* expected, std::size_t count) {
  double result = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double numerator = scalar_abs(actual[i] - expected[i]);
    const double denominator =
        std::max(scalar_abs(expected[i]), std::numeric_limits<double>::epsilon());
    result = std::max(result, numerator / denominator);
  }
  return result;
}

inline double max_relative_error(const rocblas_half* actual,
                                 const rocblas_half* expected,
                                 std::size_t count) {
  double result = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double actual_value = to_float(actual[i]);
    const double expected_value = to_float(expected[i]);
    const double denominator =
        std::max(std::abs(expected_value), std::numeric_limits<double>::epsilon());
    result = std::max(result, std::abs(actual_value - expected_value) / denominator);
  }
  return result;
}

template <typename T>
inline void cpu_gemm_col_major(int m,
                               int n,
                               int k,
                               T alpha,
                               const T* a,
                               int lda,
                               const T* b,
                               int ldb,
                               T beta,
                               T* c,
                               int ldc) {
  for (int col = 0; col < n; ++col) {
    for (int row = 0; row < m; ++row) {
      T sum = T{};
      for (int p = 0; p < k; ++p) {
        sum += a[row + p * lda] * b[p + col * ldb];
      }
      c[row + col * ldc] = alpha * sum + beta * c[row + col * ldc];
    }
  }
}

inline void reference_sgemm(int m,
                            int n,
                            int k,
                            float alpha,
                            const float* a,
                            int lda,
                            const float* b,
                            int ldb,
                            float beta,
                            float* c,
                            int ldc) {
  const char trans = 'N';
  sgemm_(&trans, &trans, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

inline void reference_dgemm(int m,
                            int n,
                            int k,
                            double alpha,
                            const double* a,
                            int lda,
                            const double* b,
                            int ldb,
                            double beta,
                            double* c,
                            int ldc) {
  const char trans = 'N';
  dgemm_(&trans, &trans, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

}  // namespace rocblas_test

#endif  // ROCBLAS_TEST_COMMON_REFERENCE_BLAS_HPP_
