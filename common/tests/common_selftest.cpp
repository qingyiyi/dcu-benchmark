#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include "bench_config.hpp"
#include "reference_blas.hpp"
#include "rocblas_test_common.hpp"
#include "terminal_report.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" float sdot_(const int* n, const float* x, const int* incx, const float* y, const int* incy);

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
  if (std::abs(actual - expected) > tolerance) {
    std::ostringstream out;
    out << message << ": actual=" << actual << " expected=" << expected;
    throw std::runtime_error(out.str());
  }
}

void set_env(const char* name, const char* value) {
  if (setenv(name, value, 1) != 0) {
    throw std::runtime_error(std::string("setenv failed for ") + name);
  }
}

void unset_env(const char* name) {
  if (unsetenv(name) != 0) {
    throw std::runtime_error(std::string("unsetenv failed for ") + name);
  }
}

void run_case(const std::string& name, const std::function<void()>& test) {
  test();
  std::cout << "[selftest] " << name << "=pass\n";
}

void test_bench_config_env() {
  set_env("ROCBLAS_TEST_WARMUP_ITERS", "2");
  set_env("ROCBLAS_TEST_ITERS", "7");
  set_env("ROCBLAS_TEST_TOLERANCE", "0.125");
  set_env("ROCBLAS_TEST_SEED", "2468");
  set_env("ROCBLAS_TEST_N", "33");
  set_env("ROCBLAS_TEST_M", "17");
  set_env("ROCBLAS_TEST_K", "9");
  set_env("ROCBLAS_TEST_INCX", "2");
  set_env("ROCBLAS_TEST_INCY", "3");
  set_env("ROCBLAS_TEST_BATCH_COUNT", "4");

  const rocblas_test::BenchConfig config = rocblas_test::bench_config_from_env();
  require(config.warmup_iters == 2, "warmup env not applied");
  require(config.iters == 7, "iters env not applied");
  require_near(config.tolerance, 0.125, 0.0, "tolerance env not applied");
  require(config.seed == 2468U, "seed env not applied");
  require(config.n == 33, "n env not applied");
  require(config.m == 17, "m env not applied");
  require(config.k == 9, "k env not applied");
  require(config.incx == 2, "incx env not applied");
  require(config.incy == 3, "incy env not applied");
  require(config.batch_count == 4, "batch_count env not applied");

  unset_env("ROCBLAS_TEST_WARMUP_ITERS");
  unset_env("ROCBLAS_TEST_ITERS");
  unset_env("ROCBLAS_TEST_TOLERANCE");
  unset_env("ROCBLAS_TEST_SEED");
  unset_env("ROCBLAS_TEST_N");
  unset_env("ROCBLAS_TEST_M");
  unset_env("ROCBLAS_TEST_K");
  unset_env("ROCBLAS_TEST_INCX");
  unset_env("ROCBLAS_TEST_INCY");
  unset_env("ROCBLAS_TEST_BATCH_COUNT");

  const rocblas_test::BenchConfig defaults = rocblas_test::bench_config_from_env();
  require(defaults.warmup_iters == 5, "default warmup changed unexpectedly");
  require(defaults.iters == 20, "default iters changed unexpectedly");
  require_near(defaults.tolerance, 1.0e-4, 0.0, "default tolerance changed unexpectedly");
  require(defaults.seed == 12345U, "default seed changed unexpectedly");
  require(defaults.effective_lda() == defaults.m, "effective lda default mismatch");
  require(defaults.effective_ldb() == defaults.k, "effective ldb default mismatch");
  require(defaults.effective_ldc() == defaults.m, "effective ldc default mismatch");
}

void test_terminal_report_fields() {
  const rocblas_test::TerminalReport report{
      "common_selftest", 1.25, 3.5, 1.0e-7, true};

  std::ostringstream out;
  rocblas_test::print_terminal_report(report, out);
  const std::string text = out.str();

  require(text.find("operator=common_selftest") != std::string::npos,
          "terminal report omitted operator");
  require(text.find("elapsed_ms=1.250000") != std::string::npos,
          "terminal report omitted elapsed_ms");
  require(text.find("gflops=3.500000") != std::string::npos,
          "terminal report omitted gflops");
  require(text.find("relative_error=1.000000e-07") != std::string::npos,
          "terminal report omitted relative_error");
  require(text.find("status=pass") != std::string::npos,
          "terminal report omitted pass status");
}

void test_error_and_gflops_helpers() {
  require_near(rocblas_test::guarded_relative_error(10.5, 10.0),
               0.05,
               1.0e-15,
               "relative error should use absolute expected value");
  require(std::isfinite(rocblas_test::guarded_relative_error(1.0, 0.0)),
          "relative error should guard zero expected values");
  require_near(rocblas_test::gflops_from_flops(2.0e9, 2.0), 1000.0, 1.0e-12,
               "gflops conversion mismatch");
  require_near(rocblas_test::gflops_from_flops(2.0e9, 0.0), 0.0, 0.0,
               "non-positive elapsed time should produce zero GFLOPS");
}

void test_reference_blas() {
  const std::array<float, 4> x{{1.0F, -2.0F, 3.0F, 4.0F}};
  const std::array<float, 4> y{{5.0F, 6.0F, -7.0F, 8.0F}};
  const float expected = 1.0F * 5.0F + -2.0F * 6.0F + 3.0F * -7.0F + 4.0F * 8.0F;

  const int n = static_cast<int>(x.size());
  const int inc = 1;
  require_near(sdot_(&n, x.data(), &inc, y.data(), &inc),
               expected,
               1.0e-6,
               "direct BLAS sdot mismatch");
  require_near(rocblas_test::reference_sdot(static_cast<int>(x.size()),
                                            x.data(),
                                            1,
                                            y.data(),
                                            1),
               expected,
               1.0e-6,
               "reference_sdot mismatch");

  const std::array<double, 4> xd{{1.0, -2.0, 3.0, 4.0}};
  const std::array<double, 4> yd{{5.0, 6.0, -7.0, 8.0}};
  require_near(rocblas_test::reference_ddot(static_cast<int>(xd.size()),
                                            xd.data(),
                                            1,
                                            yd.data(),
                                            1),
               static_cast<double>(expected),
               1.0e-12,
               "reference_ddot mismatch");

  require(std::string(rocblas_test::reference_backend_name()).find("blas") != std::string::npos,
          "reference backend name should describe BLAS backend");
}

void test_reference_blas1_fallbacks() {
  std::array<float, 4> x{{1.0F, -2.0F, 3.0F, 4.0F}};
  std::array<float, 4> y{{5.0F, 6.0F, -7.0F, 8.0F}};

  rocblas_test::cpu_axpy(4, 2.0F, x.data(), 1, y.data(), 1);
  require_near(y[0], 7.0, 1.0e-6, "cpu_axpy y0 mismatch");
  require_near(y[2], -1.0, 1.0e-6, "cpu_axpy y2 mismatch");

  rocblas_test::cpu_scal(4, -1.0F, x.data(), 1);
  require_near(x[0], -1.0, 1.0e-6, "cpu_scal x0 mismatch");
  require_near(x[3], -4.0, 1.0e-6, "cpu_scal x3 mismatch");

  std::array<float, 4> copied{{0.0F, 0.0F, 0.0F, 0.0F}};
  rocblas_test::cpu_copy(4, x.data(), 1, copied.data(), 1);
  require(copied == x, "cpu_copy mismatch");

  require_near(rocblas_test::cpu_asum<float, float>(4, copied.data(), 1),
               10.0,
               1.0e-6,
               "cpu_asum mismatch");
  require_near(rocblas_test::cpu_nrm2<float, float>(4, copied.data(), 1),
               std::sqrt(30.0),
               1.0e-6,
               "cpu_nrm2 mismatch");
  require(rocblas_test::cpu_iamax(4, copied.data(), 1) == 4,
          "cpu_iamax should return one-based index");
  require(rocblas_test::cpu_iamin(4, copied.data(), 1) == 1,
          "cpu_iamin should return one-based index");

  std::array<rocblas_half, 2> hx{{rocblas_test::rocblas_half_from_float(1.5F),
                                  rocblas_test::rocblas_half_from_float(2.0F)}};
  std::array<rocblas_half, 2> hy{{rocblas_test::rocblas_half_from_float(3.0F),
                                  rocblas_test::rocblas_half_from_float(4.0F)}};
  const rocblas_half hdot = rocblas_test::reference_hdot(2, hx.data(), 1, hy.data(), 1);
  require_near(rocblas_test::to_float(hdot), 12.5, 1.0e-3, "reference_hdot mismatch");

  std::array<rocblas_bfloat16, 2> bx{{rocblas_test::rocblas_bfloat16_from_float(1.0F),
                                      rocblas_test::rocblas_bfloat16_from_float(2.0F)}};
  std::array<rocblas_bfloat16, 2> by{{rocblas_test::rocblas_bfloat16_from_float(3.0F),
                                      rocblas_test::rocblas_bfloat16_from_float(4.0F)}};
  const rocblas_bfloat16 bfdot = rocblas_test::reference_bfdot(2, bx.data(), 1, by.data(), 1);
  require_near(rocblas_test::to_float(bfdot), 11.0, 2.0e-2, "reference_bfdot mismatch");
}

void test_rocblas_handle() {
  rocblas_test::RocblasHandle handle;
  require(handle.get() != nullptr, "RocblasHandle did not create a handle");

  rocblas_pointer_mode mode = rocblas_pointer_mode_device;
  const rocblas_status status = rocblas_get_pointer_mode(handle.get(), &mode);
  require(status == rocblas_status_success, "rocblas_get_pointer_mode failed");
  require(mode == rocblas_pointer_mode_host,
          "RocblasHandle should leave rocBLAS in host pointer mode by default");
}

void test_hip_timer() {
  rocblas_test::HipEventTimer timer;
  timer.start();
  const hipError_t sync_status = hipDeviceSynchronize();
  require(sync_status == hipSuccess,
          std::string("hipDeviceSynchronize failed: ") + hipGetErrorString(sync_status));
  const float elapsed_ms = timer.stop();
  require(elapsed_ms >= 0.0F, "HipEventTimer returned a negative elapsed time");
}

void test_device_buffer() {
  const std::vector<float> host_in{1.0F, 2.0F, 3.0F, 4.0F};
  std::vector<float> host_out(host_in.size(), 0.0F);

  rocblas_test::DeviceBuffer<float> buffer(host_in.size());
  require(buffer.size() == host_in.size(), "DeviceBuffer size mismatch");
  require(buffer.data() != nullptr, "DeviceBuffer data is null for non-empty allocation");

  buffer.copy_from_host(host_in.data(), host_in.size());
  buffer.copy_to_host(host_out.data(), host_out.size());

  require(host_out == host_in, "DeviceBuffer host/device copy roundtrip mismatch");
}

}  // namespace

int main() {
  try {
    run_case("bench_config_env", test_bench_config_env);
    run_case("terminal_report_fields", test_terminal_report_fields);
    run_case("relative_error_and_gflops", test_error_and_gflops_helpers);
    run_case("reference_blas", test_reference_blas);
    run_case("reference_blas1_fallbacks", test_reference_blas1_fallbacks);
    run_case("rocblas_handle", test_rocblas_handle);
    run_case("hip_timer", test_hip_timer);
    run_case("device_buffer", test_device_buffer);

    rocblas_test::TerminalReport summary{
        "common_selftest", 0.0, 0.0, 0.0, true};
    rocblas_test::print_terminal_report(summary);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "common_selftest failed: " << ex.what() << '\n';
    return 1;
  }
}
