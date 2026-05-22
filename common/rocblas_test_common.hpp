#ifndef ROCBLAS_TEST_COMMON_ROCBLAS_TEST_COMMON_HPP_
#define ROCBLAS_TEST_COMMON_ROCBLAS_TEST_COMMON_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <limits>

#include "bench_config.hpp"
#include "terminal_report.hpp"

namespace rocblas_test {

inline void check_hip(hipError_t status, const char* call) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(call) + " failed: " + hipGetErrorString(status));
  }
}

inline void check_rocblas(rocblas_status status, const char* call) {
  if (status != rocblas_status_success) {
    throw std::runtime_error(std::string(call) + " failed");
  }
}

class RocblasHandle {
 public:
  RocblasHandle() : handle_(nullptr) {
    check_rocblas(rocblas_create_handle(&handle_), "rocblas_create_handle");
    check_rocblas(rocblas_set_pointer_mode(handle_, rocblas_pointer_mode_host),
                  "rocblas_set_pointer_mode");
  }

  RocblasHandle(const RocblasHandle&) = delete;
  RocblasHandle& operator=(const RocblasHandle&) = delete;

  RocblasHandle(RocblasHandle&& other) noexcept : handle_(other.handle_) {
    other.handle_ = nullptr;
  }

  RocblasHandle& operator=(RocblasHandle&& other) noexcept {
    if (this != &other) {
      reset();
      handle_ = other.handle_;
      other.handle_ = nullptr;
    }
    return *this;
  }

  ~RocblasHandle() { reset(); }

  rocblas_handle get() const { return handle_; }

 private:
  void reset() {
    if (handle_ != nullptr) {
      rocblas_destroy_handle(handle_);
      handle_ = nullptr;
    }
  }

  rocblas_handle handle_;
};

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t size) : data_(nullptr), size_(size) {
    if (size_ > 0) {
      check_hip(hipMalloc(reinterpret_cast<void**>(&data_), size_ * sizeof(T)), "hipMalloc");
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      data_ = other.data_;
      size_ = other.size_;
      other.data_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }

  ~DeviceBuffer() { reset(); }

  T* data() const { return data_; }
  std::size_t size() const { return size_; }

  void copy_from_host(const T* host_data, std::size_t count) {
    if (count > size_) {
      throw std::runtime_error("DeviceBuffer copy_from_host count exceeds buffer size");
    }
    if (count > 0) {
      check_hip(hipMemcpy(data_, host_data, count * sizeof(T), hipMemcpyHostToDevice),
                "hipMemcpy host-to-device");
    }
  }

  void copy_to_host(T* host_data, std::size_t count) const {
    if (count > size_) {
      throw std::runtime_error("DeviceBuffer copy_to_host count exceeds buffer size");
    }
    if (count > 0) {
      check_hip(hipMemcpy(host_data, data_, count * sizeof(T), hipMemcpyDeviceToHost),
                "hipMemcpy device-to-host");
    }
  }

 private:
  void reset() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
      size_ = 0;
    }
  }

  T* data_;
  std::size_t size_;
};

class HipEventTimer {
 public:
  HipEventTimer() : start_(nullptr), stop_(nullptr), started_(false) {
    check_hip(hipEventCreate(&start_), "hipEventCreate start");
    check_hip(hipEventCreate(&stop_), "hipEventCreate stop");
  }

  HipEventTimer(const HipEventTimer&) = delete;
  HipEventTimer& operator=(const HipEventTimer&) = delete;

  ~HipEventTimer() {
    if (start_ != nullptr) {
      (void)hipEventDestroy(start_);
    }
    if (stop_ != nullptr) {
      (void)hipEventDestroy(stop_);
    }
  }

  void start(hipStream_t stream = nullptr) {
    check_hip(hipEventRecord(start_, stream), "hipEventRecord start");
    started_ = true;
  }

  float stop(hipStream_t stream = nullptr) {
    if (!started_) {
      throw std::runtime_error("HipEventTimer stop called before start");
    }
    check_hip(hipEventRecord(stop_, stream), "hipEventRecord stop");
    check_hip(hipEventSynchronize(stop_), "hipEventSynchronize stop");
    float elapsed_ms = 0.0f;
    check_hip(hipEventElapsedTime(&elapsed_ms, start_, stop_), "hipEventElapsedTime");
    started_ = false;
    return elapsed_ms;
  }

 private:
  hipEvent_t start_;
  hipEvent_t stop_;
  bool started_;
};

inline double guarded_relative_error(double actual, double expected) {
  const double denominator = std::max(std::abs(expected), std::numeric_limits<double>::epsilon());
  return std::abs(actual - expected) / denominator;
}

inline bool within_tolerance(double relative_error, double tolerance) {
  return relative_error <= tolerance;
}

inline double gflops_from_flops(double flops, double elapsed_ms) {
  if (elapsed_ms <= 0.0) {
    return 0.0;
  }
  return flops / elapsed_ms / 1.0e6;
}

template <typename T>
inline T* data_or_null(T* pointer, std::size_t size) {
  return size == 0 ? nullptr : pointer;
}

}  // namespace rocblas_test

#endif  // ROCBLAS_TEST_COMMON_ROCBLAS_TEST_COMMON_HPP_
