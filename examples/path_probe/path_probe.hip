#include <cblas.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <array>
#include <cstddef>
#include <exception>
#include <iostream>
#include <string>

extern "C" float sdot_(const int* n, const float* x, const int* incx, const float* y, const int* incy);

#ifndef ROCM_PATH_VALUE
#define ROCM_PATH_VALUE "<unset>"
#endif

#ifndef ROCBLAS_INCLUDE_DIR_VALUE
#define ROCBLAS_INCLUDE_DIR_VALUE "<unset>"
#endif

#ifndef ROCBLAS_LIBRARY_VALUE
#define ROCBLAS_LIBRARY_VALUE "<unset>"
#endif

#ifndef CBLAS_INCLUDE_DIR_VALUE
#define CBLAS_INCLUDE_DIR_VALUE "<unset>"
#endif

#ifndef CBLAS_LIBRARY_VALUE
#define CBLAS_LIBRARY_VALUE "<unset>"
#endif

namespace
{
void check_rocblas(rocblas_status status, const char* call)
{
    if(status != rocblas_status_success)
    {
        throw std::runtime_error(std::string(call) + " failed: " + rocblas_status_to_string(status));
    }
}
}

int main()
{
    try
    {
        std::cout << "rocBLAS path probe\n";
        std::cout << "ROCM_PATH=" << ROCM_PATH_VALUE << '\n';
        std::cout << "ROCBLAS_INCLUDE_DIR=" << ROCBLAS_INCLUDE_DIR_VALUE << '\n';
        std::cout << "ROCBLAS_LIBRARY=" << ROCBLAS_LIBRARY_VALUE << '\n';
        std::cout << "CBLAS_INCLUDE_DIR=" << CBLAS_INCLUDE_DIR_VALUE << '\n';
        std::cout << "CBLAS_LIBRARY=" << CBLAS_LIBRARY_VALUE << '\n';

        std::cout << "ROCBLAS_VERSION_MAJOR=" << ROCBLAS_VERSION_MAJOR << '\n';
        std::cout << "ROCBLAS_VERSION_MINOR=" << ROCBLAS_VERSION_MINOR << '\n';
        std::cout << "ROCBLAS_VERSION_PATCH=" << ROCBLAS_VERSION_PATCH << '\n';

        int hip_runtime_version = 0;
        const hipError_t hip_status = hipRuntimeGetVersion(&hip_runtime_version);
        if(hip_status == hipSuccess)
        {
            std::cout << "HIP_RUNTIME_VERSION=" << hip_runtime_version << '\n';
        }
        else
        {
            std::cout << "HIP_RUNTIME_VERSION=unavailable: " << hipGetErrorString(hip_status) << '\n';
        }

        size_t version_length = 0;
        check_rocblas(rocblas_get_version_string_size(&version_length),
                      "rocblas_get_version_string_size");
        std::string version(version_length, '\0');
        check_rocblas(rocblas_get_version_string(version.data(), version.size()),
                      "rocblas_get_version_string");
        if(!version.empty() && version.back() == '\0')
        {
            version.pop_back();
        }
        std::cout << "rocBLAS runtime version=" << version << '\n';

        const std::array<float, 3> x{1.0F, 2.0F, 3.0F};
        const std::array<float, 3> y{4.0F, 5.0F, 6.0F};
        const CBLAS_ORDER cblas_order_probe = CblasRowMajor;
        std::cout << "CBLAS_HEADER_PROBE=" << static_cast<int>(cblas_order_probe) << '\n';

        const int n = static_cast<int>(x.size());
        const int inc = 1;
        const float dot = sdot_(&n, x.data(), &inc, y.data(), &inc);
        std::cout << "BLAS_SDOT_PROBE=" << dot << '\n';

        if(dot != 32.0F)
        {
            throw std::runtime_error("BLAS sdot returned an unexpected result");
        }

        return 0;
    }
    catch(const std::exception& ex)
    {
        std::cerr << "path_probe failed: " << ex.what() << '\n';
        return 1;
    }
}
