#include "blas1_test_common.hpp"

#include <exception>
#include <iostream>

// Terminal report fields: elapsed_ms, gflops, relative_error, status.

int main()
{
    try
    {
        auto call = [](rocblas_handle handle, rocblas_int n, auto x, rocblas_int incx, auto y, rocblas_int incy, auto result) { return rocblas_hdot(handle, n, x, incx, y, incy, result); };
        return rocblas_blas1_bench::run_dot<rocblas_half, rocblas_half>(ROCBLAS_OPERATOR_NAME,
                             ROCBLAS_OPERATOR_PRECISION_PREFIX,
                             ROCBLAS_OPERATOR_VARIANT, false,
                             call);
    }
    catch(const std::exception& ex)
    {
        std::cerr << ROCBLAS_OPERATOR_NAME << " failed: " << ex.what() << '\n';
        rocblas_test::TerminalReport report(ROCBLAS_OPERATOR_NAME,
                                            "blas1",
                                            "half",
                                            "standard",
                                            "error",
                                            0.0,
                                            0.0,
                                            1.0,
                                            false);
        rocblas_test::print_terminal_report(report);
        return 1;
    }
}
