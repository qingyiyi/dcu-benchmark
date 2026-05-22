#include "blas1_test_common.hpp"

#include <exception>
#include <iostream>

// Terminal report fields: elapsed_ms, gflops, relative_error, status.

int main()
{
    try
    {
        auto call = [](rocblas_handle handle, rocblas_int n, auto alpha, auto x, rocblas_int incx, rocblas_int batch_count) { return rocblas_zdscal_batched(handle, n, alpha, x, incx, batch_count); };
        return rocblas_blas1_bench::run_scal_batched<rocblas_double_complex, double>(ROCBLAS_OPERATOR_NAME,
                             ROCBLAS_OPERATOR_PRECISION_PREFIX,
                             ROCBLAS_OPERATOR_VARIANT,
                             call);
    }
    catch(const std::exception& ex)
    {
        std::cerr << ROCBLAS_OPERATOR_NAME << " failed: " << ex.what() << '\n';
        rocblas_test::TerminalReport report(ROCBLAS_OPERATOR_NAME,
                                            "blas1",
                                            "complex_double_real_alpha",
                                            "batched",
                                            "error",
                                            0.0,
                                            0.0,
                                            1.0,
                                            false);
        rocblas_test::print_terminal_report(report);
        return 1;
    }
}
