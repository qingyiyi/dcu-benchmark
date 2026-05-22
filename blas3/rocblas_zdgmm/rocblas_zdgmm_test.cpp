#include "blas3_test_common.hpp"

#include <exception>
#include <iostream>

// Terminal report fields: elapsed_ms, gflops, relative_error, status.

int main()
{
    try
    {
        auto call = [](rocblas_handle handle, rocblas_side side, rocblas_int m, rocblas_int n, auto A, rocblas_int lda, auto x, rocblas_int incx, auto C, rocblas_int ldc) { return rocblas_zdgmm(handle, side, m, n, A, lda, x, incx, C, ldc); };
        return rocblas_blas3_bench::run_dgmm<rocblas_double_complex>(ROCBLAS_OPERATOR_NAME,
                             ROCBLAS_OPERATOR_PRECISION_PREFIX,
                             ROCBLAS_OPERATOR_VARIANT,
                             call);
    }
    catch(const std::exception& ex)
    {
        std::cerr << ROCBLAS_OPERATOR_NAME << " failed: " << ex.what() << '\n';
        rocblas_test::TerminalReport report(ROCBLAS_OPERATOR_NAME,
                                            "blas3",
                                            "complex_double",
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
