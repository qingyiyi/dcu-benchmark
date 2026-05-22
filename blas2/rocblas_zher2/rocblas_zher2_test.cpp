#include "blas2_test_common.hpp"

#include <exception>
#include <iostream>

// Terminal report fields: elapsed_ms, gflops, relative_error, status.

int main()
{
    try
    {
        auto call = [](rocblas_handle handle, rocblas_fill uplo, rocblas_int n, auto alpha, auto x, rocblas_int incx, auto y, rocblas_int incy, auto A, rocblas_int lda) { return rocblas_zher2(handle, uplo, n, alpha, x, incx, y, incy, A, lda); };
        return rocblas_blas2_bench::run_rank2<rocblas_double_complex, rocblas_double_complex>(ROCBLAS_OPERATOR_NAME,
                             ROCBLAS_OPERATOR_PRECISION_PREFIX,
                             ROCBLAS_OPERATOR_VARIANT,
                             call);
    }
    catch(const std::exception& ex)
    {
        std::cerr << ROCBLAS_OPERATOR_NAME << " failed: " << ex.what() << '\n';
        rocblas_test::TerminalReport report(ROCBLAS_OPERATOR_NAME,
                                            "blas2",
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
