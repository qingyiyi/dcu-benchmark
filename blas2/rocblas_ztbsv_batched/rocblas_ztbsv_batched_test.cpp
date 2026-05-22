#include "blas2_test_common.hpp"

#include <exception>
#include <iostream>

// Terminal report fields: elapsed_ms, gflops, relative_error, status.

int main()
{
    try
    {
        auto call = [](rocblas_handle handle, rocblas_fill uplo, rocblas_operation trans, rocblas_diagonal diag, rocblas_int n, rocblas_int k, auto A, rocblas_int lda, auto x, rocblas_int incx, rocblas_int batch_count) { return rocblas_ztbsv_batched(handle, uplo, trans, diag, n, k, A, lda, x, incx, batch_count); };
        return rocblas_blas2_bench::run_tbx_batched<rocblas_double_complex>(ROCBLAS_OPERATOR_NAME,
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
