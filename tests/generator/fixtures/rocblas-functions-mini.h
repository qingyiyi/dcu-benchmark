/* Minimal rocblas-functions.h fixture for generator parser tests.
 *
 * This intentionally mixes first-scope operators with APIs that M1 should
 * filter or defer. The declarations use rocBLAS-like formatting so the parser
 * must read function declarations from this header instead of returning a
 * prebuilt manifest.
 */

#ifndef ROCBLAS_FUNCTIONS_MINI_H
#define ROCBLAS_FUNCTIONS_MINI_H

#ifndef ROCBLAS_EXPORT
#define ROCBLAS_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void* rocblas_handle;
typedef int rocblas_status;
typedef int rocblas_int;
typedef int rocblas_operation;
typedef int rocblas_datatype;
typedef int rocblas_compute_type;

ROCBLAS_EXPORT rocblas_status rocblas_saxpy(rocblas_handle handle,
                                            rocblas_int n,
                                            const float* alpha,
                                            const float* x,
                                            rocblas_int incx,
                                            float* y,
                                            rocblas_int incy);

ROCBLAS_EXPORT rocblas_status rocblas_saxpy_batched(rocblas_handle handle,
                                                    rocblas_int n,
                                                    const float* alpha,
                                                    const float* const x[],
                                                    rocblas_int incx,
                                                    float* const y[],
                                                    rocblas_int incy,
                                                    rocblas_int batch_count);

ROCBLAS_EXPORT rocblas_status rocblas_saxpy_strided_batched(rocblas_handle handle,
                                                            rocblas_int n,
                                                            const float* alpha,
                                                            const float* x,
                                                            rocblas_int incx,
                                                            rocblas_int stride_x,
                                                            float* y,
                                                            rocblas_int incy,
                                                            rocblas_int stride_y,
                                                            rocblas_int batch_count);

ROCBLAS_EXPORT rocblas_status rocblas_saxpy_64(rocblas_handle handle,
                                               long n,
                                               const float* alpha,
                                               const float* x,
                                               long incx,
                                               float* y,
                                               long incy);

ROCBLAS_EXPORT rocblas_status rocblas_sgemv(rocblas_handle handle,
                                            rocblas_operation trans,
                                            rocblas_int m,
                                            rocblas_int n,
                                            const float* alpha,
                                            const float* A,
                                            rocblas_int lda,
                                            const float* x,
                                            rocblas_int incx,
                                            const float* beta,
                                            float* y,
                                            rocblas_int incy);

ROCBLAS_EXPORT rocblas_status rocblas_sgemv_batched(rocblas_handle handle,
                                                    rocblas_operation trans,
                                                    rocblas_int m,
                                                    rocblas_int n,
                                                    const float* alpha,
                                                    const float* const A[],
                                                    rocblas_int lda,
                                                    const float* const x[],
                                                    rocblas_int incx,
                                                    const float* beta,
                                                    float* const y[],
                                                    rocblas_int incy,
                                                    rocblas_int batch_count);

ROCBLAS_EXPORT rocblas_status rocblas_sgemm(rocblas_handle handle,
                                            rocblas_operation transa,
                                            rocblas_operation transb,
                                            rocblas_int m,
                                            rocblas_int n,
                                            rocblas_int k,
                                            const float* alpha,
                                            const float* A,
                                            rocblas_int lda,
                                            const float* B,
                                            rocblas_int ldb,
                                            const float* beta,
                                            float* C,
                                            rocblas_int ldc);

ROCBLAS_EXPORT rocblas_status rocblas_sgemm_batched(rocblas_handle handle,
                                                    rocblas_operation transa,
                                                    rocblas_operation transb,
                                                    rocblas_int m,
                                                    rocblas_int n,
                                                    rocblas_int k,
                                                    const float* alpha,
                                                    const float* const A[],
                                                    rocblas_int lda,
                                                    const float* const B[],
                                                    rocblas_int ldb,
                                                    const float* beta,
                                                    float* const C[],
                                                    rocblas_int ldc,
                                                    rocblas_int batch_count);

ROCBLAS_EXPORT rocblas_status rocblas_gemm_ex(rocblas_handle handle,
                                              rocblas_operation transa,
                                              rocblas_operation transb,
                                              rocblas_int m,
                                              rocblas_int n,
                                              rocblas_int k,
                                              const void* alpha,
                                              const void* A,
                                              rocblas_datatype a_type,
                                              rocblas_int lda,
                                              const void* B,
                                              rocblas_datatype b_type,
                                              rocblas_int ldb,
                                              const void* beta,
                                              void* C,
                                              rocblas_datatype c_type,
                                              rocblas_int ldc,
                                              rocblas_compute_type compute_type,
                                              rocblas_int flags);

ROCBLAS_EXPORT rocblas_status rocblas_get_version_string(char* buf,
                                                         size_t len);

ROCBLAS_EXPORT rocblas_status rocblas_clear_handle(rocblas_handle handle);

ROCBLAS_EXPORT rocblas_status rocblas_futuremagic(rocblas_handle handle,
                                                  rocblas_int n,
                                                  const float* x,
                                                  rocblas_int incx);

#ifdef __cplusplus
}
#endif

#endif /* ROCBLAS_FUNCTIONS_MINI_H */
