#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <mutex>
#include "benchmark.hpp"
#include "matrix_exceptions.hpp"
#include "gmx_def.hpp"

namespace mach::mx
{  
    inline void check_cublas(cublasStatus_t status, const char* msg) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(msg) + " [" + std::to_string(static_cast<int>(status)) +
            ": " + cublasGetStatusName(status) + " - " + cublasGetStatusString(status) + "]"
        );
    }
    
}

    void matmul(const Gmx& mx1, const Gmx& mx2, Gmx& mx3){
        throw_if::not_matmul(mx1, mx2, "cuda_matmul");
        throw_if::empty(mx1, "cuda_matmul");
        const float* d_m1 = mx1.data();
        const float* d_m2 = mx2.data();
        float* d_m3 = mx3.data();

        int rows = mx1.get_rows();
        int ks = mx1.get_cols();
        int rows2 = mx2.get_rows();
        int cols = mx2.get_cols();

        cublasHandle_t handle = nullptr;
        cublasCreate(&handle);
        cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;

        const float alpha = 1.0f;
        const float beta = 0.0f;
        status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, ks, &alpha,
                    d_m2, CUDA_R_32F, cols,
                    d_m1, CUDA_R_32F, ks,
                    &beta,
                    d_m3, CUDA_R_32F, cols,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);

        cublasDestroy(handle);
        check_cublas(status, "cublasGemmEx failed");
    }

    Gmx matmul(const Gmx& mx1, const Gmx& mx2){
        Gmx mx3{mx1.get_rows(), mx2.get_cols()};
        matmul(mx1, mx2, mx3);
        return mx3;
    }
} // namespace mach::gpu
#endif