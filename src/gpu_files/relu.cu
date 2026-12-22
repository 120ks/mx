#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cstdio>
#include <mutex>
#include "benchmark.hpp"
#include "iostream"
#include "gmx_def.hpp"



namespace mach::mx{
    __global__ void relu_kernel(float* __restrict__ mx, long long N, float multiplier = 0){

        long long idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx<N){
            auto val = mx[idx<0];
            mx[idx] = (val<0) ? val*multiplier : val;
        }
    }
    void cuda_relu(Gmx& gmx1, float multiplier){
        auto rows = gmx1.get_rows();
        auto cols = gmx1.get_cols();

        auto threads = 256;
        auto blocks = (rows*cols + threads-1)/threads;

        relu_kernel<<<blocks, threads>>>(gmx1.data(), rows*cols, multiplier);
    }
}
#endif



