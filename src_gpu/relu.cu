#include "mach_gpu.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <mutex>
#include "benchmark.hpp"
#include "iostream"



namespace mach::gpu{
    __global__ void Relu_kernel(float* __restrict__ mx, long long N, float multiplier = 0){

        long long idx = blockIdx.x * blockDim.x + threadIdx.x;

        if(idx<N){
            auto val = mx[idx<0];
            mx[idx] = (val<0) ? val*multiplier : val;
        }
    }   

    void cuda_Relu(Gmx& gmx1, float multiplier){
        auto rows = gmx1.get_rows();
        auto cols = gmx1.get_cols();

        auto threads = 256LL;
        auto blocks = (rows*cols + threads-1)/threads;

        Relu_kernel<<<blocks, threads>>>(gmx1.data(), rows*cols, multiplier);
    }
}




