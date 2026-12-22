#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cstdio>
#include <mutex>
#include "benchmark.hpp"
#include "iostream"
#include "gmx_def.hpp"


namespace mach::mx
{
    #define TILE_W 16
    void memory_pool();

    __global__ void transpose_kernel(float* __restrict__ mx1_out, const float* __restrict__ mx1_in, int rows, int cols){
        int in_row = blockIdx.y*blockDim.y + threadIdx.y;
        int in_col = blockIdx.x*blockDim.x + threadIdx.x;
        
        int out_row = blockIdx.x*blockDim.y + threadIdx.y;
        int out_col = blockIdx.y*blockDim.x + threadIdx.x;

        __shared__ float mx1_cache[TILE_W][TILE_W+1];

        int ty = threadIdx.y;
        int tx = threadIdx.x;

        //load cache
        if(in_row < rows && in_col<cols){
            mx1_cache[ty][tx] = mx1_in[in_row*cols+in_col];
        }
        __syncthreads();

        if(out_row<cols && out_col<rows){
            mx1_out[out_row*rows + out_col] = mx1_cache[tx][ty];
        }
    }

    void cuda_transpose(Gmx& mx){
        memory_pool();
        auto rows = mx.get_rows();
        auto cols = mx.get_cols();

        long long alloc_mx = mx.get_alloc();
        float* d_mx = mx.data();
        float* d_mxT = nullptr;

        cudaMallocAsync(&d_mxT, alloc_mx, cudaStreamPerThread);

        dim3 threads(TILE_W, TILE_W);
        dim3 blocks((cols + threads.x-1)/threads.x, (rows+threads.y-1)/threads.y);

        transpose_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(d_mxT, d_mx, rows, cols);
        mx.m_rows = cols;
        mx.m_cols = rows;
        //new gen from gmx.transpose()
        std::swap(mx.m_data, d_mxT);
        cudaFreeAsync(d_mxT, cudaStreamPerThread);
    }
} // namespace mach::gpu
#endif //USE_CUDA