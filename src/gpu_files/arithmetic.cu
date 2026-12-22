
#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cstdio>
#include "matrix_subtypes.hpp"
#include <mutex>
#include "matrix_exceptions.hpp"
#include "gmx_def.hpp"


namespace mach::mx
{   
    void memory_pool();

    #define TILE_W 16
    __global__ void broadcast_kernel(float* __restrict__ mx1, const float* __restrict__ mx2, 
                                        int rows1, int rows2, int cols1, int cols2, const operation op){

        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;

        if(row<rows1 && col<cols1){
            int row2 = row % rows2;
            int col2 = col % cols2;

            auto& m1_val = mx1[row*cols1+col];
            auto m2_val = mx2[row2*cols2 + col2];

            switch(op){
            case operation::ADD: m1_val += m2_val; break;

            case operation::SUBTRACT: m1_val -= m2_val; break;
                
            case operation::DIVIDE: 
                m1_val = (m2_val == 0)? 0: m1_val / m2_val;
                break;

            case operation::MULTIPLY: m1_val *= m2_val; break;
            }
        }
    }

    __global__ void broadcast_scalar_kernel(float* __restrict__ mx1, const float val, 
                                        int rows1, int cols1, const operation op){

        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;

        if(row<rows1 && col<cols1){
            auto& m1_val = mx1[row*cols1+col];

            switch(op){
            case operation::ADD: m1_val += val; break;
            case operation::SUBTRACT: m1_val -= val; break;
            case operation::DIVIDE: 
                m1_val = (val == 0)? 0: m1_val / val;
                break;
            case operation::MULTIPLY: m1_val *= val; break;
            }
        }
    }

    __global__ void sqrt_kernel(float* __restrict__ mx1, long long rows, long long cols){
        auto idx = blockIdx.x * blockDim.x + threadIdx.x;
        if(idx<rows*cols){
            mx1[idx] = sqrtf(mx1[idx]);
        }
    }


    void cuda_broadcast(Gmx& mx1, const Gmx& mx2, const mach::mx::operation op){

        auto rows1 = mx1.get_rows();
        auto cols1 = mx1.get_cols();
        auto rows2 = mx2.get_rows();
        auto cols2 = mx2.get_cols();

        throw_if::not_broadcastable(mx1, mx2, "cuda_broadcast");

        dim3 threads(TILE_W, TILE_W);
        dim3 blocks((cols1 + threads.x-1)/threads.x,
                    (rows1 + threads.y-1)/threads.y);

        broadcast_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(mx1.data(), mx2.data(), rows1, rows2, cols1, cols2, op);
    }

    void cuda_broadcast(Gmx& mx1, float val, const mach::mx::operation op){

        auto rows1 = mx1.get_rows();
        auto cols1 = mx1.get_cols();
        throw_if::empty(mx1, "cuda_broadcast(val)");
        if(op==operation::DIVIDE && val == 0){
            throw std::runtime_error("division by 0 in scalar cuda broadcast");
        }

        dim3 threads(TILE_W, TILE_W);
        dim3 blocks((cols1 + threads.x-1)/threads.x,
                    (rows1 + threads.y-1)/threads.y);

        broadcast_scalar_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(mx1.data(), val, rows1, cols1, op);
    }

    void sqrt(Gmx& gmx){
        memory_pool();
        auto rows = gmx.get_rows();
        auto cols = gmx.get_cols();

        auto threads = 256;
        auto blocks = (rows*cols + threads-1)/threads;
        sqrt_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(gmx.data(), rows, cols);
    }
}
#endif