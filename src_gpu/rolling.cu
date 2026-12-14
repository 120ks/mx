#include "mach_gpu.hpp"
#include "gmx.hpp"
#include "matrix_view.hpp"

#define TILE_W 16

namespace mach
{
    __global__ void add_rolling_kernell(float* mx, const float* mx_copy, int rows, int cols, int trail){
        auto row = blockIdx.y * blockDim.y + threadIdx.y;
        auto col = blockIdx.x * blockDim.x + threadIdx.x;
        
        if(row<rows && col<cols){
            if(row<trail){
                mx[row * cols + col] = 0.0f;
                return;
            }   
            for(int t = 1; t<trail+1; t++){
                mx[row * cols + col] += mx_copy[(row-t) * cols + col];
            }
        }
    }

    void cuda_rolling_sum(Gmx &gmx, int trail){
        auto rows = gmx.get_rows();
        auto cols = gmx.get_cols();

        if(trail<0){
            throw std::invalid_argument("trail cannot be negative on gpu trail");
        }
        if(trail == 0){
            return;
        }
        if(trail>rows){
            throw std::invalid_argument("trail cannot be over rows");
        }
        const Gmx gmx_copy = gmx;
        dim3 threads(TILE_W, TILE_W);

        dim3 blocks((cols + threads.x -1)/ threads.x, 
                    (rows + threads.y -1) / threads.y);

        add_rolling_kernell<<<blocks, threads, 0, cudaStreamPerThread>>>(gmx.data(), gmx_copy.data(), rows, cols, trail);
        cudaStreamSynchronize(cudaStreamPerThread);
    }


    
    void cuda_rolling_mean(Gmx &gmx, int trail){
        cuda_rolling_sum(gmx, trail);
        cuda_broadcast(gmx, trail, operation::divide);
    }

    void cuda_rolling_var(Gmx &gmx, int trail, int degree){
        auto means = gmx.copy();
        cuda_rolling_mean(means, trail);
        gmx -= means;
        gmx *= gmx;
        cuda_rolling_sum(gmx, trail);
        cuda_broadcast(gmx, trail-degree, operation::divide);
    }

    void cuda_rolling_std(Gmx &gmx, int trail, int degree){
        cuda_rolling_var(gmx, trail, degree);
        cuda_sqrt(gmx);
    }
} // namespace mach



