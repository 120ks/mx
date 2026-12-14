#pragma once
#include "matrix_exceptions.hpp"
#include "matrix.hpp"
#include "gmx.hpp"
//dont let these get out to other functions
#ifdef USE_CUDA

namespace mach{ 
    void memory_pool();
    void check_cuda(cudaError_t err, const char* msg);
    /**
     * @attention first argument is destination, second is what will be copied
     * give non gmx mx object first, then gmx
    */
    template<typename Tmx, typename T>
    inline void copy_device(Matrix_base<Tmx, T> &mxb, const Gmx &gmx){
        memory_pool();
        auto rows = mxb.get_rows();
        auto cols = mxb.get_cols();
        throw_if::empty(gmx, "copy_device");
        throw_if::not_same_dims(gmx, mxb, "copy_device");

        if constexpr(std::is_same_v<T, float>){
            if(mxb.begin()){
                check_cuda(cudaMemcpyAsync(mxb.begin(), gmx.data(), gmx.get_alloc(), 
                            cudaMemcpyDeviceToHost, cudaStreamPerThread), 
                            "cuda memcpy copy device");
                check_cuda(cudaStreamSynchronize(cudaStreamPerThread), 
                            "cudaStreamSynchronize copy_device");
                return;
            }
        }
        Matrix<float> mx{rows, cols};
        check_cuda(cudaMemcpyAsync(mx.begin(), gmx.data(), gmx.get_alloc(), 
                    cudaMemcpyDeviceToHost, cudaStreamPerThread), 
                    "cuda memcpy copy device");

        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), 
                    "cudaStreamSynchronize copy_device");
        mxb = mx;
    }

    /**
     * @attention first argument is destination, second is what will be copied
     * give non gmx mx object first, then gmx
    */
    template<typename Tmx, typename T>
    inline void copy_host(Gmx &gmx, const Matrix_base<Tmx, T>& mxb){
        memory_pool();
        auto rows = mxb.get_rows();
        auto cols = mxb.get_cols();
        throw_if::empty(gmx, "copy_host");
        throw_if::not_same_dims(gmx, mxb, "copy_host");

        if constexpr(std::is_same_v<T, float>){
            if(mxb.begin()){
                check_cuda(cudaMemcpyAsync(gmx.data(), mxb.begin(), gmx.get_alloc(), 
                            cudaMemcpyHostToDevice, cudaStreamPerThread), 
                            "cuda memcpy copy host");
                check_cuda(cudaStreamSynchronize(cudaStreamPerThread), 
                            "cudaStreamSynchronize copy_device");         
                return;
            }
        }
        mach::array<float> mx(rows*cols);
        #pragma omp parallel for collapse(2) schedule(static)
        for(size_t r = 0; r<rows; r++){
            for(size_t c = 0; c<cols; c++){
                mx[r*cols + c] = mxb(r, c);
            }
        }
        check_cuda(cudaMemcpyAsync(gmx.data(), mx.begin(), gmx.get_alloc(), 
                    cudaMemcpyHostToDevice, cudaStreamPerThread), 
                    "cuda memcpy copy host");

        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), 
                    "cudaStreamSynchronize copy_device");
    }
}
#endif