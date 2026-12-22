#ifdef USE_CUDA
#include "matrix_exceptions.hpp"
#include "gmx_def.hpp"

namespace mach::mx{ 
    void memory_pool();
    void check_cuda(cudaError_t err, const char* msg);
    /**
     * @attention first argument is destination, second is what will be copied
     * matrix must be of type float
    */
    void copy_device(Matrix<float> &mx, const Gmx &gmx){
        memory_pool();
        throw_if::empty(mx, "copy_device");
        throw_if::empty(gmx, "copy_device");
        throw_if::not_same_dims(mx, gmx, "copy_device");

        check_cuda(cudaMemcpyAsync(mx.begin(), gmx.data(), gmx.get_alloc(), 
                    cudaMemcpyDeviceToHost, cudaStreamPerThread), 
                    "cuda memcpy copy device");

        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), 
                    "cudaStreamSynchronize copy_device");
        return;
    }

    /**
     * @attention first argument is destination, second is what will be copied
     * matrix must be of type float
    */
    void copy_host(Gmx &gmx, const Matrix<float> &mx){
        memory_pool();
        throw_if::empty(mx, "copy_host");
        throw_if::empty(gmx, "copy_host");
        throw_if::not_same_dims(mx, gmx, "copy_host");

        check_cuda(cudaMemcpyAsync(gmx.data(), mx.begin(), gmx.get_alloc(), 
                    cudaMemcpyHostToDevice, cudaStreamPerThread), 
                    "cuda memcpy copy host");
                    
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), 
                    "cudaStreamSynchronize copy_device");         
        return;
    }
}
#endif