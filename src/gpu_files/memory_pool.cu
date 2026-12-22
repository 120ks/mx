#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <iostream>
#include <cstdint>    
#include <iostream>
#include <mutex>
#include <thread>

namespace mach::mx{

    static std::once_flag memory_pool_flag;
    void check_cuda(cudaError_t err, const char* msg);
    inline void init_memory_pool(){

        int device = 0;
        check_cuda(cudaSetDevice(device), "cudaSetDevice failed");
        
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo failed");
        size_t bytes = static_cast<size_t>(free_bytes * 0.3);

        cudaMemPool_t mem_pool;
        check_cuda(cudaDeviceGetDefaultMemPool(&mem_pool, device), "cudaDeviceGetDefaultMemPool failed");
        uint64_t threshold = UINT64_MAX;
        
        check_cuda(cudaMemPoolSetAttribute(mem_pool, cudaMemPoolAttrReleaseThreshold, &threshold), "cudaMemPoolSetAttribute failed");

        void* pool_warming;
        check_cuda(cudaMallocAsync(&pool_warming, bytes, cudaStreamPerThread), "cudaMallocAsync failed");
        check_cuda(cudaFreeAsync(pool_warming, cudaStreamPerThread), "cudaFreeAsync failed");

        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "cudaStreamSynchronize failed");
    }

    void memory_pool(){
        std::call_once(memory_pool_flag, init_memory_pool);
    }
}
#endif