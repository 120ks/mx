#include <cuda_runtime.h>
#include <iostream>
#include <cstdint>    
#include "mach_gpu.hpp"

namespace mach::gpu{
    void memory_pool(){
        if(memory_pool_exists){
            return;
        }
        

        int device = 0;
        cudaSetDevice(device);

        
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        size_t bytes = static_cast<size_t>(free_bytes * 0.3);

        cudaMemPool_t mem_pool;
        cudaDeviceGetDefaultMemPool(&mem_pool, device);
        uint64_t threshold = UINT64_MAX;
        
        cudaMemPoolSetAttribute(mem_pool, cudaMemPoolAttrReleaseThreshold, &threshold);

        void* pool_warming;
        cudaMallocAsync(&pool_warming, bytes, cudaStreamPerThread);
        cudaFreeAsync(pool_warming, cudaStreamPerThread);

        cudaStreamSynchronize(cudaStreamPerThread);
        memory_pool_exists = true;
    }
}