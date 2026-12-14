#pragma once 
#include <cuda_runtime.h>
#include "gmx.hpp"

//fowrwards

#ifdef USE_CUDA

namespace mach
{    

    inline void check_cuda(cudaError_t err, const char* msg){
        if(err != cudaSuccess){
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    }

    void cuda_matmul(const Gmx& mx1, const Gmx& mx2, Gmx& mx3);

    void cuda_transpose(Gmx& mx);

    void cuda_relu(Gmx& mx1, float multiplier = 0);

    void cuda_broadcast(Gmx& mx1, float val, const mach::operation op);
    void cuda_broadcast(Gmx& mx1, const Gmx& mx2, const mach::operation op);

    //these must be pre made
    //sum, mean, std, var, norm, correlation, because arithmetics are fast, can be delegated to eachother
    void cuda_rolling_sum(Gmx&, int trail);
    void cuda_rolling_mean(Gmx&, int trail);
    void cuda_rolling_var(Gmx&, int trail, int degree = 1);
    void cuda_rolling_std(Gmx&, int tail, int degree = 1);

    void memory_pool(); //CALL THIS ONCE PER START //or call and return if already called

    void cuda_sqrt(Gmx&);
    void cuda_power(Gmx&, int power);

} // namespace mach
#endif