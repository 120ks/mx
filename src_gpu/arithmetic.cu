
#include "mach_gpu.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include "matrix_subtypes.hpp"
#include <mutex>

//for broadcasts
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/functional.h>

namespace mach::gpu
{   
    void cuda_broadcast(Gmx& mx1, const Gmx& mx2, const mach::operation op){

        auto rows1 = mx1.get_rows();
        auto cols1 = mx1.get_cols();
        auto rows2 = mx2.get_rows();
        auto cols2 = mx2.get_cols();

        auto total = rows1*cols1;

        if(rows1!=rows2 || cols1!=cols2){
            throw std::invalid_argument("cuda_broadcast dims must match");
        }
        thrust::device_ptr<float> d_mx1 = thrust::device_pointer_cast(mx1.data());
        const thrust::device_ptr<const float> d_mx2 = thrust::device_pointer_cast(mx2.data());

        auto policy = thrust::cuda::par.on(cudaStreamPerThread);

        switch(op){
            case operation::add: thrust::transform(policy, d_mx1, d_mx1 + total, d_mx2, d_mx1, thrust::plus<float>()); break;

            case operation::substract: thrust::transform(policy, d_mx1, d_mx1 + total, d_mx2, d_mx1, thrust::minus<float>()); break;
                
            case operation::divide: thrust::transform(policy, d_mx1, d_mx1 + total, d_mx2, d_mx1, thrust::divides<float>()); break;

            case operation::multiply: thrust::transform(policy, d_mx1, d_mx1 + total, d_mx2, d_mx1, thrust::multiplies<float>()); break;
        }
    }
}
