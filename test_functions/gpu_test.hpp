#pragma once

#include "mx.hpp"

namespace mach
{   
    void gpu_test(){
        std::cout<<"calling with float->gpu, and int ->scalar fallback"<<'\n';
        std::cout<<"smaller 10x10 for number correctness and 4128, 4128for speed"<<'\n';

        Matrix<float> mxf{4128,4128, 1};
        Matrix<int> mxi{4128,4128, 1};

        Matrix<double> mxf2{10, 10};
        Matrix<int> mxi2{10,10};
        mxf2.randomize_uniform(1, 10);
        mxi2.randomize_uniform(1, 10);

        std::cout<<mxf2.transpose();
        std::cout<<mxf2.transpose();
        std::cout<<mxf2.get_transposed();
        mxf2.transpose();

        std::cout<<mxi2.transpose();
        std::cout<<mxi2.transpose();
        std::cout<<mxi2.get_transposed();
        mxi2.transpose();

        Gmx Gmf2 = mxf2.G();
        Gmf2.rolling_sum(2);
        std::cout<<Gmf2.X();

        std::cout<<"speed with gpu converted mx\n";

        Gmx Gmf = mxf.G();
        mach::benchmark::Timer timer{};
        for(int i = 0; i<10; i++){
            Gmf.transpose();
            timer.save_and_reset();
        }
        
        std::cerr<<"gpu_avg_time->"<<timer.result_avg()<<"_ms\n";
        timer.clear_results();
        timer.reset();
        std::cerr<<"here\n";
        for(int i = 0; i<10; i++){
            mxi.transpose();
            timer.save_and_reset();
        }
        std::cerr<<"fallback_avg_time->"<<timer.result_avg()<<"_ms\n";
        std::cerr<<"\nwith matmul, the operation always converts to atleat float, meaning if USE_CUDA, it always uses gpu_matmul\n";
        std::cerr<<(Matrix<float>(mxf2.G().matmul(mxf2)));

        auto gmf_copy = Gmf;
        auto gmf_copy2 = Gmf;

        timer.clear_results();
        timer.reset();

        for(int i = 0; i<10; i++){
            cuda_matmul(gmf_copy, Gmf, gmf_copy2);
            timer.save_and_reset();
        }
        std::cerr<<"gpu_avg_time->"<<timer.result_avg()<<"_ms\n";

        std::cerr<<"because time to convert to gmx > default broadcast, default broadcast is used, however using gmx, yield speed of\n";

        timer.clear_results();
        timer.reset();

        for(int i = 0; i<10; i++){
            gmf_copy2 += gmf_copy;
            timer.save_and_reset();
        }
        std::cerr<<"gpu_avg_time->"<<timer.result_avg()<<"_ms\n";

        std::cout<<"versus conversion inbetween\n";
        timer.clear_results();
        timer.reset();

        for(int i = 0; i<10; i++){
            mxf = mxf.G() += mxf.G();
            timer.save_and_reset();
        }
        std::cerr<<"converted_avg_time->"<<timer.result_avg()<<"_ms\n";
    }
    
} // namespace mach
