#pragma once 
#include "mx.hpp"


namespace mach
{
    void speed_test(long long rows = 256, long long cols = 256, long long iterations = 50)
    {   
        std::cout<<"speed testing"<<std::endl;
        std::cout<<"press enter to continue\n"<<std::endl;
        std::cout<<"it is important to note that certain aspects of the program are faster depending on if you\n"
                    "have enabled features such as avx and cuda (nvdia)\n";

        std::string s{};

        std::getline(std::cin, s);

        Matrix<float> matrix1{rows, cols, 1};
        Matrix<float> matrix2{cols, rows, 1};
        std::cout<<std::format("testing speed, matrix is ({}x{}), with {} iterations per course", rows, cols, iterations)<<std::endl<<std::endl;
        
        std::cout<<"one iter is matmul product"<<std::endl;
        std::cout<<'\n';
        mach::benchmark::Timer timer{};

        #ifdef USE_CUDA
            auto gmx1 = matrix1.G();
            auto gmx2 = matrix2.G();
            timer.clear_results();
            timer.reset();
            for(long long i = 0 ; i<iterations ; i++)
            {   
                gmx1.matmul(gmx2);
                std::cerr<<"\x1b[1A\x1b[2K";
                std::cerr<<timer.get_elapsed()<<'\n';
                timer.save_and_reset();
            }
        #else
            for(long long i{} ; i<iterations ; i++)
            {   
                matrix1.matmul(matrix2);
                std::cerr<<"\x1b[1A\x1b[2K";
                std::cerr<<timer.get_elapsed()<<'\n';
                timer.reset();
                timer.save_and_reset();
            }
        #endif

        std::cout<<"avg per iteration -> "<< timer.result_avg()<<"_ms\n"<<std::endl<<std::endl;
        std::cout<<'\n';
        std::cout<<"press enter to continue\n"<<std::endl;
        std::getline(std::cin, s);

        std::cout<<"operations +-/*"<<std::endl;
        std::cout<<"one iter is is all arithmetic operators, mx *= 1, mx *=mx, mx*1 mx*mx for all arithmetics"<<std::endl;
        std::cout<<"with assign on all binary operations"<<std::endl;
        std::getline(std::cin, s);
        std::cerr<<'\n';
        
        matrix1 = 1;
    

        #ifdef USE_CUDA
            auto gmx3 = gmx1;
            timer.clear_results();
            timer.reset();
            for(long long i = 0 ; i<iterations ; i++)
            {   
                gmx1 += 1.0f;
                gmx1 -= 1.0f;
                gmx1 *= 1.0f;
                gmx1 /= 1.0f;

                gmx1 += gmx2;
                gmx1 -= gmx2;
                gmx1 *= gmx2;
                gmx1 /= gmx2;

                gmx1 = gmx2 + 1.0f;
                gmx1 = gmx2 - 1.0f;
                gmx1 = gmx2 * 1.0f;
                gmx1 = gmx2 / 1.0f;

                gmx1 = gmx2 + gmx3;
                gmx1 = gmx2 - gmx3;
                gmx1 = gmx2 * gmx3;
                gmx1 = gmx2 / gmx3;
                std::cerr<<"\x1b[1A\x1b[2K";
                std::cerr<<timer.get_elapsed()<<'\n';
                timer.save_and_reset();
            }

        #else
            auto mxb = matrix1;
            timer.clear_results();
            timer.reset();
            for(long long i{} ; i<iterations ; i++)
            {   
                mxb += 1;
                mxb -= 1;
                mxb *= 1;
                mxb /= 1;

                mxb += matrix2;
                mxb -= matrix2;
                mxb *= matrix2;
                mxb /= matrix2;

                mxb = matrix1 + 1;
                mxb = matrix1 - 1;
                mxb = matrix1 * 1;
                mxb = matrix1 / 1;

                mxb = matrix1 + matrix2;
                mxb = matrix1 - matrix2;
                mxb = matrix1 * matrix2;
                mxb = matrix1 / matrix2;
                std::cerr<<"\x1b[1A\x1b[2K";
                std::cerr<<timer.get_elapsed()<<'\n';
                timer.reset();
                timer.save_and_reset();
            }
        #endif



        std::cout<<"avg per iteration -> "<< timer.result_avg()<<"_ms\n";
        std::cout<<"avg per operation -> "<< timer.result_avg()/16<<"_ms\n";
        std::cout<<"press enter to continue\n"<<std::endl;
        std::getline(std::cin, s);
        
        
        std::cout<<"rolling(100) calculation on 100 cols (std)\n"<<'\n';
        #ifdef USE_CUDA
            auto gmf_slice = matrix1[sl{0, 100}].G();
            timer.clear_results();
            timer.reset();
            for(long long i{} ; i<iterations ; i++)
            {   
                gmf_slice.rolling_std(100);
                std::cerr<<"\x1b[1A\x1b[2K";
                std::cerr<<timer.get_elapsed()<<'\n';
                timer.save_and_reset();
            }
            std::cout<<"avg per iteration -> "<< timer.result_avg()<<"_ms\n";

        #else
            timer.clear_results();
            timer.reset();
            for(long long i{} ; i<iterations ; i++)
            {   
                matrix1[sl{0, 100}].rolling_std(100);
                std::cerr<<"\x1b[1A\x1b[2K";
                std::cerr<<timer.get_elapsed()<<'\n';
                timer.save_and_reset();
            }
            std::cout<<"avg per iteration -> "<< timer.result_avg()<<"_ms\n";
        #endif
    }
} // namespace mach
