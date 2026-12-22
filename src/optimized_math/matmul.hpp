#pragma once

#include "non_member_functions.hpp"
#include "micros.hpp"
#include <iostream>
#include <algorithm>


// Overload for float
namespace mach::mx{
    #ifdef __AVX__
    __attribute__((target("avx2,fma")))
    inline void matmul_avx(const float* __restrict mx1, const float* __restrict mx2, float* __restrict mx3, int rows, int cols, int ks){
        //MICRO sizes, row, col, k
        constexpr int ROW_M = 64; //keep divisible by 4, when calling ps 4x16
        constexpr int COL_M = 64; //KEEP divisible by 16
        constexpr int K_M = 64; //adjustable

        std::vector<float> mx2p(ks * cols);
        #pragma omp parallel for simd collapse(2) proc_bind(close) schedule(dynamic)
        for(int col_batch = 0; col_batch < cols; col_batch += COL_M){
            for(int k_batch = 0; k_batch < ks; k_batch += K_M){
                int col_end = std::min(COL_M+col_batch, cols);
                int local_k = std::min(K_M, ks - k_batch);
                
                for(int k = k_batch; k<k_batch+local_k; k++){
                    int pack = col_batch/16;
                    for(int col = col_batch; col<=col_end-16 ; col+=16){
                        //include vectorized section
                        __m256 MX2V00 = _mm256_loadu_ps(&mx2[k*cols + col]);
                        __m256 MX2V04 = _mm256_loadu_ps(&mx2[k*cols + col+8]);
                        _mm256_storeu_ps(&mx2p[pack*(ks*16) + k*16], MX2V00);
                        _mm256_storeu_ps(&mx2p[pack*(ks*16) + k*16 + 8], MX2V04);
                        pack++;
                    }
                }
            }
        }

        #pragma omp parallel for collapse(2) proc_bind(close) schedule(dynamic, 8)
        for(int row_batch = 0 ; row_batch<rows ; row_batch += ROW_M){
            for(int col_batch = 0 ; col_batch<cols ; col_batch += COL_M){
                int row_end = std::min(ROW_M+row_batch, rows);
                int col_end = std::min(COL_M+col_batch, cols);
                for(int k_batch = 0 ; k_batch<ks ; k_batch += K_M){
                    
                    int local_k = std::min(K_M, ks-k_batch);
                    int row = row_batch;
                    

                    for(; row <= row_end- 4 ; row += 4){
                        int col = col_batch;
                        int local_col = col/16;
                        for(; col<=col_end-16 ; col += 16){
                            mach::micros::matmul_ps_4x16(&mx1[row*ks+k_batch], &mx2p[local_col*(ks*16)+k_batch*16], &mx3[row*cols + col], cols, ks, local_k);
                            local_col++;
                        }
                        //cols remainer
                        if(col<col_end){
                            for(int r = row ; r<row+4 ; r++){
                                for(int k = k_batch ; k<k_batch+local_k ; k++){
                                    for(int c = col; c<col_end ; c++){
                                        mx3[r*cols + c] += mx1[r*ks + k] * mx2[k*cols + c];
                                    }
                                }
                            }
                        }   
                    }

                    for(int r = row ; r<row_end ; r++){
                        for(int k = k_batch ; k<k_batch+local_k ; k++){
                            for(int c = col_batch; c<col_end ; c++){
                                mx3[r*cols + c] += mx1[r*ks + k] * mx2[k*cols + c];
                            }
                        }
                    }
                }
            }
        }
    }
    __attribute__((target("avx,fma")))
    inline void matmul_avx(const double* __restrict mx1, const double* __restrict mx2, double* __restrict mx3, int rows, int cols, int ks){
        constexpr int ROW_M = 32; //keep div by 4
        constexpr int COL_M = 32; //KEEP div by 8
        constexpr int K_M = 32; //adjustable

        std::vector<double> mx2p(ks * cols);
        #pragma omp parallel for collapse(2) proc_bind(close) schedule(dynamic, 8)
        for(int col_batch = 0; col_batch < cols; col_batch += COL_M){
            for(int k_batch = 0; k_batch < ks; k_batch += K_M){
                int col_end = std::min(COL_M+col_batch, cols);
                int local_k = std::min(K_M, ks - k_batch);
                
                for(int k = k_batch; k<k_batch+local_k; k++){
                    int pack = col_batch/8;
                    for(int col = col_batch; col<=col_end-8 ; col+=8){
                        //include vectorized section
                        __m256d MX2V00 = _mm256_loadu_pd(&mx2[k*cols + col]);
                        __m256d MX2V04 = _mm256_loadu_pd(&mx2[k*cols + col+4]);
                        _mm256_storeu_pd(&mx2p[pack*(ks*8) + k*8], MX2V00);
                        _mm256_storeu_pd(&mx2p[pack*(ks*8) + k*8 + 4], MX2V04);
                        pack++;
                    }
                }
            }
        }
        
        #pragma omp parallel for collapse(2) proc_bind(close) schedule(dynamic, 8)
        for(int row_batch = 0 ; row_batch<rows ; row_batch += ROW_M){
            for(int col_batch = 0 ; col_batch<cols ; col_batch += COL_M){
                int row_end = std::min(ROW_M+row_batch, rows);
                int col_end = std::min(COL_M+col_batch, cols);
                for(int k_batch = 0 ; k_batch<ks ; k_batch += K_M){
                    int local_k = std::min(K_M, ks-k_batch);

                    int row = row_batch;
                    for(; row <= row_end- 4 ; row += 4){
                        int col = col_batch;
                        int local_col = col/8;
                        for(; col<=col_end-8 ; col += 8){
                            mach::micros::matmul_pd_4x8(&mx1[row*ks+k_batch], &mx2p[local_col*(ks*8)+k_batch*8], &mx3[row*cols + col], cols, ks, local_k);
                            local_col++;
                        }
                        //cols remainer
                        if(col<col_end){
                            for(int r = row ; r<row+4 ; r++){
                                for(int k = k_batch ; k<k_batch+local_k ; k++){
                                    for(int c = col; c<col_end ; c++){
                                        mx3[r*cols + c] += mx1[r*ks + k] * mx2[k*cols + c];
                                    }
                                }
                            }
                        }   
                    }
                    for(int r = row ; r<row_end ; r++){
                        for(int k = k_batch ; k<k_batch+local_k ; k++){
                            for(int c = col_batch; c<col_end ; c++){
                                mx3[r*cols + c] += mx1[r*ks + k] * mx2[k*cols + c];
                            }
                        }
                    }
                }
            }
        }
    }
    #endif

    //needs to be checked
    template<typename T>
    inline void matmul_scalar(const T* __restrict mx1, const T* __restrict mx2, T* __restrict mx3, int rows, int cols, int ks){
        constexpr int ROW_M = 32;
        constexpr int COL_M = 128; //KEEP divisible by 16
        constexpr int K_M = 128; //adjustable


        #pragma omp parallel for collapse(2) proc_bind(close) schedule(dynamic, 8)
        for(int row_batch = 0 ; row_batch<rows ; row_batch += ROW_M){
            for(int col_batch = 0 ; col_batch<cols ; col_batch += COL_M){
                int row_end = std::min(ROW_M+row_batch, rows);
                int col_end = std::min(COL_M+col_batch, cols);
                for(int k_batch = 0 ; k_batch<ks ; k_batch += K_M){
                    
                    int k_end = std::min(K_M + k_batch, ks);
                    //hot loops
                    for(int r = row_batch ; r<row_end ; r++){
                        for(int k = k_batch ; k<k_end ; k++){
                            const auto val = mx1[r*ks + k];
                            std::transform(&mx3[r*cols+col_batch]
                                            , &mx3[r*cols + col_end]
                                            , &mx2[k*cols+col_batch]
                                            , &mx3[r*cols+col_batch]
                                            , [val](T x, T y){return x+ y * val;});
                        }
                    }
                }
            }
        }
    }

    template<typename T>
    inline void matmul(const Matrix<T>& mx1, const Matrix<T>& mx2, Matrix<T>& mx3){
        auto rows1 = mx1.get_rows();
        auto cols1 = mx1.get_cols();
        auto rows2 = mx2.get_rows();
        auto cols2 = mx2.get_cols();

        throw_if::not_matmul(mx1, mx2, "matmul cpu");
        if(mx3.get_rows() != rows1 || mx3.get_cols() != cols2){
            throw std::invalid_argument("matmul cpu, mx1.rows / mx2.cols != mx3.dims");
        }
        /**
         * compile with avx / march=native
        */
        #ifdef __AVX__
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>){
                matmul_avx(mx1.begin(), mx2.begin(), mx3.begin(), rows1, cols2, rows2);
                return;
            }
        #endif
        matmul_scalar(mx1.begin(), mx2.begin(), mx3.begin(), rows1, cols2, rows2);
        return;
    }
    template<typename T>
    inline Matrix<T> matmul(const Matrix<T>& mx1, const Matrix<T>& mx2){
        Matrix<T> mx3{mx1.get_rows(), mx2.get_cols(), 0};
        matmul(mx1, mx2, mx3);
        return mx3;
    }


}//namespace



