#pragma once
#include <immintrin.h>


namespace mach::micro::prec2
{   
    //packed operations
    __attribute__((target("avx,fma")))
    inline void matmul_pd_4x8(const double* __restrict MX1, const double* __restrict MX2, double* __restrict MX3, int cols, int global_ks, int local_ks){
    //MX3 result vectors R's

        __m256d MX3V00 = _mm256_loadu_pd(&MX3[0 * cols + 0]), MX3V04 = _mm256_loadu_pd(&MX3[0 * cols + 4]);
        __m256d MX3V10 = _mm256_loadu_pd(&MX3[1 * cols + 0]), MX3V14 = _mm256_loadu_pd(&MX3[1 * cols + 4]);
        __m256d MX3V20 = _mm256_loadu_pd(&MX3[2 * cols + 0]), MX3V24 = _mm256_loadu_pd(&MX3[2 * cols + 4]);
        __m256d MX3V30 = _mm256_loadu_pd(&MX3[3 * cols + 0]), MX3V34 = _mm256_loadu_pd(&MX3[3 * cols + 4]);

        for(int k{}; k<local_ks ; k++){    
            //LOAD CORRECT MX1 trough broadcast(4 different), given if k = 0, takes the first col of all rows in row_block
            //prefetch next

            __m256d MX1V00 = _mm256_set1_pd(MX1[0*global_ks + k]), MX1V10 = _mm256_set1_pd(MX1[1*global_ks + k]);
            __m256d MX1V20 = _mm256_set1_pd(MX1[2*global_ks + k]), MX1V30 = _mm256_set1_pd(MX1[3*global_ks + k]);

            //LOAD corresponding col blocks //packed so aligned in memory at every 16 steps
            __m256d MX2V00 = _mm256_loadu_pd(&MX2[k*8]);
            __m256d MX2V04 = _mm256_loadu_pd(&MX2[k*8+4]);

            MX3V00 = _mm256_fmadd_pd(MX1V00, MX2V00, MX3V00);
            MX3V04 = _mm256_fmadd_pd(MX1V00, MX2V04, MX3V04);

            MX3V10 = _mm256_fmadd_pd(MX1V10, MX2V00, MX3V10);
            MX3V14 = _mm256_fmadd_pd(MX1V10, MX2V04, MX3V14);

            MX3V20 = _mm256_fmadd_pd(MX1V20, MX2V00, MX3V20);
            MX3V24 = _mm256_fmadd_pd(MX1V20, MX2V04, MX3V24);

            MX3V30 = _mm256_fmadd_pd(MX1V30, MX2V00, MX3V30);
            MX3V34 = _mm256_fmadd_pd(MX1V30, MX2V04, MX3V34);
            
        }
        //store result back to mx3 ptrs
        _mm256_storeu_pd(&MX3[0 * cols + 0], MX3V00); _mm256_storeu_pd(&MX3[0 * cols + 4], MX3V04);
        _mm256_storeu_pd(&MX3[1 * cols + 0], MX3V10); _mm256_storeu_pd(&MX3[1 * cols + 4], MX3V14);
        _mm256_storeu_pd(&MX3[2 * cols + 0], MX3V20); _mm256_storeu_pd(&MX3[2 * cols + 4], MX3V24);
        _mm256_storeu_pd(&MX3[3 * cols + 0], MX3V30); _mm256_storeu_pd(&MX3[3 * cols + 4], MX3V34);
    }

    //BROADCASTS
    __attribute__((target("avx2,fma")))
    inline void broadcast_pd_1x16(double* __restrict MX1, const double* __restrict MX2, int block, const operation op){
        int b = 0;

        for(; b<=block-16; b+=16){
            //MX1
            __m256d MX1V01 = _mm256_loadu_pd(&MX1[b]);
            __m256d MX1V02 = _mm256_loadu_pd(&MX1[b+4]);
            __m256d MX1V03 = _mm256_loadu_pd(&MX1[b+8]);
            __m256d MX1V04 = _mm256_loadu_pd(&MX1[b+12]);
            //MX2
            const __m256d MX2V01 = _mm256_loadu_pd(&MX2[b]);
            const __m256d MX2V02 = _mm256_loadu_pd(&MX2[b+4]);
            const __m256d MX2V03 = _mm256_loadu_pd(&MX2[b+8]);
            const __m256d MX2V04 = _mm256_loadu_pd(&MX2[b+12]);

            __m256d R01, R02;
            __m256d R03, R04;

            if(op == operation::multiply){
                R01 = _mm256_mul_pd(MX1V01, MX2V01), R02 = _mm256_mul_pd(MX1V02, MX2V02);
                R03 = _mm256_mul_pd(MX1V03, MX2V03), R04 = _mm256_mul_pd(MX1V04, MX2V04);
            }
            else if(op == operation::add){
                R01 = _mm256_mul_pd(MX1V01, MX2V01), R02 = _mm256_mul_pd(MX1V02, MX2V02);
                R03 = _mm256_mul_pd(MX1V03, MX2V03), R04 = _mm256_mul_pd(MX1V04, MX2V04);
            }
            else if(op == operation::substract){
                R01 = _mm256_mul_pd(MX1V01, MX2V01), R02 = _mm256_mul_pd(MX1V02, MX2V02);
                R03 = _mm256_mul_pd(MX1V03, MX2V03), R04 = _mm256_mul_pd(MX1V04, MX2V04);
            }
            else if(op == operation::divide){
                R01 = _mm256_mul_pd(MX1V01, MX2V01), R02 = _mm256_mul_pd(MX1V02, MX2V02);
                R03 = _mm256_mul_pd(MX1V03, MX2V03), R04 = _mm256_mul_pd(MX1V04, MX2V04);
            }
            //else operation::divide, no change
            _mm256_storeu_pd(&MX1[b], R01); _mm256_storeu_pd(&MX1[b + 4], R02);
            _mm256_storeu_pd(&MX1[b+8], R03); _mm256_storeu_pd(&MX1[b+12], R04);
        }
        if(op == operation::multiply){
            for(; b<block ; b++){
                MX1[b] *= MX2[b];
            }
        }
        else if(op == operation::add){
            for(; b<block ; b++){
                MX1[b] += MX2[b];
            }
        }
        else if(op == operation::substract){
            for(; b<block ; b++){
                MX1[b] -= MX2[b];
            }
        }
        else if(op == operation::divide){
            for(; b<block ; b++){
                MX1[b] /= MX2[b];
            }
        }
    }

    //BROADCAST SCALAR

    __attribute__((target("avx2,fma")))
    inline void broadcast_pd_1x16_scalar(double* __restrict MX1, const __m256d SCALAR, int block, const double val, const operation op){

        int b = 0;
        for(; b<=block-16; b+=16){//MX1
            __m256d MX1V01 = _mm256_loadu_pd(&MX1[b]);
            __m256d MX1V02 = _mm256_loadu_pd(&MX1[b+4]);
            __m256d MX1V03 = _mm256_loadu_pd(&MX1[b+8]);
            __m256d MX1V04 = _mm256_loadu_pd(&MX1[b+12]);

            __m256d R01, R02;
            __m256d R03, R04;

            if(op == operation::multiply){
                R01 = _mm256_mul_pd(MX1V01, SCALAR), R02 = _mm256_mul_pd(MX1V02, SCALAR);
                R03 = _mm256_mul_pd(MX1V03, SCALAR), R04 = _mm256_mul_pd(MX1V04, SCALAR);
            }
            else if(op == operation::add){
                R01 = _mm256_add_pd(MX1V01, SCALAR), R02 = _mm256_add_pd(MX1V02, SCALAR);
                R03 = _mm256_add_pd(MX1V03, SCALAR), R04 = _mm256_add_pd(MX1V04, SCALAR);
            }
            else if(op == operation::substract){
                R01 = _mm256_sub_pd(MX1V01, SCALAR), R02 = _mm256_sub_pd(MX1V02, SCALAR);
                R03 = _mm256_sub_pd(MX1V03, SCALAR), R04 = _mm256_sub_pd(MX1V04, SCALAR);
            }
            else if(op == operation::divide){
                R01 = _mm256_div_pd(MX1V01, SCALAR), R02 = _mm256_div_pd(MX1V02, SCALAR);
                R03 = _mm256_div_pd(MX1V03, SCALAR), R04 = _mm256_div_pd(MX1V04, SCALAR);
            }
            //else = eqaul
            _mm256_storeu_pd(&MX1[b], R01); _mm256_storeu_pd(&MX1[b + 4], R02);
            _mm256_storeu_pd(&MX1[b+8], R03); _mm256_storeu_pd(&MX1[b+12], R04);
        }
        if(op == operation::multiply){
            for(; b<block ; b++){
                MX1[b] *= val;
            }
        }
        else if(op == operation::add){
            for(; b<block ; b++){
                MX1[b] += val;
            }
        }
        else if(op == operation::substract){
            for(; b<block ; b++){
                MX1[b] -= val;
            }
        }
        else if(op == operation::divide){
            for(; b<block ; b++){
                MX1[b] /= val;
            }
        }
    }
}
