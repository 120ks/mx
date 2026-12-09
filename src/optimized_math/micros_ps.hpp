#pragma once
#include <immintrin.h>



namespace mach::micro::prec1{

//FLOATING 4X16 //no packing //might remove (or save to storage)
    //packed operations
    __attribute__((target("avx2,fma")))
    inline void matmul_ps_4x16(const float* __restrict MX1, const float* __restrict MX2, float* __restrict MX3, int cols, int global_ks, int local_ks){
    //MX3 result vectors R's

        __m256 MX3V00 = _mm256_loadu_ps(&MX3[0 * cols + 0]), MX3V08 = _mm256_loadu_ps(&MX3[0 * cols + 8]);
        __m256 MX3V10 = _mm256_loadu_ps(&MX3[1 * cols + 0]), MX3V18 = _mm256_loadu_ps(&MX3[1 * cols + 8]);
        __m256 MX3V20 = _mm256_loadu_ps(&MX3[2 * cols + 0]), MX3V28 = _mm256_loadu_ps(&MX3[2 * cols + 8]);
        __m256 MX3V30 = _mm256_loadu_ps(&MX3[3 * cols + 0]), MX3V38 = _mm256_loadu_ps(&MX3[3 * cols + 8]);

        for(int k{}; k<local_ks ; k++){    
            //LOAD CORRECT MX1 trough broadcast(4 different), given if k = 0, takes the first col of all rows in row_block
            //prefetch next

            __m256 MX1V00 = _mm256_set1_ps(MX1[0*global_ks + k]), MX1V10 = _mm256_set1_ps(MX1[1*global_ks + k]);
            __m256 MX1V20 = _mm256_set1_ps(MX1[2*global_ks + k]), MX1V30 = _mm256_set1_ps(MX1[3*global_ks + k]);

            //LOAD corresponding col blocks //packed so aligned in memory at every 16 steps
            __m256 MX2V00 = _mm256_loadu_ps(&MX2[k*16]);
            __m256 MX2V08 = _mm256_loadu_ps(&MX2[k*16+8]);

            MX3V00 = _mm256_fmadd_ps(MX1V00, MX2V00, MX3V00);
            MX3V08 = _mm256_fmadd_ps(MX1V00, MX2V08, MX3V08);

            MX3V10 = _mm256_fmadd_ps(MX1V10, MX2V00, MX3V10);
            MX3V18 = _mm256_fmadd_ps(MX1V10, MX2V08, MX3V18);

            MX3V20 = _mm256_fmadd_ps(MX1V20, MX2V00, MX3V20);
            MX3V28 = _mm256_fmadd_ps(MX1V20, MX2V08, MX3V28);

            MX3V30 = _mm256_fmadd_ps(MX1V30, MX2V00, MX3V30);
            MX3V38 = _mm256_fmadd_ps(MX1V30, MX2V08, MX3V38);
            
        }
        //store result back to mx3 ptrs
        _mm256_storeu_ps(&MX3[0 * cols + 0], MX3V00); _mm256_storeu_ps(&MX3[0 * cols + 8], MX3V08);
        _mm256_storeu_ps(&MX3[1 * cols + 0], MX3V10); _mm256_storeu_ps(&MX3[1 * cols + 8], MX3V18);
        _mm256_storeu_ps(&MX3[2 * cols + 0], MX3V20); _mm256_storeu_ps(&MX3[2 * cols + 8], MX3V28);
        _mm256_storeu_ps(&MX3[3 * cols + 0], MX3V30); _mm256_storeu_ps(&MX3[3 * cols + 8], MX3V38);
    }


    //BROADCASTS
    __attribute__((target("avx2,fma")))
    inline void broadcast_ps_1x32(float* __restrict MX1, const float* __restrict MX2, int block, const operation op){
        int b = 0;

        for(; b<=block-32; b+=32){
            //MX1
            __m256 MX1V00 = _mm256_loadu_ps(&MX1[b]);
            __m256 MX1V08 = _mm256_loadu_ps(&MX1[b+8]);
            __m256 MX1V16 = _mm256_loadu_ps(&MX1[b+16]);
            __m256 MX1V24 = _mm256_loadu_ps(&MX1[b+24]);
            //MX2
            const __m256 MX2V00 = _mm256_loadu_ps(&MX2[b]);
            const __m256 MX2V08 = _mm256_loadu_ps(&MX2[b+8]);
            const __m256 MX2V16 = _mm256_loadu_ps(&MX2[b+16]);
            const __m256 MX2V24 = _mm256_loadu_ps(&MX2[b+24]);

            __m256 R00, R08;
            __m256 R16, R24;

            if(op == operation::multiply){
                R00 = _mm256_mul_ps(MX1V00, MX2V00), R08 = _mm256_mul_ps(MX1V08, MX2V08);
                R16 = _mm256_mul_ps(MX1V16, MX2V16), R24 = _mm256_mul_ps(MX1V24, MX2V24);
            }
            else if(op == operation::add){
                R00 = _mm256_add_ps(MX1V00, MX2V00), R08 = _mm256_add_ps(MX1V08, MX2V08);
                R16 = _mm256_add_ps(MX1V16, MX2V16), R24 = _mm256_add_ps(MX1V24, MX2V24);
            }
            else if(op == operation::substract){
                R00 = _mm256_sub_ps(MX1V00, MX2V00), R08 = _mm256_sub_ps(MX1V08, MX2V08);
                R16 = _mm256_sub_ps(MX1V16, MX2V16), R24 = _mm256_sub_ps(MX1V24, MX2V24);
            }
            else if(op == operation::divide){
                R00 = _mm256_div_ps(MX1V00, MX2V00), R08 = _mm256_div_ps(MX1V08, MX2V08);
                R16 = _mm256_div_ps(MX1V16, MX2V16), R24 = _mm256_div_ps(MX1V24, MX2V24);
            }
            //else operation::divide, no change
            _mm256_storeu_ps(&MX1[b], R00); _mm256_storeu_ps(&MX1[b + 8], R08);
            _mm256_storeu_ps(&MX1[b+16], R16); _mm256_storeu_ps(&MX1[b+24], R24);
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
    inline void broadcast_ps_1x32_scalar(float* __restrict MX1, const __m256 SCALAR, int block, int cols, const float val, const operation op){

        int b = 0;
        for(; b<=block-32; b+=32){//MX1
            __m256 MX1V00 = _mm256_loadu_ps(&MX1[b]);
            __m256 MX1V08 = _mm256_loadu_ps(&MX1[b+8]);
            __m256 MX1V16 = _mm256_loadu_ps(&MX1[b+16]);
            __m256 MX1V24 = _mm256_loadu_ps(&MX1[b+24]);

            __m256 R00, R08;
            __m256 R16, R24;

            if(op == operation::multiply){
                R00 = _mm256_mul_ps(MX1V00, SCALAR), R08 = _mm256_mul_ps(MX1V08, SCALAR);
                R16 = _mm256_mul_ps(MX1V16, SCALAR), R24 = _mm256_mul_ps(MX1V24, SCALAR);
            }
            else if(op == operation::add){
                R00 = _mm256_add_ps(MX1V00, SCALAR), R08 = _mm256_add_ps(MX1V08, SCALAR);
                R16 = _mm256_add_ps(MX1V16, SCALAR), R24 = _mm256_add_ps(MX1V24, SCALAR);
            }
            else if(op == operation::substract){
                R00 = _mm256_sub_ps(MX1V00, SCALAR), R08 = _mm256_sub_ps(MX1V08, SCALAR);
                R16 = _mm256_sub_ps(MX1V16, SCALAR), R24 = _mm256_sub_ps(MX1V24, SCALAR);
            }
            else if(op == operation::divide){
                R00 = _mm256_div_ps(MX1V00, SCALAR), R08 = _mm256_div_ps(MX1V08, SCALAR);
                R16 = _mm256_div_ps(MX1V16, SCALAR), R24 = _mm256_div_ps(MX1V24, SCALAR);
            }
            //else = eqaul
            _mm256_storeu_ps(&MX1[b], R00); _mm256_storeu_ps(&MX1[b + 8], R08);
            _mm256_storeu_ps(&MX1[b+16], R16); _mm256_storeu_ps(&MX1[b+24], R24);
        }
        if(op == operation::multiply){
            for(; b<block ; b++){
                MX1[0*cols + b] *= val;
            }
        }
        else if(op == operation::add){
            for(; b<block ; b++){
                MX1[0*cols + b] += val;
            }
        }
        else if(op == operation::substract){
            for(; b<block ; b++){
                MX1[0*cols + b] -= val;
            }
        }
        else if(op == operation::divide){
            for(; b<block ; b++){
                MX1[0*cols + b] /= val;
            }
        }
    }
}//micros namespace


