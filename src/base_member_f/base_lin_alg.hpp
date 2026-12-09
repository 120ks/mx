#pragma once

#include "non_member_functions.hpp"
#include "matmul.hpp" //matmul (impelemtations) included trough this header
#include <iostream>
#include "mach_gpu.hpp"

namespace mach
{      

    template<typename Tmx, typename T>
    template<typename R>
    requires (std::is_same_v<Tmx, Matrix<T>> && (std::is_same_v<R, float> || std::is_same_v<R, double>))
    Matrix<T> Matrix_base<Tmx, T>::matmul(const Matrix<T>& matrix2)const{

        #ifdef USE_CUDA 
            const Matrix<T>& mx = static_cast<const Matrix<T>&>(*this);
            return mx.G().matmul(matrix2.G());
        #else
            Matrix<T> matrix3{rows_1, cols_2, 0};
            const auto* base1 = this->begin();
            const auto* base2 = matrix2.begin();
            auto* base3 = matrix3.begin();
            
            // avx safe 
            #ifdef __AVX__
                mach::matmul_avx(base1, base2, base3, ks, rows_1, cols_2);
            #else
                // huom: jos tämä on aktiivinen ylemmän sijaan, tarkista kääntäjän liput (esim. -mavx)
                mach::matmul_scalar(base1, base2, base3, ks, rows_1, cols_2); 
            #endif

            return matrix3;
        #endif
    }
    
    template<typename Tmx, typename T>
    template<typename Rmx, typename R>
    Matrix<float> Matrix_base<Tmx, T>::matmul(const Matrix_base<Rmx, R>& mxb2)const{
        Matrix<float> mx1{*this}; //defaults to float
        Matrix<float> mx2{mxb2};
        return mx1.matmul(mx2);
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    U Matrix_base<Tmx, T>::dot(const Matrix_base<Rmx, R>& mxb2)const{
        return ((*this) * mxb2).sum();
    }

    template<typename Tmx, typename T>
    template<typename U>
    U Matrix_base<Tmx, T>::manhattan()const{
        return this->copy().abs().sum();
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    U Matrix_base<Tmx, T>::manhattan(const Matrix_base<Rmx, R>& mxb2)const{
        return ((*this) - mxb2).abs().sum();
    }

    template<typename Tmx, typename T>
    template<typename U>
    U Matrix_base<Tmx, T>::euclidean()const{
        return std::sqrt(this->copy().power(2).sum());
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    U Matrix_base<Tmx, T>::euclidean(const Matrix_base<Rmx, R>& mxb2)const{
        return std::sqrt(((*this) - mxb2).power(2).sum());
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    U Matrix_base<Tmx, T>::cosine_sim(const Matrix_base<Rmx, R>&mxb2)const{
        this->dot(*mxb2) / (this->euclidean() * mxb2.euclidean());
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    U Matrix_base<Tmx, T>::cosine_dist(const Matrix_base<Rmx, R>&)const{
        return 1.0 - this->cosine_sim();
    }
}
