#pragma once

#include "non_member_functions.hpp"
#include "matmul.hpp" //matmul (impelemtations) included trough this header
#include <iostream>

namespace mach::mx
{  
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
