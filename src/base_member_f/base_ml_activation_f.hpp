#pragma once
#include "non_member_functions.hpp"


//this sections contains base ml activation functions

namespace mach::mx
{
    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::relu(double multiplier){
        ((*this) < 0) *= multiplier; 
        return static_cast<Tmx&>(*this);
    }
    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::sigmoid(){
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        Matrix<T> emx {rows, cols, mach::mx::E};
        this->negative();
        emx.power(*this);
        emx += 1;
        *this = 1;
        *this /= emx;
        return static_cast<Tmx&>(*this);
    }
    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::gelu(){
        auto copymx = this->copy();
        auto val = std::sqrt(2.0 / mach::mx::PI);
        this->power(3);
        *this *= 0.044715;
        *this += copymx;
        *this *= val;
        this->tanh();
        *this +=1;
        *this *= copymx;
        *this *= 0.5;
        return static_cast<Tmx&>(*this);
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::silu(){
        auto copymx = this->copy();
        this->sigmoid();
        this *= copymx;
        return static_cast<Tmx&>(*this);
    }
    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::elu(double alpha){
        auto mask_v = this->M() <0;
        Matrix<T> emx{mask_v.get_rows(), mask_v.get_cols(), mach::mx::E};
        emx.power(mask_v);
        mask_v = emx;
        mask_v  -= 1;
        if(alpha != 1.0){
            mask_v *= alpha;
        }
        return static_cast<Tmx&>(*this);
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::softmax(){
        Matrix<T> emx{this->get_rows() * this->get_cols(), mach::mx::E};
        *this -= this->max();
        emx.power(*this);
        emx /= emx.sum();
        *this = std::move(emx);
        return static_cast<Tmx&>(*this);
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::log_softmax(){
        Matrix<T> emx{this->get_rows() * this->get_cols(), mach::mx::E};
        *this -= this->max();
        emx.power(*this);
        *this -= std::log(emx.sum());
        return static_cast<Tmx&>(*this);
    }
} // namespace mach::mx

void 