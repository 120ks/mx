#pragma once
#include "non_member_functions.hpp"

namespace mach::mx
{   
    template<typename Tmx, typename T>
    template<typename R>
    requires std::is_same_v<R, bool>
    Matrix<bool> Matrix_base<Tmx, T>::row_mask(logical logic)const{
        if(logic == logical::AND){
            return this->copy_as<int>().row_sum() == this->get_cols();
        }
        return this->copy_as<int>().row_sum()>0;
    }

    template<typename Tmx, typename T>
    template<typename R>
    requires std::is_same_v<R, bool>
    Matrix<bool> Matrix_base<Tmx, T>::col_mask(logical logic)const{
        if(logic == logical::AND){
            return this->copy_as<int>().col_sum() == this->get_rows();
        }
        return this->copy_as<int>().col_sum()>0;
    }
    
    //NAN HANDLING
    template<typename Tmx, typename T>
    Matrix<bool> Matrix_base<Tmx, T>::mask_nan()const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        const Matrix_base<Tmx, T>& mx = *this;
        Matrix<bool> mask{rows, cols, false};
        for(long long row{} ; row < rows; row++){
            for(long long col{} ; col < cols ; col++){
                mask(row, col) = std::isnan(mx(row, col));
            }
        }
        return mask;
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::set_nan(const T val){
        auto& mx = *this;
        mx[this->mask_nan()] = val;
        return static_cast<Tmx&>(*this);
    }
}
