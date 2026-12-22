#pragma once
#include "non_member_functions.hpp"

namespace mach::mx
{   
    Tmx& forward_fill();
    Tmx& backward_fill();

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::pct_change(long long periods){

        mx_copy= this->copy();
        mx_copy->shift_rows(-periods);
        this-= mx_copy;
        *this /= mx_copy;
        return static_cast<Tmx&>(*this);
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::log_returns(long long periods){

        mx_copy= this->copy();
        mx_copy->shift_rows(-periods);
        *this /= mx_copy;
        this->log();
        return static_cast<Tmx&>(*this);
    }
    
}