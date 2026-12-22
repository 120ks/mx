#pragma once
#include "non_member_functions.hpp"

//OPTIMIZE: add custom rolling functions to var, std, (median)
namespace mach::mx
{       
template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_mean(long long trail){
    return this->rolling_sum(trail) /= (trail+1);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_sum(long long trail){
    
    long long row = trail;
    auto start = 0;
    auto end = trail + 1;
    bool first_iter = true;
    Matrix<T> roll_sum = this->rows_at(0); //placeholder

    auto f = [this, &row, &start, &end, &first_iter, &roll_sum](const auto& mx){
        if(first_iter){
            first_iter = false;
            roll_sum = mx.col_sum();
            return roll_sum;
        }
        //notes, end is exclusive in range, so doing just end() -> next row
        roll_sum += mx.rows_at(end);
        roll_sum -= mx.rows_at(start);
        start++;
        end++;
        row++;
        return roll_sum;
    };  
    //false, no data races
    return apply_rolling(trail, false, f);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_std(long long trail, double degree){
    this->rolling_var(trail, degree);
    this->root(2);
    return static_cast<Tmx&>(*this);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_var(long long trail, double degree){
    //OPTIMIZE: make this with running squares
    auto f = [](const auto& mx, float degree){
        return mx.col_var(degree);
    };
    return apply_rolling(trail, true, f, degree);;
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_median(long long trail){
    auto f = [](const auto& mx){
        return mx.col_median();
    };
    return apply_rolling(trail, true, f);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_min(long long trail){
    auto f = [](const auto& mx){
        return mx.col_min();
    };
    return apply_rolling(trail, true, f);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_max(long long trail){
    auto f = [](const auto& mx){
        return mx.col_max();
    };
    return apply_rolling(trail, true, f);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_norm(long long trail, double degree){
    auto f = [](const auto& mx){
        return mx.col_norm();
    };
    return apply_rolling(trail, true, f);
}


template<typename Tmx, typename T>
template<typename Function, typename ...Args>
Tmx& Matrix_base<Tmx, T>::apply_rolling(long long trail, bool use_openmp, Function function, Args... arguments){
    constexpr long long block = 32;

    auto rows = this->get_rows();
    auto cols = this->get_cols();
    auto copy_mx = this->copy();
    
    #pragma omp parallel for schedule(dynamic) if(use_openmp)
    for(long long row = trail ; row < rows ; row+=block){
        auto local_end = std::min(row+block, rows);
        for(long long r = row; r<local_end; r++){
            auto start = r-trail;
            auto end = r+1;
            this->rows_at(r) = function(copy_mx.rows_at(start, end), std::forward<Args>(arguments)...);
        }
    }
    this->rows_at(0, trail) = std::numeric_limits<T>::quiet_NaN();
    return static_cast<Tmx&>(*this);
}
}



