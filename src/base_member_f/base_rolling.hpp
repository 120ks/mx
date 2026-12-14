#pragma once
#include "non_member_functions.hpp"

//OPTIMIZE: add custom rolling functions to var, std, (median)
namespace mach
{       
template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_mean(long long trail){
    long long row = (trail<0) ? 0 : trail;
    auto start = 0;
    auto end = start + std::abs(trail)+1;
    bool first_iter = true;
    Matrix<T> rolling_sum = this->rows_at(0); //placeholder

    auto f = [this, &row, &start, &end, &first_iter, &rolling_sum](const auto& mx){
        if(first_iter){
            first_iter = false;
            rolling_sum = mx.col_sum();
        }
        else{
            rolling_sum += this->rows_at(end);
            rolling_sum -= this->rows_at(start);
            start++;
            end++;
            row++;
        }
        return rolling_sum / mx.get_rows();
    };  

    return apply_rolling(trail, false, f);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_sum(long long trail){
    
    long long row = (trail<0) ? 0 : trail;
    auto start = 0;
    auto end = start + std::abs(trail)+1;
    bool first_iter = true;
    Matrix<T> rolling_sum = this->rows_at(0); //placeholder

    auto f = [this, &row, &start, &end, &first_iter, &rolling_sum](const auto& mx){
        if(first_iter){
            first_iter = false;
            rolling_sum = mx.col_sum();
            return rolling_sum;
        }
        //notes, end is exclusive in range, so doing just end() -> next row
        rolling_sum += this->rows_at(end);
        rolling_sum -= this->rows_at(start);
        start++;
        end++;
        row++;
        return rolling_sum();
    };  
    //false, no data races
    return apply_rolling(trail, false, f);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_std(long long trail, double degree){
    auto f = [](const auto& mx, float degree){
        return mx.col_std(degree);
    };
    return apply_rolling(trail, true, f, degree);
}

template<typename Tmx, typename T>
Tmx& Matrix_base<Tmx, T>::rolling_var(long long trail, double degree){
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


//TODO: Add trail to be so that 2 is current and other and not current and two others
//TODO: make this so that it uses cols for calculating / ad col version
template<typename Tmx, typename T>
template<typename Function, typename ...Args>
Tmx& Matrix_base<Tmx, T>::apply_rolling(long long trail, bool use_openmp, Function function, Args... arguments){
    constexpr long long block = 32;

    auto rows = this->get_rows();
    auto cols = this->get_cols();
    auto copy_mx = this->copy();

    long long row_start = (trail<0) ? 0 : trail;
    long long row_end = (trail<0) ? rows+trail : rows;
    
    #pragma omp parallel for schedule(dynamic) if(use_openmp)
    for(long long row = row_start ; row < row_end ; row+=block){
        auto local_end = std::min(row+block, rows);
        for(long long r = row; r<local_end; r++){
            auto start = r-row_start;
            auto end = start + std::abs(trail)+1;
            this->rows_at(r) = function(copy_mx.rows_at(start, end), std::forward<Args>(arguments)...);
        }
    }

    auto nan_start = (trail<0) ? rows+trail : 0;
    auto nan_end = (trail<0) ? rows : trail;
    this->rows_at(nan_start, nan_end) = std::numeric_limits<T>::quiet_NaN();
    return static_cast<Tmx&>(*this);
}

template<typename Tmx, typename T>
template<typename Function, typename ...Args>
Tmx& Matrix_base<Tmx, T>::apply_rolling_echo(long long trail, bool use_openmp, Function function, Args... arguments){
    constexpr long long block = 32;

    auto rows = this->get_rows();
    auto cols = this->get_cols();
    auto copy_mx = this->copy();

    long long row_start = (trail<0) ? 0 : trail;
    long long row_end = (trail<0) ? rows+trail : rows;
    
    #pragma omp parallel for schedule(dynamic) if(use_openmp)
    for(long long row = row_start ; row < row_end ; row+=block){
        auto local_end = std::min(row+block, rows);
        for(long long r = row; r<local_end; r++){
            auto start = r-row_start;
            auto end = start + std::abs(trail)+1;
            
            this->rows_at(r) = function(copy_mx.rows_at(start, end), r, (r == row), std::forward<Args>(arguments)...); //returns true if r == row (first iter)
        }
    }

    auto nan_start = (trail<0) ? rows+trail : 0;
    auto nan_end = (trail<0) ? rows : trail;
    this->rows_at(nan_start, nan_end) = std::numeric_limits<T>::quiet_NaN();
    return static_cast<Tmx&>(*this);
}
}



