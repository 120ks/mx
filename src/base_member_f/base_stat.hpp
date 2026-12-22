#pragma once

#include "non_member_functions.hpp"
#include <cmath>

namespace mach::mx
{   
    template<typename T>
    using common_t = std::common_type_t<T, float>;
    //basic sum/mean/median/avg/std statistics

    template<typename Tmx, typename T>
    T Matrix_base<Tmx, T>::sum()const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        const Matrix_base<Tmx, T>& mx = *this;
        T sum_val{};
        for(long long row{} ; row < rows; row++){
            for(long long col{} ; col < cols ; col++){
                auto val = mx(row, col);
                if(std::isnan(val)){ //not corrupted sum
                    continue;
                }
                sum_val += val;
            }
        }
        return sum_val;
    }

    template<typename Tmx, typename T>
    Matrix<T> Matrix_base<Tmx, T>::row_sum()const{
        auto f = [](const auto& mx){
            return mx.sum();
        };
        return row_scalar_operation<T>(f);
    }

    template<typename Tmx, typename T>
    Matrix<T> Matrix_base<Tmx, T>::col_sum()const{
        auto f = [](const auto& mx){
            return mx.sum();
        };
        return col_scalar_operation<T>(f);
    }

    template<typename Tmx, typename T>
    template<typename R>
    R Matrix_base<Tmx, T>::mean()const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        return this->sum() / static_cast<R>(rows*cols);
    }
    template<typename Tmx, typename T>
    template<typename R>
    Matrix<R> Matrix_base<Tmx, T>::row_mean()const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        Matrix<R> means = this->row_sum();
        return means /= cols;
    }
    template<typename Tmx, typename T>
    template<typename R>
    Matrix<R> Matrix_base<Tmx, T>::col_mean()const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        Matrix<R> means = this->col_sum();
        return means /= rows;
    }

    template<typename Tmx, typename T>
    T Matrix_base<Tmx, T>::median()const{
        Matrix<T> flat_arr = this->flat_mx();
        flat_arr.sort();
        flat_arr.drop_nan_cols();
        if(flat_arr.get_cols() == 0){
            return std::numeric_limits<T>::quiet_NaN();
        }
        return flat_arr(0, flat_arr.get_cols()/2);
    }

    template<typename Tmx, typename T>
    T Matrix_base<Tmx, T>::median_pre_sorted()const{
        if(this->get_cols() == 0){
            return std::numeric_limits<T>::quiet_NaN();
        }
        return this->operator()(0, this->get_cols()/2);
    }

    template<typename Tmx, typename T>
    Matrix<T> Matrix_base<Tmx, T>::row_median()const{
        auto f = [](const auto& mx){
            return mx.median();
        };
        return row_scalar_operation<T>(f);
    }
    template<typename Tmx, typename T>
    Matrix<T> Matrix_base<Tmx, T>::col_median()const{
        auto f = [](const auto& mx){
            return mx.median();
        };
        return col_scalar_operation<T>(f);
    }

    template<typename Tmx, typename T>
    template <typename R>
    R Matrix_base<Tmx, T>::var(R degree)const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        auto mean = this->mean();

        Matrix<R> variance{*this - mean};
        variance.power(2);
        return variance.sum() / (rows*cols - degree);
    }

    template<typename Tmx, typename T>
    template <typename R>
    Matrix<R> Matrix_base<Tmx, T>::row_var(R degree)const{
        return {(*this - this->row_mean()).power(2).row_sum() 
                / (this->get_cols()-degree)};
    }

    template<typename Tmx, typename T>
    template <typename R>
    Matrix<R> Matrix_base<Tmx, T>::col_var(R degree)const{
        return {(*this - this->col_mean()).power(2).col_sum() 
                / (this->get_rows()-degree)};
    }

    template<typename Tmx, typename T>
    template <typename R>
    R Matrix_base<Tmx, T>::std(R degree)const{
        return std::sqrt(this->var(degree));
    }

    template<typename Tmx, typename T>
    template <typename R>
    Matrix<R> Matrix_base<Tmx, T>::row_std(R degree)const{
        Matrix<R> sds {this->row_var(degree)};
        sds.root(2);
        return sds;
    }

    template<typename Tmx, typename T>
    template <typename R>
    Matrix<R> Matrix_base<Tmx, T>::col_std(R degree)const{
        Matrix<R> sds {this->col_var(degree)};
        sds.root(2);
        return sds;
    }
}
