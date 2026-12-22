#pragma once

#include "non_member_functions.hpp"

namespace mach::mx
{   




    template<typename Tmx, typename T>
    Matrix<T> Matrix_base<Tmx, T>::get_transposed()const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        Matrix<T> mx_tp = *this;
        return mx_tp.transpose();
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::sort(){
        if(this->begin()){
            std::sort(this->begin(), this->end());
            return static_cast<Tmx&>(*this);
        }
        *this = this->copy().sort();
        return static_cast<Tmx&>(*this);
        
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::reverse_rows(){
        auto rows = this->get_rows();
        auto copy_mx = this->copy();

        #pragma omp parallel for
        for(long long row = 0 ; row < rows ; row++){
            this->rows_at(row) = copy_mx.rows_at(-row-1);
        }
        return static_cast<Tmx&>(*this);
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::reverse_cols(){
        auto cols = this->get_cols();
        auto copy_mx = this->copy();

        #pragma omp parallel for
        for(long long col = 0 ; col < cols ; col++){
            this->cols_at(col) = copy_mx.cols_at(-col-1);
        }
        return static_cast<Tmx&>(*this);
    }

    template<typename Tmx, typename T>
    Matrix<T> Matrix_base<Tmx, T>::flat_mx()const{
        Matrix<T> flat_mx{*this};
        return flat_mx.flatten();
    }

    template<typename Tmx, typename T>
    template<typename R>
    Matrix<T> Matrix_base<Tmx, T>::new_from_cols(std::initializer_list<R> indexes)const{
        Matrix<T> mx{this->get_rows(), static_cast<long long>(indexes.size())};
        long long mx_i{0};
        for(auto i : indexes){
            mx.cols_at(mx_i++) = this->cols_at(static_cast<long long>(i));
        }
        return mx;
    }
    template<typename Tmx, typename T>
    template<typename R>
    Matrix<T> Matrix_base<Tmx, T>::new_from_rows(std::initializer_list<R> indexes)const{
        Matrix<T> mx{static_cast<long long>(indexes.size()), this->get_cols()};
        long long mx_i{0};
        for(auto i : indexes){
            mx.rows_at(mx_i++) = this->rows_at(static_cast<long long>(i));
        }
        return mx;
    }

    template<typename Tmx, typename T>
    template<typename R>
    Mask_view<T> Matrix_base<Tmx, T>::ref_rows(std::initializer_list<R> indexes){
        auto new_rows = indexes.size();
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        Matrix<bool> mask{rows, cols, false};
        for(auto i : indexes){
            mask.rows_at(i) = true;
        }
        auto ref = this->operator[](mask);
        ref.cols = cols;
        ref.rows = new_rows;
        return ref;
    }

    template<typename Tmx, typename T>
    template<typename R>
    Mask_view<T> Matrix_base<Tmx, T>::ref_cols(std::initializer_list<R> indexes){
        auto new_cols = indexes.size();
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        Matrix<bool> mask{rows, cols, false};
        for(auto i : indexes){
            mask.cols_at(i) = true;
        }
        auto ref = this->operator[](mask);
        ref.cols = new_cols;
        ref.rows = rows;
        return ref;
    }
    //SHIFT
    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::shift_rows(long long offset){
        auto& mx = *this;
        auto rows = this->get_rows();
        auto start = (offset<0)? 0 : offset;
        auto end = (offset<0) ? rows+offset : rows;
        mx.rows_at(start-offset, end-offset) = mx.rows_at(start, end).copy();

        start = (offset<0) ? 0 : rows-offset;
        end = (offset<0) ? -offset : rows;
        mx.rows_at(start, end) = std::numeric_limits<T>::quiet_NaN();        
        return static_cast<Tmx&>(*this);
    }

    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::shift_cols(long long offset){
        auto& mx = *this;
        auto cols = this->get_cols();
        auto start = (offset>0)? 0 : -offset;
        auto end = (offset>0) ? cols-offset : cols;
        mx.cols_at(start+offset, end+offset) = mx.cols_at(start, end).copy();
        start = (offset>0) ? 0 : cols+offset;
        end = (offset>0) ? offset : cols;

        mx.cols_at(start, end) = std::numeric_limits<T>::quiet_NaN();        
        return static_cast<Tmx&>(*this);
    }
}
