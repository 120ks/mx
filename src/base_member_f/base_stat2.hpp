#pragma once

#include "non_member_functions.hpp"

namespace mach::mx
{   
    //focused on a degree more compilated statistics, covariance, correlation

    template<typename Tmx, typename T>
    template<typename U>
    U Matrix_base<Tmx, T>::auto_corr(long long lag, float degree)const{
        Matrix<T> flat_mx = this->flat_mx();
        Matrix<T> lag_mx = flat_mx.cols_at(0, -lag);
        flat_mx.A() = flat_mx.cols_at(lag, 0);  
        return lag_mx.corr(flat_mx, degree);
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    U Matrix_base<Tmx, T>::corr(const Matrix_base<Rmx, R>& mxb2, float degree)const{
        U covar = this->cov(mxb2, degree);
        return covar / (this->std(degree) * mxb2.std(degree));
    }
    
    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    Matrix<U> Matrix_base<Tmx, T>::row_corr(const Matrix_base<Rmx, R>& mxb2, float degree)const{
        auto rows = this->get_rows();
        auto rows_mxb2 = mxb2.get_rows();
        if(this->get_cols() != mxb2.get_cols()){
            throw std::runtime_error("cols must match on row_corr");
        }
        Matrix<U> cmx{rows, rows_mxb2};
        const auto& mx = *this;
        for(long long row{} ; row < rows ; row++){
            for(long long row2{} ; row2 < rows_mxb2 ; row2++){
                cmx(row, row2) = mx.rows_at(row).corr(mxb2.rows_at(row2), degree);  
            }
        }
        return cmx;
    }
    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    Matrix<U> Matrix_base<Tmx, T>::col_corr(const Matrix_base<Rmx, R>& mxb2, float degree)const{
        auto cols = this->get_cols();
        auto cols_mxb2 = mxb2.get_cols();
        if(this->get_rows() != mxb2.get_rows()){
            throw std::runtime_error("rows must match on col_corr");
        }

        Matrix<U> cmx{cols, cols_mxb2};
        const auto& mx = *this;
        for(long long col{} ; col < cols ; col++){
            for(long long col2{} ; col2 < cols_mxb2 ; col2++){
                cmx(col, col2) = mx.cols_at(col).corr(mxb2.cols_at(col2), degree);  
            }
        }
        return cmx;
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    U Matrix_base<Tmx, T>::cov(const Matrix_base<Rmx, R>& mxb2, float degree)const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        auto copy_this = this->copy();
        auto copy_other = mxb2.copy();
        throw_if::not_same_dims(*this, mxb2, "cov");
        
        copy_this -= this->mean();
        copy_other -= mxb2.mean();
        copy_this*=copy_other;
        return static_cast<U>(copy_this.sum()) / static_cast<U>((rows*cols-degree));
    }

    template<typename Tmx, typename T>
    template<typename U>
    Matrix<U> Matrix_base<Tmx, T>::cov_matrix(float degree)const{
        auto cols = this->get_cols();
        Matrix<U> cmx{cols, cols};
        const auto& mx = *this;
        for(long long col{} ; col < cols ; col++){
            for(long long col2{} ; col2 < cols ; col2++){
                cmx(col, col2) = mx.cols_at(col).cov(mx.cols_at(col2), degree);  
            }
        }
        return cmx;
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    Matrix<U> Matrix_base<Tmx, T>::row_cov(const Matrix_base<Rmx, R>&mxb2, float degree)const{ //each row = feature
        auto rows = this->get_rows();
        auto rows_mxb2 = mxb2.get_rows();
        if(this->get_cols() != mxb2.get_cols()){
            throw std::runtime_error("cols must match on row_cov");
        }

        Matrix<U> cmx{rows, rows_mxb2};
        const auto& mx = *this;
        for(long long row{} ; row < rows ; row++){
            for(long long row2{} ; row2 < rows_mxb2 ; row2++){
                cmx(row, row2) = mx.rows_at(row).cov(mxb2.rows_at(row2), degree);  
            }
        }
        return cmx;
    }

    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>
    Matrix<U> Matrix_base<Tmx, T>::col_cov(const Matrix_base<Rmx, R>&mxb2, float degree)const{
        auto cols = this->get_cols();
        auto cols_mxb2 = mxb2.get_cols();
        if(this->get_rows() != mxb2.get_rows()){
            throw std::runtime_error("rows must match on col_cov");
        }

        Matrix<U> cmx{cols, cols_mxb2};
        const auto& mx = *this;
        for(long long col{} ; col < cols ; col++){
            for(long long col2{} ; col2 < cols_mxb2 ; col2++){
                cmx(col, col2) = mx.cols_at(col).cov(mxb2.cols_at(col2), degree);  
            }
        }
        return cmx;
    }
}
