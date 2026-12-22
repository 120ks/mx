#pragma once
#include "non_member_functions.hpp"



/**
 * dynamic calculations
 * using apply, delegate iterations here
 * these functions must only use core functions under level 2 (derivation members) to avoid circular dependency
 * LEVEL 3 functions
 */
namespace mach::mx{

        template<typename Tmx, typename T>
        template<typename R, typename Function, typename ...Args>
        Matrix<R> Matrix_base<Tmx, T>::row_scalar_operation(Function function, Args ...arguments)const{
            auto rows = this->get_rows();
            auto cols = this->get_cols();
            Matrix<R> product{rows, 1, 0};

            #pragma omp parallel for schedule(dynamic, 8)
            for(long long row = 0; row < rows; row++){
                product(row, 0) = function(this->rows_at(row), std::forward<Args>(arguments)...);
            }
            return product;
        }
        template<typename Tmx, typename T>
        template<typename R, typename Function, typename ...Args>
        Matrix<R> Matrix_base<Tmx, T>::col_scalar_operation(Function function, Args ...arguments)const{
            auto rows = this->get_rows();
            auto cols = this->get_cols();

            Matrix<R> product{1, cols, 0};
            #pragma omp parallel for schedule(dynamic, 8)
            for(long long col = 0; col < cols; col++){
                product(0, col) = function(this->cols_at(col), std::forward<Args>(arguments)...);
            }
            return product;
        }

        template<typename Tmx, typename T>
        template<typename Function, typename ...Args>
        Tmx& Matrix_base<Tmx, T>::row_direct_operation(Function function, Args ...arguments){
            auto rows = this->get_rows();
            auto cols = this->get_cols();

            #pragma omp parallel for schedule(dynamic, 8)
            for(long long row = 0; row < rows; row++){
                function(this->rows_at(row), std::forward<Args>(arguments)...);
            }
            return static_cast<Tmx&>(*this);
        }

        template<typename Tmx, typename T>
        template<typename Function, typename ...Args>
        Tmx& Matrix_base<Tmx, T>::col_direct_operation(Function function, Args ...arguments){
            auto rows = this->get_rows();
            auto cols = this->get_cols();

            #pragma omp parallel for schedule(dynamic, 8)
            for(long long col = 0; col < cols; col++){
                function(this->cols_at(col), std::forward<Args>(arguments)...);
            }
            return static_cast<Tmx&>(*this);
        }

        template<typename Tmx, typename T>
        template<typename Function, typename ...Args>
        const Mask_view<T> Matrix_base<Tmx, T>::row_ref_operation(Function function, Args ...arguments)const{
            auto rows = this->get_rows();
            auto cols = this->get_cols();

            const auto ptr_arr = make_ptr_arr(this->cols_at(0));
            Mask_view<T> ref_mx{ptr_arr};
            ref_mx.rows = rows;
            ref_mx.cols = 1;

            #pragma omp parallel for schedule(dynamic, 8)
            for(long long row = 0; row<rows; row++){
                ref_mx.get_ptr_at(row, 0) = const_cast<T*>(function(this->rows_at(row), std::forward<Args>(arguments)...));
            }
            return ref_mx;
        }

        template<typename Tmx, typename T>
        template<typename Function, typename ...Args>
        const Mask_view<T> Matrix_base<Tmx, T>::col_ref_operation(Function function, Args ...arguments)const{
            auto rows = this->get_rows();
            auto cols = this->get_cols();

            auto ptr_arr = make_ptr_arr(this->rows_at(0));
            Mask_view<T> ref_mx{ptr_arr};
            ref_mx.rows = 1;
            ref_mx.cols = cols;

            #pragma omp parallel for schedule(dynamic, 8)
            for(long long col = 0; col<cols; col++){
                ref_mx.get_ptr_at(0, col) = const_cast<T*>(function(this->cols_at(col), std::forward<Args>(arguments)...));
            }
            return ref_mx;
        }
        
        template<typename Tmx, typename T>
        template<typename Function, typename ...Args>
        Mask_view<T> Matrix_base<Tmx, T>::row_ref_operation(Function function, Args ...arguments){
            return std::as_const(*this).row_ref_operation(function, std::forward<Args>(arguments)...);
        }

        template<typename Tmx, typename T>
        template<typename Function, typename ...Args>
        Mask_view<T> Matrix_base<Tmx, T>::col_ref_operation(Function function, Args ...arguments){
            return std::as_const(*this).col_ref_operation(function, std::forward<Args>(arguments)...);
        }
}//namespace 
