#pragma once

#include "base_dynamic.hpp" //has non_member_f


/**
 * //focused on locating elements and returning them as (usually) references or ref matrices (mask_views)
 * LEVEL 6 functions
 */

namespace mach::mx
{   
    template<typename Tmx, typename T>
    template<typename R>
    const T& Matrix_base<Tmx, T>::closest(const R value)const{
        throw_if::empty(*this, "closest");
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        const Matrix_base<Tmx, T>& mx = *this;
        const auto* closest = &mx(0,0);
        auto distance = std::abs(*closest - value);
        for(long long row{} ; row < rows; row++){
            for(long long col{} ; col < cols ; col++){
                if((std::abs(mx(row, col) - value) < distance) || std::isnan(*closest)){
                    closest = &mx(row, col);
                    distance = std::abs(*closest - value);
                }
            }
        }
        return *closest;
    }

    template<typename Tmx, typename T>
    template<typename R>
    T& Matrix_base<Tmx, T>::closest(const R value){
        return const_cast<T&>(std::as_const(*this).closest(value));
    }

    template<typename Tmx, typename T>
    template<typename R>
    const Mask_view<T> Matrix_base<Tmx, T>::row_closest(const R value)const{
        auto f = [](const auto& mx, const R value){
            return mx.closest(value);
        };
        return this->row_ref_operation(f, value);
    }

    template<typename Tmx, typename T>
    template<typename R>
    const Mask_view<T> Matrix_base<Tmx, T>::col_closest(const R value)const{
        auto f = [](const auto& mx, const R value){
            return mx.closest(value);
        };
        return this->col_ref_operation(f, value);
    }

    template<typename Tmx, typename T>
    template<typename R>
    Mask_view<T> Matrix_base<Tmx, T>::row_closest(const R value){
        return std::as_const(*this).row_closest();
    }

    template<typename Tmx, typename T>
    template<typename R>
    Mask_view<T> Matrix_base<Tmx, T>::col_closest(const R value){
        return std::as_const(*this).col_closest();
    }

    //MIN AND MAX
    template<typename Tmx, typename T>
    const T& Matrix_base<Tmx, T>::min()const{
        throw_if::empty(*this);
        const Matrix_base<Tmx, T>& mx = *this;
        const T* min_val = &mx(0, 0);
        auto rows = this->get_rows();
        auto cols = this->get_cols();

        for(long long row{} ; row < rows; row++){
            for(long long col{} ; col < cols ; col++){
                if( (mx(row, col) < *min_val) || std::isnan(*min_val)){
                    min_val = &mx(row, col);
                }
            }
        }
        return *min_val;
    }

    template<typename Tmx, typename T>
    const T& Matrix_base<Tmx, T>::max()const{
        throw_if::empty(*this);
        const Matrix_base<Tmx, T>& mx = *this;
        const T* max_val = &mx(0, 0);
        auto rows = this->get_rows();
        auto cols = this->get_cols();

        for(long long row{} ; row < rows; row++){
            for(long long col{} ; col < cols ; col++){
                if( (mx(row, col) > *max_val) || std::isnan(*max_val)){
                    max_val = &mx(row, col);
                }
            }
        }
        return *max_val;
    }
    template<typename Tmx, typename T>
    const Mask_view<T> Matrix_base<Tmx, T>::row_min()const{
        auto f = [](const auto& mx){
            return &mx.min();
        };
        return this->row_ref_operation(f);
    }
    template<typename Tmx, typename T>
    const Mask_view<T> Matrix_base<Tmx, T>::row_max()const{
        auto f = [](const auto& mx){
            return &mx.max();
        };
        return this->row_ref_operation(f);
    }

    template<typename Tmx, typename T>
    const Mask_view<T> Matrix_base<Tmx, T>::col_min()const{
        auto f = [](const auto& mx){
            return &mx.min();
        };
        return this->col_ref_operation(f);
    }

    template<typename Tmx, typename T>
    const Mask_view<T> Matrix_base<Tmx, T>::col_max()const{
        auto f = [](const auto& mx){
            return &mx.max();
        };
        return this->col_ref_operation(f);
    }

    template<typename Tmx, typename T>
    T& Matrix_base<Tmx, T>::min(){
        return const_cast<T&>(std::as_const(*this).min());
    }
    template<typename Tmx, typename T>
    T& Matrix_base<Tmx, T>::max(){
        return const_cast<T&>(std::as_const(*this).max());
    }
    template<typename Tmx, typename T>
    Mask_view<T> Matrix_base<Tmx, T>::row_min(){
        return std::as_const(*this).row_min();
    }
    template<typename Tmx, typename T>
    Mask_view<T> Matrix_base<Tmx, T>::row_max(){
        return std::as_const(*this).row_max();
    }

    template<typename Tmx, typename T>
    Mask_view<T> Matrix_base<Tmx, T>::col_min(){
        return std::as_const(*this).col_min();
    }

    template<typename Tmx, typename T>
    Mask_view<T> Matrix_base<Tmx, T>::col_max(){
        return std::as_const(*this).col_max();
    }

    template<typename Tmx, typename T>
    template<typename R>
    std::pair<long long, long long> Matrix_base<Tmx, T>::find_index(const R value)const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        const auto& mx  = *this;
        for(long long row = 0 ; row < rows; row++){
            for(long long col = 0 ; col < cols ; col++){
                if(mx(row, col) == value){
                    return {row, col};
                }
            }
        }
        return {rows, cols};
    }
    template<typename Tmx, typename T>
    inline std::pair<long long, long long> Matrix_base<Tmx, T>::argmax_index()const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        const auto& mx  = *this;
        //TODO: make a check for empty mx
        T value = mx(0, 0);
        std::pair<long long, long long> idx(0,0);
        for(long long row = 0 ; row < rows; row++){
            for(long long col = 0 ; col < cols ; col++){
                if(mx(row, col) > value || std::isnan(value)){
                    value = mx(row, col);
                    idx.first = row;
                    idx.second = col;
                }
            }
        }
        return idx;
    }
    template<typename Tmx, typename T>
    inline std::pair<long long, long long> Matrix_base<Tmx, T>::argmin_index()const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        const auto& mx  = *this;
        //TODO: make a check for empty mx
        T value = mx(0, 0);
        std::pair<long long, long long> idx(0,0);
        for(long long row = 0 ; row < rows; row++){
            for(long long col = 0 ; col < cols ; col++){
                if(mx(row, col) < value || std::isnan(value)){
                    value = mx(row, col);
                    idx.first = row;
                    idx.second = col;
                }
            }
        }
        return idx;
    }
}
