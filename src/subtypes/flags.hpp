#pragma once
#include "flag_skeletons.hpp"
#include "mask_view.hpp"
#include "gmx.hpp"
//
//MASK FLAG COMPARISON OPERATORS
//
namespace mach::mx
{


    template<typename Tmx, typename T, typename Rmx, typename R>
    mach::mx::array<T*> make_ptr_arr(Matrix_base<Tmx, T> &mxb1, const condition condition, const Matrix_base<Rmx, R> &other){
        auto rows = mxb1.get_rows();
        auto cols = mxb1.get_cols();

        mach::mx::array<T*> p_arr{};
        p_arr.reserve(rows*cols);

        auto over = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) > other(row, col)){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto under = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) < other(row, col)){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto over_or = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) >= other(row, col)){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto under_or = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) <= other(row, col)){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto is = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) == other(row, col)){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto is_not = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) != other(row, col)){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        switch(condition)
        {   
        case(condition::OVER): over(); break;
        case(condition::OVER_OR): over_or(); break;
        case(condition::UNDER): under(); break;
        case(condition::UNDER_OR): under_or(); break;
        case(condition::IS) : is(); break;
        case(condition::IS_NOT): is_not(); break;
        }
        return p_arr;
    }

    template<typename Tmx, typename T, typename R>
    requires (std::is_arithmetic_v<R>)
    mach::array<T*> make_ptr_arr(Matrix_base<Tmx, T> &mxb1, const condition condition, const R &value){
        auto rows = mxb1.get_rows();
        auto cols = mxb1.get_cols();
        mach::array<T*> p_arr{};
        p_arr.reserve(rows*cols);

        auto over = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) > value){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto under = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) < value){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto over_or = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) >= value){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto under_or = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) <= value){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto is = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) == value){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto is_not = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    if(mxb1(row, col) != value){
                        p_arr.push_back(&mxb1(row, col));
                    }
                }
            }
        };
        auto is_true = [&]() -> void {
            for(long long row{} ; row < rows ; row++){
                for(long long col{} ; col < cols ; col++){
                    p_arr.push_back(&mxb1(row, col));
                }
            }
        };
        switch(condition)
        {   
        case(condition::OVER): over(); break;
        case(condition::OVER_OR): over_or(); break;
        case(condition::UNDER): under(); break;
        case(condition::UNDER_OR): under_or(); break;
        case(condition::IS): is(); break;
        case(condition::IS_NOT): is_not(); break;
        case(condition::IS_TRUE): is_true(); break;
        }
        return p_arr;
    }  

    /**
     * Save all members as ptrs to this arr, usefull for Creating a plain Mask_view
     * 
     */
    template<typename Tmx, typename T>
    mach::array<T*> make_ptr_arr(const Matrix_base<Tmx, T> &mxb1){
        auto rows = mxb1.get_rows();
        auto cols = mxb1.get_cols();
        mach::array<T*> p_arr{};
        p_arr.reserve(rows*cols);
        for(long long row{} ; row < rows ; row++){
            for(long long col{} ; col < cols ; col++){
                p_arr.push_back(const_cast<T*>(&mxb1(row, col)));
            }
        }
        return p_arr;
    }


    template<typename>
    class Mask_view;
    
    template<typename Tmx, typename T, typename R>
    Mask_view<T> operator>(mask_flag<Tmx, T> &&flag, const R &val){
        if(flag.row_mask){
            auto mask = ((*flag.ptr) > val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) > val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::OVER, val), flag.ptr->get_id()};
    }

    template<typename Tmx, typename T, typename R>
    Mask_view<T> operator<(mask_flag<Tmx, T> &&flag, const R &val){
        if(flag.row_mask){
            auto mask = ((*flag.ptr) < val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) < val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::UNDER, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    Mask_view<T> operator>=(mask_flag<Tmx, T> &&flag, const R &val){
        if(flag.row_mask){
            auto mask = ((*flag.ptr) >= val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) >= val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::OVER_OR, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    Mask_view<T> operator<=(mask_flag<Tmx, T> &&flag, const R &val){
        if(flag.row_mask){
            auto mask = ((*flag.ptr) <= val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) <= val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::UNDER_OR, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    Mask_view<T> operator==(mask_flag<Tmx, T> &&flag, const R &val){
        if(flag.row_mask){
            auto mask = ((*flag.ptr) == val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) == val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::IS, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    Mask_view<T> operator!=(mask_flag<Tmx, T> &&flag, const R &val){
        if(flag.row_mask){
            auto mask = ((*flag.ptr) != val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) != val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        } 
        return {make_ptr_arr(*flag.ptr, condition::IS_NOT, val), flag.ptr->get_id()};
    }

    //CONST
    template<typename Tmx, typename T, typename R>
    const Mask_view<T> operator>(const mask_flag<Tmx, T> &flag, const R &val){   
        if(flag.row_mask){
            auto mask = ((*flag.ptr) > val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) > val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::OVER, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    const Mask_view<T> operator<(const mask_flag<Tmx, T> &flag, const R &val){   
        if(flag.row_mask){
            auto mask = ((*flag.ptr) < val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) < val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::UNDER, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    const Mask_view<T> operator>=(const mask_flag<Tmx, T> &flag, const R &val){   
        if(flag.row_mask){
            auto mask = ((*flag.ptr) >= val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) >= val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::OVER_OR, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    const Mask_view<T> operator<=(const mask_flag<Tmx, T> &flag, const R &val) {   
        if(flag.row_mask){
            auto mask = ((*flag.ptr) <= val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) <= val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::UNDER_OR, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    const Mask_view<T> operator==(const mask_flag<Tmx, T> &flag, const R &val){   
        if(flag.row_mask){
            auto mask = ((*flag.ptr) == val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) == val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        return {make_ptr_arr(*flag.ptr, condition::IS, val), flag.ptr->get_id()};
    }
    template<typename Tmx, typename T, typename R>
    const Mask_view<T> operator!=(const mask_flag<Tmx, T> &flag, const R &val){   
        if(flag.row_mask){
            auto mask = ((*flag.ptr) != val).row_mask(flag.condition);
            return flag.ptr->operator[](mask);
        }
        else if(flag.col_mask){
            auto mask = ((*flag.ptr) != val).col_mask(flag.condition);
            return flag.ptr->operator[](mask);
        } 
        return {make_ptr_arr(*flag.ptr, condition::IS_NOT, val), flag.ptr->get_id()};
    }
}
//
//ASSIGN FLAG
//
namespace mach::mx
{
    template<typename T>
    template<typename Rmx, typename R>
    Matrix<T>& assign_flag<T>::operator=(const Matrix_base<Rmx, R>& mxb1)
    {   
        Matrix<T> temp{mxb1};
        std::swap(ptr->matrix, temp.matrix);
        ptr->rows = temp.rows;
        ptr->cols = temp.cols;

        lifetime_table::new_generation(ptr->matrix_id);
        return *ptr;
    }

    template<typename T>
    Matrix<T>& assign_flag<T>::operator=(Matrix<T> other)
    {
        std::swap(ptr->matrix, other.matrix);
        ptr->rows = other.rows;
        ptr->cols = other.cols;
        
        lifetime_table::new_generation(ptr->matrix_id);
        return *ptr;
    }
}


//
//assign view
//
namespace mach::mx
{
    template<typename T>
    Matrix_view<T>& view_assign_flag<T>::operator=(Matrix_view<T> mxv1)
    {   
        ptr->m_ptr = mxv1.m_ptr;
        ptr->row_slice = mxv1.row_slice;
        ptr->col_slice = mxv1.col_slice;
        ptr->matrix_id = mxv1.matrix_id;
        ptr->generation = mxv1.generation;

        return *ptr;
    }   

    template<typename T>
    Matrix_view<T>& view_assign_flag<T>::operator=(Matrix<T> &matrix)
    {   
        ptr->change_pointer(matrix);
        return *ptr;
    }   
}

#ifdef USE_CUDA
namespace mach
{
    Gmx& gmx_assign_flag::operator=(Gmx gmx){
        auto& current = *(this->ptr);
        std::swap(current.m_data, gmx.m_data);
        std::swap(current.m_rows, gmx.m_rows);
        std::swap(current.m_cols, gmx.m_cols);
        std::swap(current.m_total_alloc, gmx.m_total_alloc);
        gmx.m_data = nullptr;
        return current;
    }
} // namespace mach
#endif  