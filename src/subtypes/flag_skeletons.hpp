#pragma once
#include "matrix_base.hpp"
//
//FLAG SKELETONS
//
namespace mach
{
    //
//FLAG SKELETONS
//
    template<typename Tmx, typename T>
    class mask_flag
    {   
    private:
        friend class Matrix<T>;
        friend class Matrix_view<T>;
        friend class Mask_view<T>;

    public:
        Matrix_base<Tmx, T>* ptr{};
        bool row_mask{false};
        bool col_mask{false};
        bool logical_and{false};


        mask_flag(const Matrix_base<Tmx, T> &mxb1, bool row_m = false, bool col_m = false, bool use_and_logic = false) 
        : ptr{& const_cast<Matrix_base<Tmx, T> &> (mxb1)}
        , row_mask{row_m}
        , col_mask{col_m}
        , logical_and{use_and_logic}
        {}


        mask_flag(const mask_flag<Tmx, T>&) = delete;
        mask_flag(mask_flag<Tmx, T> &&other)
        : ptr{other.ptr} 
        , row_mask{other.row_mask}
        , col_mask{other.col_mask}
        , logical_and{other.logical_and}
        {other.ptr = nullptr;}

        mask_flag<Tmx, T>& operator=(mask_flag<Tmx, T>&&) = delete;
        mask_flag<Tmx, T>& operator=(const mask_flag<Tmx, T>&) = delete;
        ~mask_flag() = default;
    };

    template<typename Tmx, typename T>
    mask_flag<Tmx, T> Matrix_base<Tmx, T>::M(){
        return {*this};
    }
    template<typename Tmx, typename T>
    const mask_flag<Tmx, T> Matrix_base<Tmx, T>::M()const{
        return {*this};
    }
    template<typename Tmx, typename T>
    mask_flag<Tmx, T> Matrix_base<Tmx, T>::RMA(){
        return {*this, true, false, true}; //rowmask, colmask, LOGICAL AND bools
    }
    template<typename Tmx, typename T>
    mask_flag<Tmx, T> Matrix_base<Tmx, T>::CMA(){
        return {*this, false, true, true};
    }

    template<typename Tmx, typename T>
    const mask_flag<Tmx, T> Matrix_base<Tmx, T>::RMA()const{
        return {*this, true, false, true};
    }
    template<typename Tmx, typename T>
    const mask_flag<Tmx, T> Matrix_base<Tmx, T>::CMA()const{
        return {*this, false, true, true};
    }

    template<typename Tmx, typename T>
    mask_flag<Tmx, T> Matrix_base<Tmx, T>::RMO(){
        return {*this, true, false, false};
    }
    template<typename Tmx, typename T>
    mask_flag<Tmx, T> Matrix_base<Tmx, T>::CMO(){
        return {*this, false, true, false};
    }

    template<typename Tmx, typename T>
    const mask_flag<Tmx, T> Matrix_base<Tmx, T>::RMO()const{
        return {*this, true, false, false};
    }
    template<typename Tmx, typename T>
    const mask_flag<Tmx, T> Matrix_base<Tmx, T>::CMO()const{
        return {*this, false, true, false};
    }

    template<typename T>
    class assign_flag
    {
        friend class Matrix<T>;
        Matrix<T>* ptr{};
    public:
        assign_flag(Matrix<T> &mx) : ptr{&mx}{}
        assign_flag(const Matrix<T> &mx) = delete;
        assign_flag(Matrix<T> &&mx) = delete;
        assign_flag& operator= (const assign_flag&) = delete;
        assign_flag& operator= (assign_flag&&) = delete;
        
        template<typename Rmx, typename R>
        Matrix<T>& operator=(const Matrix_base<Rmx, R>&);
        Matrix<T>& operator=(Matrix<T>);
        Matrix<T>& operator=(const Gmx& gmx);
    };  

    template<typename T>
    class view_assign_flag
    {
        friend class Matrix_view<T>;
        Matrix_view<T>* ptr{};
    public:
        
        view_assign_flag(Matrix_view<T> &mxv1) : ptr{&mxv1}{}
        view_assign_flag(const view_assign_flag<T>&) = delete;
        view_assign_flag(view_assign_flag<T>&&) = delete;
        view_assign_flag<T>& operator= (const view_assign_flag<T>&) = delete;
        view_assign_flag<T>& operator= (view_assign_flag<T>&&) = delete;
        
        Matrix_view<T>& operator=(Matrix_view<T>);
        Matrix_view<T>& operator=(Matrix<T> &matrix);
    };  
} // namespace mach

//Gmx assign flag defined in gmx.hpp for circular dependency reasons