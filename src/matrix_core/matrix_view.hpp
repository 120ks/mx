#pragma once

#include "matrix.hpp"
#include "flag_skeletons.hpp"

namespace mach::mx
{

template<typename T>
class Matrix_view : public Matrix_base<Matrix_view<T>, T>
{   
    template<typename>
    friend class Matrix;

    template<typename>
    friend class Mask_view;

    friend class mask_flag<Matrix_view<T>, T>;
    friend class view_assign_flag<T>;
    friend class matrix_lock;

    private:
        Matrix<T>* m_ptr{};
        Slice row_slice{};
        Slice col_slice{};
        long long matrix_id{};
        long long generation{};
//  
//CONSTRUCTORS
//
    public:
//FLAGS   
        view_assign_flag<T> A(){
            return *this;
        }

        Matrix_view(const Matrix<T> &matrix)
        : Matrix_view(matrix, Slice{}, Slice{})
        {}

        Matrix_view(const Matrix<T> &matrix, Slice r_slice, Slice c_slice)
        : m_ptr{const_cast<Matrix<T>*>(&matrix)}
        , row_slice{r_slice}
        , col_slice{c_slice}
        , matrix_id{matrix.matrix_id}
        , generation{matrix.get_gen()}
        {
            throw_if::no_data(matrix, "Matrix_view");
            row_slice.end = (row_slice.end <= 0) ? m_ptr->get_rows()+row_slice.end : row_slice.end; 
            col_slice.end = (col_slice.end <= 0) ? m_ptr->get_cols()+col_slice.end : col_slice.end; 

            row_slice.begin = (row_slice.begin < 0) ? m_ptr->get_rows()+row_slice.begin : row_slice.begin; 
            col_slice.begin = (col_slice.begin < 0) ? m_ptr->get_cols()+col_slice.begin : col_slice.begin;
        }
        Matrix_view(const Matrix_view<T> &other)
        : Matrix_view(other, other.row_slice, other.col_slice)
        {}
        Matrix_view(const Matrix_view<T> &other, Slice r_slice, Slice c_slice)
        : m_ptr{const_cast<Matrix<T>*>(other.m_ptr)}
        , row_slice{r_slice}
        , col_slice{c_slice}
        , matrix_id{other.matrix_id}
        , generation{other.generation}
        {   
            row_slice.end = (row_slice.end <= 0) ? m_ptr->get_rows()+row_slice.end : row_slice.end; 
            col_slice.end = (col_slice.end <= 0) ? m_ptr->get_cols()+col_slice.end : col_slice.end; 

            row_slice.begin = (row_slice.begin < 0) ? m_ptr->get_rows()+row_slice.begin : row_slice.begin; 
            col_slice.begin = (col_slice.begin < 0) ? m_ptr->get_cols()+col_slice.begin : col_slice.begin;
        }
        
        Matrix_view(Matrix_view<T> &&other)noexcept
        : Matrix_view(other)
        {}
        Matrix_view(Matrix_view<T> &&other, Slice r_slice, Slice c_slice)
        : Matrix_view(other, r_slice, c_slice)
        {}
        template<typename Rmx, typename R=T>
        requires (std::is_same_v<T, R> && !std::is_same_v<Rmx, Mask_view<R>>)
        Matrix_view(const Matrix_base<Rmx, R> &mxb1)
        : Matrix_view(static_cast<const Rmx&>(mxb1))
        {}
        ~Matrix_view()override = default;
        //  
        //INDEXING
        //        
        inline long long get_rows()const {return row_slice.end - row_slice.begin;}
        inline long long get_cols()const {return col_slice.end - col_slice.begin;}

        inline T& operator()(long long row, long long col)
        {   
            row = (row<0) ? this->get_rows()+row : row;
            col = (col<0) ? this->get_cols()+col : col;
            return (*m_ptr)(row+row_slice.begin, col+col_slice.begin);
        }
        inline const T& operator()(long long row, long long col)const
        {   
            row = (row<0) ? this->get_rows()+row : row;
            col = (col<0) ? this->get_cols()+col : col;
            return m_ptr->operator()(row+row_slice.begin, col+col_slice.begin);
        }

        template<typename R>
        inline Matrix<R> copy_as(){
            return Matrix<R>{*this};
        }

        inline explicit operator bool() const{   
            auto current_gen {lifetime_table::get_gen(matrix_id)};
            return (current_gen == generation) && (current_gen>0);
        }

        inline long long get_id()const{return matrix_id;}

        inline long long get_gen()const{return generation;}

        T* begin(){
            if((this->get_cols() == m_ptr->get_cols()) || this->get_rows() == 1){
                return &((*this)(0, 0));
            }
            return nullptr;
        }

        T* end(){
            return &((*this)(-1, -1))+1;
        }

        const T* begin()const{
            if((this->get_cols() == m_ptr->get_cols()) || this->get_rows() == 1){
                return &((*this)(0, 0));
            }
            return nullptr;
        }

        const T* end()const
        {
            return &((*this)(-1, -1))+1;
        }

        std::mutex& get_mutex(){
            return m_ptr->get_mutex();
        }


        //SLICING
        inline Matrix_view<T> operator()(const Slice r_slice, const Slice c_slice){   
            throw_if::no_data(*this, "Matrix_view<T>::operator()");
            throw_if::slice_mismatch(*this, r_slice, c_slice, "Matrix_view<T>::operator()");
            
            return{*this, row_slice+r_slice, col_slice+c_slice};
        }

        inline Matrix_view<T> operator()(const Slice r_slice){   
            throw_if::no_data(*this, "Matrix_view<T>::operator(row)");
            throw_if::slice_mismatch(*this, r_slice, Slice{}, "Matrix_view<T>::operator(row)");
            return {*this, row_slice+r_slice, col_slice};
        }

        inline Matrix_view<T> operator[](const Slice c_slice){   
            throw_if::no_data(*this, "Matrix_view<T>::operator[col]");
            throw_if::slice_mismatch(*this, Slice{}, c_slice, "Matrix_view<T>::operator[col]");
            return {*this, row_slice, col_slice+c_slice};
        }

        //CONST SLICING
        inline const Matrix_view<T> operator()(const Slice r_slice, const Slice c_slice)const{ 
            throw_if::no_data(*this, "Matrix_view<T>::operator()");
            throw_if::slice_mismatch(*this, r_slice, c_slice, "Matrix_view<T>::operator()");
            return{*this, row_slice+r_slice, col_slice+c_slice};
        }

        inline const Matrix_view<T> operator()(const Slice r_slice)const{   
            throw_if::no_data(*this, "Matrix_view<T>::operator(row)");
            throw_if::slice_mismatch(*this, r_slice, Slice{}, "Matrix_view<T>::operator(row)");
            return {*this, row_slice+r_slice, col_slice};
        }

        inline const Matrix_view<T> operator[](const Slice c_slice)const{   
            throw_if::no_data(*this, "Matrix_view<T>::operator[col]");
            throw_if::slice_mismatch(*this, Slice{}, c_slice, "Matrix_view<T>::operator[col]");
            return {*this, row_slice, col_slice+c_slice};
        }

        //MASKING
        using Matrix_base<Matrix_view<T>, T>::operator[];
//
// ASSIGN OPERATORS
//      
        Matrix_view& operator=(const Matrix_view<T> &mxv)
        {
            broadcast(*this, mxv, operation::EQUAL);
            return *this;
        }
        Matrix_view& operator=(Matrix_view<T> &&mxv){
            broadcast(*this, mxv, operation::EQUAL);
            return *this;
        }
        using Matrix_base<Matrix_view<T>, T>::operator=;
//
//other functions
//
        void reset_view()
        {
            row_slice.begin = 0;
            row_slice.end = m_ptr->get_rows();
            col_slice.begin = 0;
            col_slice.end = m_ptr->get_cols();

            if(lifetime_table::check_id(matrix_id)){
                generation = lifetime_table::get_gen(matrix_id);
                assert(generation>0); //DEBUG
            }
        }

        void force_update()
        {
            if(lifetime_table::check_id(matrix_id)){
                generation = lifetime_table::get_gen(matrix_id);
                assert(generation>0); //DEBUG
            }
        }

        Matrix_view& change_pointer(const Matrix<T> &matrix)
        {   
            throw_if::no_data(matrix, "change_pointer");
            m_ptr = const_cast<Matrix<T>*>(&matrix);
            matrix_id = matrix.matrix_id;
            reset_view();
            return *this;
        }
    };//class end
}

namespace mach
{
    template <typename T>
    struct is_matrix_view : std::false_type {};

    template <typename U>
    struct is_matrix_view<Matrix_view<U>> : std::true_type {};

    template <typename T>
    inline constexpr bool is_matrix_view_v = is_matrix_view<T>::value;
}