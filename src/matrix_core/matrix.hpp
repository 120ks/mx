#pragma once

#include <utility>
#include <type_traits>
#include <mutex>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "lifetime_table.hpp"
#include "broadcast.hpp"
#include "flag_skeletons.hpp"

#include "gmx.hpp"




namespace mach::mx
{   

    template <typename T>
    class Matrix_view;

    template <typename T>
    class Mask_view;

    template<typename, typename>
    class mask_flag;


template<typename T>
class Matrix : public Matrix_base<Matrix<T>, T>
{   
    template<typename, typename>
    friend class Matrix_base;

    private:
        mach::mx::array<T> matrix{};
        long long rows{};
        long long cols{};
        const long long matrix_id{lifetime_table::get_new_id()};
//
//flags
//
    public:
        mutable std::mutex m_mxt;

        friend class assign_flag<T>;
        assign_flag<T> A(){return *this;}

        friend class Matrix_view<T>;
        Matrix_view<T> V(){return {*this};}

        array<T>& get_matrix()
        {
            return matrix;
        }
        const array<T>& get_matrix() const
        {
            return matrix;
        }

        #ifdef USE_CUDA
            /**
             * @brief create a matrix by copying Gmx
             */
            Matrix(const Gmx& gmx)
            : rows{gmx.get_rows()}
            , cols{gmx.get_cols()}
            {   
                matrix.resize(rows*cols);
                *this = gmx;
            }  
            
            Gmx G()const{
                return *this;
            }

            Matrix<float>& operator=(const Gmx& gmx){
            *this = gmx.X();
            return *this;
        }

        #endif
//
//CONSTRUCTORS
//  
        Matrix(const long long row_count = 1, const long long col_count = 1, T val = T{})
        : matrix(row_count * col_count, val)
        , rows{row_count}
        , cols{col_count}
        {
        }

        Matrix(const Matrix<T> &other)
        : matrix{other.matrix}
        , rows{other.rows}
        , cols{other.cols}
        {
            throw_if::no_data(other, "Matrix");
        }  
        Matrix(Matrix<T> &&other)
        : matrix{std::move(other.matrix)}
        , rows{other.rows}
        , cols{other.cols}
        {   
            throw_if::no_data(other, "Matrix");
            lifetime_table::no_data(other.matrix_id);
            other.rows = 0;
            other.cols = 0;
        }

        template<typename Rmx, typename R>
        Matrix(const Matrix_base<Rmx, R> &mxb1)
        : rows{mxb1.get_rows()}
        , cols{mxb1.get_cols()}
        {   
            throw_if::no_data(mxb1, "Matrix");
            matrix.resize(rows*cols);
            broadcast(*this, mxb1, operation::EQUAL);
        }

        Matrix(const std::string &path)
        {
            this->from_csv(path);
        }

        ~Matrix()override
        {
            lifetime_table::remove_id(this->matrix_id);
        }
        //SLICE
        Matrix_view<T> operator()(Slice r_slice, Slice c_slice){   
            r_slice.end = (r_slice.end <= 0) ? rows+r_slice.end : r_slice.end; //if 0, rows, if -1, rows-1
            c_slice.end = (c_slice.end <= 0) ? cols+c_slice.end : c_slice.end;
            
            r_slice.begin = (r_slice.begin < 0) ? rows+r_slice.begin : r_slice.begin;
            c_slice.begin = (c_slice.begin < 0) ? cols+c_slice.begin : c_slice.begin;
            return {*this, r_slice, c_slice};
        }   

        Matrix_view<T> operator()(Slice r_slice){   
            r_slice.end = (r_slice.end <= 0) ? rows+r_slice.end : r_slice.end;
            r_slice.begin = (r_slice.begin < 0) ? rows+r_slice.begin : r_slice.begin;
            return {*this, r_slice, Slice{0, cols}};
        }

        Matrix_view<T> operator[](Slice c_slice){
            c_slice.end = (c_slice.end <= 0) ? cols+c_slice.end : c_slice.end;
            c_slice.begin = (c_slice.begin < 0) ? cols+c_slice.begin : c_slice.begin;
            return {*this, Slice{0, rows}, c_slice};
        }

        //CONST SLICE
        const Matrix_view<T> operator()(Slice r_slice, Slice c_slice)const{   
            r_slice.end = (r_slice.end <= 0) ? rows+r_slice.end : r_slice.end; //if 0, rows, if -1, rows-1
            c_slice.end = (c_slice.end <= 0) ? cols+c_slice.end : c_slice.end;
            
            r_slice.begin = (r_slice.begin < 0) ? rows+r_slice.begin : r_slice.begin;
            c_slice.begin = (c_slice.begin < 0) ? cols+c_slice.begin : c_slice.begin;
            return {*this, r_slice, c_slice};
        }   

        const Matrix_view<T> operator()(Slice r_slice)const{   
            r_slice.end = (r_slice.end <= 0) ? rows+r_slice.end : r_slice.end;
            r_slice.begin = (r_slice.begin < 0) ? rows+r_slice.begin : r_slice.begin;
            return {*this, r_slice, Slice{0, cols}};
        }

        const Matrix_view<T> operator[](Slice c_slice)const{
            c_slice.end = (c_slice.end <= 0) ? cols+c_slice.end : c_slice.end;
            c_slice.begin = (c_slice.begin < 0) ? cols+c_slice.begin : c_slice.begin;
            return {*this, Slice{0, rows}, c_slice};
        }

        using Matrix_base<Matrix<T>, T>::operator[];
        
        //
        //INDEXING
        //        
        inline T& operator()(long long row, long long col){
            row = (row<0) ? rows+row : row;
            col = (col<0) ? cols+col : col;
            return matrix[row*cols + col];
        }
        
        inline const T& operator()(long long row, long long col)const{
            row = (row<0) ? rows+row : row;
            col = (col<0) ? cols+col : col;
            return matrix[row*cols + col];
        }
        inline T& at(long long index){
            index = (index<0) ? rows*cols + index : index;
            return matrix[index];
        }
        inline const T& at(long long index)const{
            index = (index<0) ? rows*cols + index : index;
            return matrix[index];
        }


        inline long long get_rows()const {return rows;}
        inline long long get_cols()const {return cols;}

        inline Matrix<T> copy()const{   
            return Matrix<T>{*this};
        }

        inline explicit operator bool() const{
            return lifetime_table::check_id(matrix_id);
        }

        inline long long get_id()const{return matrix_id;}

        long long get_gen()const{return lifetime_table::get_gen(matrix_id);}

//
// ASSIGN OPERATORS
//      
        using Matrix_base<Matrix<T>, T>::operator=;

        Matrix<T>& operator=(Matrix<T> mx)
        {   
            throw_if::no_data(*this, "Matrix<T>::operator=");
            throw_if::not_same_dims(*this, mx, "Matrix<T>::operator=");

            std::swap(this->matrix, mx.matrix);
            this->rows = mx.rows;
            this->cols = mx.cols;

            return *this;
        }

        //INPUT OUTPUT
        Matrix<T>& from_csv(const std::string&, bool = true, char = ',');
        Matrix<T>& to_csv(const std::string &path, const std::vector<std::string>& = {}, char = ',');
//
//NOT OPERATOR
//      
        template <typename U = T>
        requires (std::is_same_v<U, bool>)
        Matrix<bool> operator!()const{   
            Matrix<bool> mask{*this};
            for(bool& val : mask){
                val = !val;
            }
            return mask;
        }

        T* begin(){
            if(*this){
                return matrix.begin();
            }
            return nullptr;
        }
        T* end(){
            return matrix.end();
        }
        const T* begin()const{
            if(*this){
                return matrix.begin();
            }
            return nullptr;
        }
        const T* end()const{
            return matrix.end();
        }


        //Matrix only functions (move dims)

        Matrix<T>& flatten(){
            change_dims(1, this->rows*this->cols);
            return *this;
        }

        Matrix<T>& drop_nan_rows(){
            auto mask = this->mask_nan();
            auto& mx = *this;
            this->A() = mx[!mask.row_mask(false)];
            return *this;
        }
        Matrix<T>& drop_nan_cols(){
            auto mask = this->mask_nan();
            auto& mx = *this;
            this->A() = mx[!mask.col_mask(false)];
            return *this;
        }

        /**
         *  @brief allows vector style sizing with pre existign allocation, 
         *      does not however re allocate, so cols * rows must be smaller or 
         *      equal to full capacity
         *  @attention does not throw, returns true if success. otherwise false
         */
        bool change_dims(long long new_rows, long long new_cols){ //TEST: 
            if(new_rows*new_cols > this->matrix.size() && (new_rows * new_cols > 0)){
                return false;
            }
            this->rows = new_rows;
            this->cols = new_cols;
            lifetime_table::new_generation(this->matrix_id);
            return true;
        }

        /**
         * creates a new row(s) at given location (default bottom)
         * @returns Matrix_view to the new rows
         */
        Matrix_view<T> add_rows(long long count = 1, bool at_end = true, T init_val = T{}){ //TEST: 
            this->A() = (at_end)? concat_rows(*this, Matrix<T>{count, cols, init_val}) : 
                                concat_rows(Matrix<T>{count, cols, init_val}, *this);
            return (at_end)? this->rows_at(-count, 0) : this->rows_at(0, count);
        }

        /**
         * creates a new col(s) at given location (default right)
         * @returns Matrix_view to the new col(s)
         */
        Matrix_view<T> add_cols(long long count = 1, bool at_right = true, T init_val = T{}){ //TEST: 
            this->A() = (at_right)? concat_cols(*this, Matrix<T>{rows, count, init_val}) : 
                                concat_cols(Matrix<T>{rows, count, init_val}, *this);
            return (at_right)? this->cols_at(-count, 0) : this->cols_at(0, count);
        }

        Matrix<T>& transpose(){
            auto* begin = this->begin();
            auto rows = this->get_rows();
            auto cols = this->get_cols(); 
            Matrix<T> mx_tp{cols, rows, 0};
            auto* begin_T = mx_tp.begin(); 
            #pragma omp parallel for collapse(2) schedule(static)
            for(long long row = 0 ; row<rows ; row++){
                for(long long col = 0 ; col<cols ; col++){
                    begin_T[col*rows+row]= begin[row*cols+col];
                }
            }
            this->A() = mx_tp;
            return *this;
        }
    };
}
namespace mach::mx
{
    template <typename T>
    struct is_matrix : std::false_type {};

    template <typename U>
    struct is_matrix<Matrix<U>> : std::true_type {};

    template <typename T>
    inline constexpr bool is_matrix_v = is_matrix<T>::value;
}

