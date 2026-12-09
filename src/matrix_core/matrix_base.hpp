#pragma once

#include <random>
#include <mutex>
#include <cassert>
#include "matrix_subtypes.hpp"
#include <type_traits>
#include <functional>
namespace mach
{   
    

    template<typename>
    class Matrix;

    template<typename>
    class Matrix_view;

    template<typename>
    class Mask_view;

    template<typename, typename>
    class Matrix_base;

    template<typename, typename>
    class mask_flag;

    template<typename, typename>
    class Rolling;

    namespace gpu{
        class Gmx;
    }

    template<typename Tmx, typename T>
    class Matrix_base
    {   
    protected:
        Matrix_base() = default;
        virtual ~Matrix_base() = default;
    public:
        
        /**
         * @attention LEVEL 2
         */
        inline T& operator()(long long row, long long col){
            auto& mx = static_cast<Tmx&>(*this);
            return mx(row, col);
        }

        /**
         * @attention LEVEL 2
         */
        inline const T& operator()(long long row, long long col)const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx(row, col);
        }
        //
        //ROWS AND COLS
        //
        /**
         * @attention LEVEL 2
         */
        inline long long get_rows()const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx.get_rows();
        }
        /**
         * @attention LEVEL 2
         */
        inline long long get_cols()const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx.get_cols();
        }
        //
        //DATA MANAGEMENT
        //

        /**
         * @attention LEVEL 2
         */
        inline operator bool()const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx;
        }
        /**
         * @attention LEVEL 2
         */
        inline long long get_id()const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx.get_id();
        };
        /**
         * @attention LEVEL 2
         */
        inline long long get_gen()const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx.get_gen();
        }

        /**
         * @attention LEVEL 2
         */
        inline auto operator()(Slice row_slice, Slice col_slice){
            auto& mx = static_cast<Tmx&>(*this);
            return mx(row_slice, col_slice);
        }
        /**
         * @attention LEVEL 2
         */
        inline auto operator()(Slice row_slice){
            auto& mx = static_cast<Tmx&>(*this);
            return mx(row_slice);
        }
        /**
         * @attention LEVEL 2
         */
        inline auto operator[](Slice col_slice){
            auto& mx = static_cast<Tmx&>(*this);
            return mx[col_slice];
        }
        /**
         * @attention LEVEL 2
         */
        inline const auto operator()(Slice row_slice, Slice col_slice)const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx(row_slice, col_slice);
        }
        /**
         * @attention LEVEL 2
         */
        inline const auto operator()(Slice row_slice)const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx(row_slice);
        }
        /**
         * @attention LEVEL 2
         */
        inline const auto operator[](Slice col_slice)const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx[col_slice];
        }
        
        /**
         * @attention LEVEL 2
         */
        inline auto rows_at(long long start, long long end){
            auto& mx = static_cast<Tmx&>(*this);
            return mx(Slice{start, end});
        }
        /**
         * @attention LEVEL 2
         */
        inline auto cols_at(long long start, long long end){
            auto& mx = static_cast<Tmx&>(*this);
            return mx[Slice{start, end}];
        }
        /**
         * @attention LEVEL 2
         */
        inline auto rows_at(long long start){
            auto& mx = static_cast<Tmx&>(*this);
            return mx(Slice{start, start+1});
        }
        /**
         * @attention LEVEL 2
         */
        inline auto cols_at(long long start){
            auto& mx = static_cast<Tmx&>(*this);
            return mx[Slice{start, start+1}];
        }

        /**
         * @attention LEVEL 2
         */
        inline const auto rows_at(long long start, long long end)const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx(Slice{start, end});
        }
        /**
         * @attention LEVEL 2
         */
        inline const auto cols_at(long long start, long long end)const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx[Slice{start, end}];
        }
        /**
         * @attention LEVEL 2
         */
        inline const auto rows_at(long long start)const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx(Slice{start, start+1});
        }
        /**
         * @attention LEVEL 2
         */
        inline const auto cols_at(long long start)const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx[Slice{start, start+1}];
        }

        /**
         * @attention LEVEL 2
         */
        template<typename BOOLmx>
        Mask_view<T> operator[](const Matrix_base<BOOLmx, bool> &mask){
            return {*this, mask};
        }
        /**
         * @attention LEVEL 2
         */
        template<typename BOOLmx>
        const Mask_view<T> operator[](const Matrix_base<BOOLmx, bool> &mask)const{
            return {*this, mask};
        }

        /**
         * @attention LEVEL 2
         */
        inline T* begin(){
            auto& mx = static_cast<Tmx&>(*this);
            return mx.begin();
        }
        /**
         * @attention LEVEL 2
         */
        inline T* end(){
            auto& mx = static_cast<Tmx&>(*this);
            return mx.end();
        }
        /**
         * @attention LEVEL 2
         */
        inline const T * begin()const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx.begin();
        }
        /**
         * @attention LEVEL 2
         */
        inline const T* end()const{
            const auto& mx = static_cast<const Tmx&>(*this);
            return mx.end();
        }
        /**
         * @attention LEVEL 2
         */
        Matrix<T> copy()const{
            return {*this};
        }
        /**
         * @attention LEVEL 2
         */
        template<typename R>
        inline Matrix<R> copy_as()const{
            return Matrix<R>{*this};
        }
        //
        //ASSIGN
        //
        template<typename R>
        requires(std::is_arithmetic_v<R>)
        Tmx& operator=(const R &val){
            broadcast(*this, val, operation::equal);
            return static_cast<Tmx&>(*this);
        }
        template<typename Rmx, typename R>
        Tmx& operator=(const Matrix_base<Rmx, R>& mxb){
            broadcast(*this, mxb, operation::equal);
            return static_cast<Tmx&>(*this);
        }
        //
        //ARITHMETIC
        //
        template<typename Rmx, typename R>
        Tmx& operator+=(const Matrix_base<Rmx, R>& mxb){
            broadcast(*this, mxb, operation::add);
            return static_cast<Tmx&>(*this);
        }
        template<typename Rmx, typename R>
        Tmx& operator-=(const Matrix_base<Rmx, R>& mxb){
            broadcast(*this, mxb, operation::substract);
            return static_cast<Tmx&>(*this);
        }
        template<typename Rmx, typename R>
        Tmx& operator*=(const Matrix_base<Rmx, R>& mxb){
            broadcast(*this, mxb, operation::multiply);
            return static_cast<Tmx&>(*this);
        }
        template<typename Rmx, typename R>
        Tmx& operator/=(const Matrix_base<Rmx, R>& mxb){
            broadcast(*this, mxb, operation::divide);
            return static_cast<Tmx&>(*this);
        }

        template<typename R>
        requires(std::is_arithmetic_v<R>)
        Tmx& operator+=(const R &val){
            broadcast(*this, val, operation::add);
            return static_cast<Tmx&>(*this);
        }
        template<typename R>
        requires(std::is_arithmetic_v<R>)
        Tmx& operator-=(const R &val){
            broadcast(*this, val, operation::substract);
            return static_cast<Tmx&>(*this);
        }
        template<typename R>
        requires(std::is_arithmetic_v<R>)
        Tmx& operator*=(const R &val){
            broadcast(*this, val, operation::multiply);
            return static_cast<Tmx&>(*this);
        }
        template<typename R>
        requires(std::is_arithmetic_v<R>)
        Tmx& operator/=(const R &val){
            broadcast(*this, val, operation::divide);
            return static_cast<Tmx&>(*this);
        }


        /** @brief returns transposed
         */
        Matrix<T> get_transposed()const;

        /** @brief sorts elements in given base derivant
         */
        Tmx& sort();

        /** @brief reverses rows
         */
        Tmx& reverse_rows();
        /** @brief reverses cols
         */
        Tmx& reverse_cols();

        /** @brief returns an array with new_rows = 1, cols = prev_rows*cols
         */
        Matrix<T> flat_mx()const;

        /** @brief direct mask returns mask_flag
         */
        mask_flag<Tmx, T> M();

        /** @brief direct mask returns const mask_flag
         */
        const mask_flag<Tmx, T> M()const;

        /** @brief direct row mask returns mask_flag condition AND
         */
        mask_flag<Tmx, T> RMA();

        /** @brief direct col mask returns mask_flag condition AND
         */
        mask_flag<Tmx, T> CMA();

        /** @brief direct row mask returns const mask_flag condition AND
         */
        const mask_flag<Tmx, T> RMA()const;

        /** @brief direct col mask returns const mask_flag condition AND
         */
        const mask_flag<Tmx, T> CMA()const;

        /** @brief direct row mask returns mask_flag condition OR
         */
        mask_flag<Tmx, T> RMO();

        /** @brief direct col mask returns mask_flag condition OR
         */
        mask_flag<Tmx, T> CMO();

        /** @brief direct row mask returns const mask_flag condition OR
         */
        const mask_flag<Tmx, T> RMO()const;

        /** @brief direct col mask returns const mask_flag condition OR
         */
        const mask_flag<Tmx, T> CMO()const;

        /** @brief returns new matrix from selected rows {0, 1, 2, n}
         */
        template<typename R>
        Matrix<T> new_from_rows(std::initializer_list<R> indexes)const;

        /** @brief returns new matrix from selected cols {0, 1, 2, n}
         */
        template<typename R>
        Matrix<T> new_from_cols(std::initializer_list<R> indexes)const;

        /** @brief returns reference (mask_view) to selected rows {0, 1, 2, n}
         */
        template<typename R>
        Mask_view<T> ref_rows(std::initializer_list<R> indexes);

        /** @brief returns reference (mask_view) to selected cols {0, 1, 2, n}
         */
        template<typename R>
        Mask_view<T> ref_cols(std::initializer_list<R> indexes);

        /** @brief shifts rows down(-n), up(n) by n places, remaining are set to quiet nan
         */
        Tmx& shift_rows(long long);

        /** @brief shifts cols left(-n), right(n) by n places, remaining are set to quiet nan
         */
        Tmx& shift_cols(long long);
        
        /** @brief creates a row mask with OR(false), AND(true) condition
         */
        template<typename R = T>
        requires std::is_same_v<R, bool>
        Matrix<bool> row_mask(bool = true)const;

        /** @brief creates col mask with OR(false), AND(true) condition
         */
        template<typename R = T>
        requires std::is_same_v<R, bool>
        Matrix<bool> col_mask(bool = true)const;
        
        /** @brief returns a mask where nan = true
         * NOTE! if not working check compile flags -ffast -math might use auto false
         */
        Matrix<bool> mask_nan()const;
        //drop nan rows/cols are matrix features as of 3.12.2026, old use with base.copy().drop_nan_rows() etc...

        /** @brief sets all nan values to T value
         */
        Tmx& set_nan(const T);

        /** @brief return index of element for first found, note returns absolute index, not (row, col)
         */
        template<typename R>
        long long find(const R)const;

        /** @brief return sum of whole mx
         */
        inline T sum()const;

        /** @brief return matrix of sums of every row (rows x 1)
         */
        inline Matrix<T> row_sum()const;

        /** @brief return matrix of sums of every col (1 x cols)
         */
        inline Matrix<T> col_sum()const;

        /** @brief return mean of mx (avg)
         */
        template<typename R = std::common_type_t<T, float>>
        inline R mean()const;

        /** @brief return matrix of mean's of every row (rows x 1)
         */
        template <typename R = std::common_type_t<T, float>>
        inline Matrix<R> row_mean()const;

        /** @brief return matrix of mean's of every col (1, cols)
         */
        template <typename R = std::common_type_t<T, float>>
        inline Matrix<R> col_mean()const;

        /** @brief returns the median (center) of mx
         */
        inline T median()const;


        /** @brief returns the median (center) of mx
         *  @attention for this to work correctly, the matrix should be pre sorted and flat (or if you want abs positioned median)
         *  @attention also if you dont want to get nan it should be nan dropped
         */
        inline T median_pre_sorted()const;

        /** @brief returns matrix of the median (center) of every row (rows x 1)
         */
        inline Matrix<T> row_median()const;

        /** @brief returns matrix of the median (center) of every col (1, cols)
         */
        inline Matrix<T> col_median()const;

        /** @brief returns variance of mx
         */
        template<typename R = std::common_type_t<T, float>>
        inline R var(R = 0)const;

        template <typename R = std::common_type_t<T, float>>
        inline Matrix<R> row_var(R = 0)const;

        template <typename R = std::common_type_t<T, float>>
        inline Matrix<R> col_var(R = 0)const;

        template<typename R = std::common_type_t<T, float>>
        inline R std(R = 0)const;

        template <typename R = std::common_type_t<T, float>>
        inline Matrix<R> row_std(R = 0)const;

        template <typename R = std::common_type_t<T, float>>
        inline Matrix<R> col_std(R = 0)const;

        //MIN AND MAX
        inline const T& min()const;
        inline const T& max()const;
        inline const Mask_view<T> row_min()const;
        inline const Mask_view<T> row_max()const;
        inline const Mask_view<T> col_min()const;
        inline const Mask_view<T> col_max()const;

        inline T& min();
        inline T& max();
        inline Mask_view<T> row_min();
        inline Mask_view<T> row_max();
        inline Mask_view<T> col_min();
        inline Mask_view<T> col_max();


        /** @brief return ref to element closest to given val
         */
        template<typename R>
        inline T& closest(const R val);
        
        /** @brief return const ref to element closest to given val
         */
        template<typename R>
        inline const T& closest(const R)const;

        template<typename R>
        inline Mask_view<T> row_closest(const R value); //TEST: 

        template<typename R>
        inline const Mask_view<T> row_closest(const R value)const; //TEST: 

        template<typename R>
        inline Mask_view<T> col_closest(const R value); //TEST: 

        template<typename R>
        inline const Mask_view<T> col_closest(const R value)const; //TEST: 
    
        //CORRELATION, COVARIANCE
        template<typename U = std::common_type_t<T, float>>
        inline U auto_corr(long long = 1, float = 1)const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        inline U corr(const Matrix_base<Rmx, R>&, float = 1)const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>> 
        inline Matrix<U> auto_row_corr(const Matrix_base<Rmx, R>&, float = 1)const; //NIMPLY //TODO: define this func

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        inline Matrix<U> auto_col_corr(const Matrix_base<Rmx, R>&, float = 1)const; //NIMPLY //TODO: define this func

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        inline Matrix<U> row_corr(const Matrix_base<Rmx, R>&, float = 1)const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        inline Matrix<U> col_corr(const Matrix_base<Rmx, R>&, float = 1)const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        inline U cov(const Matrix_base<Rmx, R>&, float = 1)const;

        template<typename U = std::common_type_t<T, float>>
        inline Matrix<U> cov_matrix(float = 1)const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        inline Matrix<U> row_cov(const Matrix_base<Rmx, R>&, float = 1)const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        inline Matrix<U> col_cov(const Matrix_base<Rmx, R>&, float = 1)const;

        //LINEAR
        template<typename R = T>
        requires (std::is_same_v<Tmx, Matrix<T>> && (std::is_same_v<R, float> || std::is_same_v<R, double>))
        Matrix<T> matmul(const Matrix<T>&)const;

        

        template<typename Rmx, typename R>
        Matrix<float> matmul(const Matrix_base<Rmx, R>&)const;
        
        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        U dot(const Matrix_base<Rmx, R>&)const;
        
        template<typename U = std::common_type_t<T, float>>
        U manhattan()const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        U manhattan(const Matrix_base<Rmx, R>&)const;

        template<typename U = std::common_type_t<T, float>>
        U euclidean()const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        U euclidean(const Matrix_base<Rmx, R>&)const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        U cosine_sim(const Matrix_base<Rmx, R>&)const;

        template<typename Rmx, typename R, typename U = std::common_type_t<T, R, float>>
        U cosine_dist(const Matrix_base<Rmx, R>&)const;

        //NORMS & SCALES
        template<typename R, typename U>
        Tmx& min_max(R = 0, U = 1);
        Tmx& z_scores(double = 1);
        Tmx& robust_scale(float = 0.2, float = 0.8);
        Tmx& robust_z(float = 0.2, float = 0.8, double = 1);
        Tmx& batch_norm(double = 1);
        Tmx& layer_norm(double= 1);
        Tmx& group_norm(long long, double = 1);


        //CLIPS AND EXHAUST
        template<typename R, typename U>
        Tmx& clip(R, U);
        Tmx& clip_Q(float = 0.1, float = 0.9);
        template<typename R, typename U>
        Tmx& clip_to_zero(R = -0.1, U = 0.1);

        template<typename R>
        Tmx& exhaust(R = 1, float = 1);
        Tmx& exhaust_Q(float = 0.1, float = 0.9, float = 1);

        //SPECIAL
        Tmx& abs();
        Tmx& log();
        Tmx& exp();

        //TRIGONOMETRY
        Tmx& sin();
        Tmx& cos();
        Tmx& tan();
        Tmx& tanh();

        //NON LINEAR TRANSFORM
        Tmx& rank(bool = true, bool = false);
        Tmx& quantile();
        Tmx& bucket(long long);
        Tmx& fit_gaussian();
        
        //INIT AND RANDOM
        template<typename R, typename U>
        Tmx& randomize_uniform(R = 0, U = 1);

        template<typename R, typename U>
        Tmx& randomize_normal(R = 0, U = 1);

        Tmx& init_he_normal(long long = -1);
        Tmx& init_he_uniform(long long = -1);
        Tmx& init_xav_normal(long long = -1, long long = -1);
        Tmx& init_xav_uniform(long long = -1, long long = -1);

        //POWER AND ROOT
        template<typename R>
        requires (std::is_arithmetic_v<R>)
        Tmx& power(const R&);
        template<typename Rmx, typename R>
        Tmx& power(const Matrix_base<Rmx, R>&);

        template<typename R>
        requires (std::is_arithmetic_v<R>)
        Tmx& root(const R&);
        template<typename Rmx, typename R>
        Tmx& root(const Matrix_base<Rmx, R>&);

        //CHARTING FEATURES
        void information()const;
        Tmx& map()const;
        Tmx& chart_xy()const;
        Tmx& chart_yx()const;

        //DYNAMIC

        //allow dynamic function making for matrix

        /**
         *  @brief Apply function per row that returns scalar, that is saved to that is saved to and returns a Matrix of (rows, 1)
         * if Return type is important call with ...operation<type>(f, ...);
         *  @attention LEVEL 3
         */
        template<typename R = std::common_type_t<float, T>, typename Function, typename ...Args>
        inline Matrix<R> row_scalar_operation(Function function, Args ...arguments)const;

        /**
         *  @brief Apply function per col that returns scalar, that is saved to and returns a Matrix of (1, cols)
         *  if Return type is important call with ...operation<type>(f, ...);
         *  @attention LEVEL 3
         */
        template<typename R = std::common_type_t<float, T>, typename Function, typename ...Args>
        inline Matrix<R> col_scalar_operation(Function function, Args ...arguments)const;

        /**
         *  @brief Apply function per row that in place edits the values
         *  @attention LEVEL 3
         */
        template<typename Function, typename ...Args>
        inline Tmx& row_direct_operation(Function function, Args ...arguments);
        
        /**
         *  @brief Apply operation per col that in place edits the values
         *  @attention LEVEL 3
         */
        template<typename Function, typename ...Args>
        inline Tmx& col_direct_operation(Function function, Args ...arguments);


        /**
         * Apply function per row that returns ref to scalar, that is saved to and returns const Mask_view of (rows, 1)
         *  @attention LEVEL 3
         */
        template<typename Function, typename ...Args>
        inline const Mask_view<T> row_ref_operation(Function function, Args ...arguments)const;

        /**
         *  Apply function per col that returns ref to scalar, that is saved to and returns const Mask_view of (1, cols)
         *  @attention LEVEL 3
         */
        template<typename Function, typename ...Args>
        inline const Mask_view<T> col_ref_operation(Function function, Args ...arguments)const;

        /**
         * Apply function per row that returns ref to scalar, that is saved to and returns Mask_view of (rows, 1)
         * @attention LEVEL 3
         */
        template<typename Function, typename ...Args>
        inline Mask_view<T> row_ref_operation(Function function, Args ...arguments);

        /**
         *  Apply function per col that returns ref to scalar, that is saved to and returns Mask_view of (1, cols)
         *  @attention LEVEL 3
         */
        template<typename Function, typename ...Args>
        inline Mask_view<T> col_ref_operation(Function function, Args ...arguments);


        /**
         * Apply a calculation on rolling rows
         *  @attention LEVEL 3
         * if true uses openmp to parellize iterating
         */
        template<typename Function, typename ...Args>
        inline Tmx& apply_rolling(long long trail, bool use_openmp, Function function, Args ...arguments);

        /**
         * Apply a calculation on rolling rows
         *  @attention LEVEL 3
         * if true uses openmp to parellize iterating
         * returns (mx,r, first_iter? (bool)) to every function
         */
        template<typename Function, typename ...Args>
        inline Tmx& apply_rolling_echo(long long trail, bool use_openmp, Function function, Args ...arguments);

        //premade
        Tmx& rolling_sum(long long sum = 1);
        Tmx& rolling_mean(long long trail = 1);
        Tmx& rolling_std(long long trail = 1, double degree = 1);
        Tmx& rolling_var(long long trail = 1, double degree = 1);
        Tmx& rolling_median(long long trail = 1);
        Tmx& rolling_min(long long trail = 1);
        Tmx& rolling_max(long long trail = 1);
    };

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
        Matrix<T>& operator=(const mach::gpu::Gmx& gmx);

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
}//namespace
