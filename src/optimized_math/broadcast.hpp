#pragma once


#include "matrix_exceptions.hpp"
#include <cmath>
#include <type_traits>
#include <algorithm>
#include <functional>
#include <cstring>
#include "micros_ps.hpp"
#include "micros_pd.hpp"
#include "mach_gpu.hpp"

namespace mach
{   
    template<typename Tmx, typename T, typename Rmx, typename R>
    void broadcast(Matrix_base<Tmx, T>& mxb1, const Matrix_base<Rmx, R>& mxb2, const operation op)
    {
        auto rows1{mxb1.get_rows()}, rows2{mxb2.get_rows()};
        auto cols1{mxb1.get_cols()}, cols2{mxb2.get_cols()};
        if(!broadcastable(mxb1,mxb2)){
            throw mach::dimension_mismatch(mxb1,mxb2,"broadcast");
        }
        if(same_dims(mxb1, mxb2) && mxb1.begin() && mxb2.begin()){
            if(op == operation::equal){
                if constexpr(std::is_same_v<R, T> && std::is_trivially_copyable_v<T>){
                    std::memcpy(mxb1.begin(), mxb2.begin(), sizeof(T)*rows2*cols2);
                    return;
                }
            }
            direct_broadcast(mxb1.begin(), mxb1.end(), mxb2.begin(), op);
            return;
        }
        //if nothing else, use tile
        if(divisible(mxb1, mxb2))
        {
            tile_broadcast(mxb1, mxb2, op);
            return;
        }
    }
    template<typename Tmx, typename T, typename R>
    requires (std::is_arithmetic_v<R>)
    void broadcast(Matrix_base<Tmx, T> &mxb1, const R &value, const operation op)
    {
        auto rows1{mxb1.get_rows()};
        auto cols1{mxb1.get_cols()};
        if(mxb1.begin()){
            if(op == operation::equal){
                std::fill(mxb1.begin(), mxb1.end(), static_cast<T>(value));
                return;
            }
            direct_broadcast(mxb1.begin(), mxb1.end(), value, op);
            return;
        }
        tile_broadcast(mxb1, value, op);
        return;
    }
    //
    //R value broadcasting
    //
    template<typename Tmx, typename T, typename Rmx, typename R>
    Matrix<T> broadcast(Matrix_base<Tmx, T> &&mxb1, const Matrix_base<Rmx, R> &mxb2, const operation op)
    {   
        broadcast(mxb1, mxb2, op);
        return {std::move(mxb1)};
    }

    template<typename Tmx, typename T, typename R>
    requires (std::integral<R> || std::floating_point<R>)
    Matrix<T> broadcast(Matrix_base<Tmx, T> &&mxb1, const R &value, const operation op)
    {   
        broadcast(mxb1, value, op);
        return {std::move(mxb1)};
    }
}
//
//BROADCAST
//



namespace mach
{   
    template<typename T, typename R>
    inline void direct_broadcast(T* __restrict begin1, T* __restrict end1, const R* __restrict begin2, const operation op){ 
        
        auto length = static_cast<long long>(end1-begin1);
        
        switch(op){
        case(operation::add): std::transform(begin1, end1, begin2, begin1, std::plus<>{}); return;
        case(operation::substract): std::transform(begin1, end1, begin2, begin1, std::minus<>{}); return;
        case(operation::multiply): std::transform(begin1, end1, begin2, begin1, std::multiplies<>{}); return;
        case(operation::divide): std::transform(begin1, end1, begin2, begin1, std::divides<>{}); return;
        case(operation::equal): std::copy(begin2, begin2 + length, begin1); return; //handled with memcpy if called with broadcast and T = R
        }
    }

    template<typename T, typename R>
    requires (!std::is_pointer_v<R>)
    inline void direct_broadcast(T* __restrict begin1, T* __restrict end1, const R val, const operation op){
        const T value = static_cast<T>(val);
        switch(op){
        case(operation::add): std::transform(begin1, end1, begin1, [val](T x){return x + val;}); return;
        case(operation::substract): std::transform(begin1, end1, begin1, [val](T x){return x - val;}); return;
        case(operation::multiply): std::transform(begin1, end1, begin1, [val](T x){return x * val;}); return;
        case(operation::divide): std::transform(begin1, end1, begin1, [val](T x){return x / val;}); return;
        case(operation::equal): std::fill(begin1, end1, static_cast<T>(value)); return;
        }
    }
}

//
//BROADCAST OPERATIONS
//
namespace mach
{    
    template<typename Tmx, typename T, typename Rmx, typename R>
    void tile_broadcast(Matrix_base<Tmx, T> &mxb1, const Matrix_base<Rmx, R> &mxb2, const operation op)
    {   

        auto rows1{mxb1.get_rows()}, rows2{mxb2.get_rows()};
        auto cols1{mxb1.get_cols()}, cols2{mxb2.get_cols()};

        if((rows1 == 0) || (cols1 == 0)) {return;}
        if((rows2 == 0) || (cols2 == 0)) {return;}

        long long max_row{std::max(rows1, rows2)};
        long long max_col{std::max(cols1, cols2)};
        
        bool thread_safe = (rows1>=rows2) && (cols1>=cols2);

        #pragma omp parallel for collapse(2) schedule(static) if((max_row*max_col >= 512*512)&&thread_safe)
        for(long long r = 0 ; r<max_row ; r++){  
            long long mx1_row = r % rows1;
            long long mx2_row = r % rows2; 
            for(long long c = 0 ; c<max_col ; c++){
                long long mx1_col = c % cols1;
                long long mx2_col = c % cols2;
                T& m1 = mxb1(mx1_row, mx1_col);
                const T m2 = static_cast<T>(mxb2(mx2_row, mx2_col));
                switch(op){
                case(operation::multiply)   : m1 *= m2;break;
                case(operation::divide)     : m1 = ((m2 == 0)? std::numeric_limits<T>::quiet_NaN(): m1 / m2); break; //0 if int
                case(operation::add)        : m1 += m2;break;
                case(operation::substract)  : m1 -= m2;break;
                case(operation::equal)      : m1 = m2;break;
                }
            }
        }
    }
    

    template<typename Tmx, typename T, typename R>
    requires (std::integral<R> || std::floating_point<R>)
    void tile_broadcast(Matrix_base<Tmx, T> &mxb1, const R val, const operation op)
    {   
        if((mxb1.get_rows() == 0) || (mxb1.get_cols() == 0)) {return;}

        if(op == operation::divide){
            if(val == 0) {
                throw std::runtime_error("division by 0");
            }
        }
        auto max_row = mxb1.get_rows();
        auto max_col = mxb1.get_cols();

        const T value = static_cast<T>(val);

        #pragma omp parallel for collapse(2) schedule(static) if(max_row*max_col >= 512*512) 
        for(long long r = 0 ; r<max_row ; r++){  
            for(long long c = 0 ; c<max_col ; c++){
                auto& m1 = mxb1(r, c);
                switch(op){
                case(operation::multiply)   : m1 *= value;break;
                case(operation::divide)     : m1 /= value;break;
                case(operation::add)        : m1 += value;break;
                case(operation::substract)  : m1 -= value;break;
                case(operation::equal)      : m1 = value;break;
                }
            }
        }
    }
}

