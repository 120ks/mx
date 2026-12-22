#pragma once
#include "matrix_exceptions.hpp"
#include "matrix_base.hpp"

namespace mach::mx
{
    template<typename MX1, typename MX2>
    auto& mx_max(const MX1& mx1, const MX2& mx2){
        throw_if::no_min_max(mx1, mx2, "mx_max");

        return (mx1.get_rows() >= mx2.get_rows())? mx1: mx2; 
    }

    template<typename MX1, typename MX2>
    auto& mx_min(const MX1& mx1, const MX2& mx2){
        throw_if::no_min_max(mx1, mx2, "mx_min");

        return (mx1.get_rows() <= mx2.get_rows())? mx1: mx2; 
    }

    template<typename MX1, typename MX2>
    bool same_dims(const MX1& mx1, const MX2& mx2)
    {
        return (mx1.get_rows() == mx2.get_rows()) && (mx1.get_cols() == mx2.get_cols());
    }
    
    template<typename MX1, typename MX2>
    bool divisible(const MX1& mx1, const MX2& mx2)
    {
        auto rows1 = mx1.get_rows();
        auto cols1 = mx1.get_cols();
        auto rows2 = mx2.get_rows();
        auto cols2 = mx2.get_cols();

        return (rows1 % rows2 == 0) && (cols1 % cols2 == 0);
    }

    template<typename MX1, typename MX2>
    bool larger_or_same(const MX1& mx1, const MX2& mx2){
        return (mx1.get_rows()>=mx2.get_rows()) && (mx1.get_cols()>=mx2.get_cols());
    }
    
    template<typename MX1>
    bool row_or_col_is(const MX1& mx1, const long long target){
        return ((mx1.get_rows() == target) || (mx1.get_cols() == target));
    }

    template<typename Tmx, typename T>
    bool has_zero(const Matrix_base<Tmx, T> &mxb1)
    {   
        auto r1{mxb1.get_rows()};
        auto c1{mxb1.get_cols()};

        for(long long r = 0 ; r<r1 ; r++){
            for(long long c = 0 ; c<c1 ; c++){
                if(mxb1(r, c) == 0){return true;}
            }
        }
        return false;
    }
} // namespace mach
