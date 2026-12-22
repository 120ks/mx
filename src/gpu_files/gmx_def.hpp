#pragma once

#include "matrix.hpp"
#include "gmx.hpp"

namespace mach::mx{
    template<typename T>
    Gmx::Gmx(const Matrix<T>& mx)
    : Gmx(Matrix<float>(mx))
    {}

    template<typename T>
    Gmx& Gmx::operator=(const Matrix<T>& mx){
        Matrix<float> mxf = mx;
        *this = mxf;
        return *this;
    }
}