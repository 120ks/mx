#pragma once
#include "matrix_view.hpp"

//
//CREATING BOOLEANS
//
namespace mach::mx
{
    template<typename Tmx, typename T, typename R>
    requires (std::is_arithmetic_v<R>)
    Matrix<bool> make_mask(const Matrix_base<Tmx, T> &mxb1, const condition condition, const R &threshold)
    {   
        auto rows = mxb1.get_rows();
        auto cols = mxb1.get_cols();
        Matrix<bool> mask{rows, cols, false};
        auto N_threshold = threshold;

        #pragma omp parallel for collapse(2) schedule(static)
        for(long long row = 0 ; row<rows ; row++){
            for(long long col = 0 ; col<cols ; col++)
            {
                const auto &current_element = (mxb1(row, col));
                switch(condition)
                {   
                case(condition::IS_TRUE):   mask(row, col) = true; break;
                case(condition::IS_FALSE):  mask(row, col) = false; break;
                case(condition::OVER):      mask(row, col) = (current_element >  N_threshold); break;
                case(condition::OVER_OR):   mask(row, col) = (current_element >= N_threshold); break;
                case(condition::UNDER):     mask(row, col) = (current_element <  N_threshold); break;
                case(condition::UNDER_OR):  mask(row, col) = (current_element <= N_threshold); break;
                case(condition::IS) :       mask(row, col) = (current_element == N_threshold); break;
                case(condition::IS_NOT):    mask(row, col) = (current_element != N_threshold); break;
                }
            }
        }
        return mask;
    }
    template<typename Tmx, typename T, typename Rmx, typename R>
    Matrix<bool> make_mask(const Matrix_base<Tmx, T> &mxb1, const condition condition, const Matrix_base<Rmx, R> &mxb2)
    {   

        throw_if::not_same_dims(mxb1, mxb2, "make_mask");
        throw_if::no_data(mxb1, "make_mask");
        throw_if::no_data(mxb2, "make_mask");

        long long r1{mxb1.get_rows()};
        long long c1{mxb1.get_cols()};
        Matrix<bool> mask{r1, c1, false};

        #pragma omp parallel for collapse(2) schedule(static)
        for(long long r = 0 ; r<r1 ; r++){
            for(long long c = 0 ; c<c1 ; c++){
                const auto& mxb1_current = mxb1(r, c);
                const auto& mxb2_current = mxb2(r, c);

                switch(condition)
                {   
                case(condition::IS_TRUE):   mask(r, c) = true; break;
                case(condition::IS_FALSE):  mask(r, c) = false; break;
                case(condition::OVER):      mask(r, c) = (mxb1_current > mxb2_current); break;
                case(condition::OVER_OR):   mask(r, c) = (mxb1_current >= mxb2_current); break;
                case(condition::UNDER):     mask(r, c) = (mxb1_current < mxb2_current); break;
                case(condition::UNDER_OR):  mask(r, c) = (mxb1_current <= mxb2_current); break;
                case(condition::IS) :       mask(r, c) = (mxb1_current == mxb2_current); break;
                case(condition::IS_NOT):    mask(r, c) = (mxb1_current != mxb2_current); break;
                }
            }
        }
        return mask;
    }
}
