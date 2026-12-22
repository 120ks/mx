#pragma once
#include "non_member_functions.hpp"

namespace mach::mx
{
    template<typename Tmx, typename T>
    template<typename Rmx, typename R, typename U>>
    inline U Matrix_base<Tmx, T>::cross_entropy_loss(const Matrix_base<Rmx, R>& target)const{
        auto rows = this->get_rows();
        auto cols = this->get_cols();
        const auto& mx = *this;
        throw_if::not_same_dims(mx, target);
        throw_if::empty(mx);

        auto prediction = mx.apply_mask(target>=0.99);
        return static_cast<U>(prediction - target.max());
    }
} // namespace mach
