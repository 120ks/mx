#include "gmx.hpp"
#include "mach_gpu.hpp"
#include "matrix_subtypes.hpp"
namespace mach
{   
    void cuda_broadcast(Gmx& mx1, const Gmx& mx2, const mach::operation op);
    void cuda_broadcast(Gmx& mx1, float val, const mach::operation op);

    Gmx& Gmx::operator+=(const Gmx &gmx2){
        cuda_broadcast(*this, gmx2, operation::add);
        return *this;
    }

    Gmx& Gmx::operator-=(const Gmx &gmx2){
        cuda_broadcast(*this, gmx2, operation::substract);
        return *this;
    }

    Gmx& Gmx::operator*=(const Gmx &gmx2){
        cuda_broadcast(*this, gmx2, operation::multiply);
        return *this;
    }

    Gmx& Gmx::operator/=(const Gmx &gmx2){
        cuda_broadcast(*this, gmx2, operation::divide);
        return *this;
    }

    Gmx& Gmx::operator+=(float val){
        cuda_broadcast(*this, val, operation::add);
        return *this;
    }

    Gmx& Gmx::operator-=(float val){
        cuda_broadcast(*this, val, operation::substract);
        return *this;
    }

    Gmx& Gmx::operator*=(float val){
        cuda_broadcast(*this, val, operation::multiply);
        return *this;
    }

    Gmx& Gmx::operator/=(float val){
        cuda_broadcast(*this, val, operation::divide);
        return *this;
    }

    //binary
    Gmx operator+(const Gmx& gmx1, const Gmx &gmx2){
        Gmx gmx3 = gmx1;
        cuda_broadcast(gmx3, gmx2, operation::add);
        return gmx3;
    }

    Gmx operator-(const Gmx& gmx1, const Gmx &gmx2){
        Gmx gmx3 = gmx1;
        cuda_broadcast(gmx3, gmx2, operation::substract);
        return gmx3;
    }

    Gmx operator*(const Gmx& gmx1, const Gmx &gmx2){
        Gmx gmx3 = gmx1;
        cuda_broadcast(gmx3, gmx2, operation::multiply);
        return gmx3;
    }

    Gmx operator/(const Gmx& gmx1, const Gmx &gmx2){
        Gmx gmx3 = gmx1;
        cuda_broadcast(gmx3, gmx2, operation::divide);
        return gmx3;
    }

    Gmx operator+(const Gmx& gmx1, float val){
        Gmx gmx2 = gmx1;
        cuda_broadcast(gmx2, val, operation::add);
        return gmx2;
    }

    Gmx operator-(const Gmx& gmx1, float val){
        Gmx gmx2 = gmx1;
        cuda_broadcast(gmx2, val, operation::substract);
        return gmx2;
    }

    Gmx operator*(const Gmx& gmx1, float val){
        Gmx gmx2 = gmx1;
        cuda_broadcast(gmx2, val, operation::multiply);
        return gmx2;
    }

    Gmx operator/(const Gmx& gmx1, float val){
        Gmx gmx2 = gmx1;
        cuda_broadcast(gmx2, val, operation::divide);
        return gmx2;
    }
} // namespace mach
