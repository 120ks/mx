#ifdef USE_CUDA
#include "gmx_def.hpp"
#include "matrix_subtypes.hpp"
namespace mach::mx
{   
    void cuda_broadcast(Gmx& mx1, const Gmx& mx2, const mach::mx::operation op);
    void cuda_broadcast(Gmx& mx1, float val, const mach::mx::operation op);

    Gmx& Gmx::operator+=(const Gmx &gmx2){
        cuda_broadcast(*this, gmx2, operation::ADD);
        return *this;
    }

    Gmx& Gmx::operator-=(const Gmx &gmx2){
        cuda_broadcast(*this, gmx2, operation::SUBTRACT);
        return *this;
    }

    Gmx& Gmx::operator*=(const Gmx &gmx2){
        cuda_broadcast(*this, gmx2, operation::MULTIPLY);
        return *this;
    }

    Gmx& Gmx::operator/=(const Gmx &gmx2){
        cuda_broadcast(*this, gmx2, operation::DIVIDE);
        return *this;
    }

    Gmx& Gmx::operator+=(float val){
        cuda_broadcast(*this, val, operation::ADD);
        return *this;
    }

    Gmx& Gmx::operator-=(float val){
        cuda_broadcast(*this, val, operation::SUBTRACT);
        return *this;
    }

    Gmx& Gmx::operator*=(float val){
        cuda_broadcast(*this, val, operation::MULTIPLY);
        return *this;
    }

    Gmx& Gmx::operator/=(float val){
        cuda_broadcast(*this, val, operation::DIVIDE);
        return *this;
    }

    //binary
    Gmx operator+(const Gmx& gmx1, const Gmx &gmx2){
        Gmx gmx3 = gmx1;
        cuda_broadcast(gmx3, gmx2, operation::ADD);
        return gmx3;
    }

    Gmx operator-(const Gmx& gmx1, const Gmx &gmx2){
        Gmx gmx3 = gmx1;
        cuda_broadcast(gmx3, gmx2, operation::SUBTRACT);
        return gmx3;
    }

    Gmx operator*(const Gmx& gmx1, const Gmx &gmx2){
        Gmx gmx3 = gmx1;
        cuda_broadcast(gmx3, gmx2, operation::MULTIPLY);
        return gmx3;
    }

    Gmx operator/(const Gmx& gmx1, const Gmx &gmx2){
        Gmx gmx3 = gmx1;
        cuda_broadcast(gmx3, gmx2, operation::DIVIDE);
        return gmx3;
    }

    Gmx operator+(const Gmx& gmx1, float val){
        Gmx gmx2 = gmx1;
        cuda_broadcast(gmx2, val, operation::ADD);
        return gmx2;
    }

    Gmx operator-(const Gmx& gmx1, float val){
        Gmx gmx2 = gmx1;
        cuda_broadcast(gmx2, val, operation::SUBTRACT);
        return gmx2;
    }

    Gmx operator*(const Gmx& gmx1, float val){
        Gmx gmx2 = gmx1;
        cuda_broadcast(gmx2, val, operation::MULTIPLY);
        return gmx2;
    }

    Gmx operator/(const Gmx& gmx1, float val){
        Gmx gmx2 = gmx1;
        cuda_broadcast(gmx2, val, operation::DIVIDE);
        return gmx2;
    }
} // namespace mach
#endif //USE_CUDA