#pragma once 
#include "matrix_subtypes.hpp"
#include "matrix_exceptions.hpp"
#include <cuda_runtime.h>

//fowrwards

#ifdef USE_CUDA
namespace mach {
    template<typename T> 
    class Matrix;
}


namespace mach::gpu
{      
    class Gmx{  
        template<typename>
        friend class Matrix;

    private:
        long long m_rows{};
        long long m_cols{};
        float* m_data{nullptr};
        long long m_total_alloc{};

    public:
        Gmx(long long rows, long long cols, float val = float{});
        Gmx(Gmx&& other)noexcept;
        Gmx(const Gmx& other);


        template<typename R>
        Gmx(const Matrix<R>& mx);
        ~Gmx();
        Gmx& operator=(Gmx other);

        template<typename R>
        Gmx& operator=(const Matrix<R>& mx);
        long long get_rows()const;
        long long get_cols()const;
        long long get_alloc()const;
        float* data();
        const float* data()const;
        Gmx matmul(const Gmx bmx2);
        Gmx& transpose();

        Gmx& Relu(float multiplier = 0);
        Gmx& operator+=(const Gmx& gmx);
        Gmx& operator-=(const Gmx& gmx);
        Gmx& operator*=(const Gmx& gmx);
        Gmx& operator/=(const Gmx& gmx);
    };

    Gmx operator+(const Gmx& gmx1, const Gmx& gmx2);
    Gmx operator-(const Gmx& gmx1, const Gmx& gmx2);
    Gmx operator*(const Gmx& gmx1, const Gmx& gmx2);
    Gmx operator/(const Gmx& gmx1, const Gmx& gmx2);

    void cuda_matmul(const Gmx& mx1, const Gmx& mx2, Gmx& mx3);

    void cuda_transpose(Gmx& mx);

    void cuda_broadcast(Gmx& mx1, const Gmx& mx2, const mach::operation op);

    void cuda_Relu(Gmx& mx1, float multiplier = 0);

    static bool memory_pool_exists = false; //TODO: make into implicit object, friend funtion memory_pool, and operator bool() returns this val
    void memory_pool(); //CALL THIS ONCE PER START //or call and return if already called



} // namespace mach::gpu
#endif