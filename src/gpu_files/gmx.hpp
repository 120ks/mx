#ifdef USE_CUDA
#pragma once
#include "matrix_exceptions.hpp"
#include <type_traits>
#include <mutex>

namespace mach::mx
{   
    template<typename>
    class Matrix;

    class Gmx;
    class gmx_assign_flag{
        friend class Gmx;
        Gmx* ptr{};

    public:
        gmx_assign_flag(Gmx& gmx) : ptr{&gmx}{}
        gmx_assign_flag(const gmx_assign_flag&) = delete;
        gmx_assign_flag(gmx_assign_flag&&) = delete;
        gmx_assign_flag& operator=(const gmx_assign_flag&) = delete;
        gmx_assign_flag& operator=(gmx_assign_flag&&) = delete;
        Gmx& operator=(Gmx gmx);
    };

    void matmul(const Gmx& mx1, const Gmx& mx2, Gmx& mx3);
    Gmx matmul(const Gmx& mx1, const Gmx& mx2);

    class Gmx{  

        friend class Matrix<float>;
        friend class gmx_assign_flag;
        friend void cuda_transpose(Gmx& mx);

    private:
        long long m_rows{0};
        long long m_cols{0};
        float* m_data{nullptr};
        long long m_total_alloc{0};

    public:
        mutable std::mutex m_mxt;
        Gmx(long long rows, long long cols);
        Gmx(Gmx&& other)noexcept;
        Gmx(const Gmx& other);
        Gmx(const Matrix<float>& mx);
        ~Gmx();

        Gmx& operator=(Gmx other);
        Gmx& operator=(float value);
        Gmx& operator=(const Matrix<float>& mx);

        long long get_rows()const;
        long long get_cols()const;
        long long get_alloc()const;
        float* data();
        const float* data()const;

        gmx_assign_flag A(){
            return *this;
        }
        Matrix<float> X()const;

        Gmx copy()const{
            return *this;
        }
        
        //standard pipeline

        Gmx& row_norm(int degree = 1);
        Gmx& col_norm(int degree = 1);
        Gmx& group_norm(int groups, int degree = 1);

        Gmx& relu(float multiplier = 0);
        Gmx& transpose();

        Gmx& operator+=(const Gmx &gmx2);
        Gmx& operator-=(const Gmx &gmx2);
        Gmx& operator*=(const Gmx &gmx2);
        Gmx& operator/=(const Gmx &gmx2);
        Gmx& operator+=(float val);
        Gmx& operator-=(float val);
        Gmx& operator*=(float val);
        Gmx& operator/=(float val);

        //templates

        template<typename T>
        Gmx(const Matrix<T>& mx);
        
        template<typename T>
        Gmx& operator=(const Matrix<T>& mx);

    };
    Gmx operator+(const Gmx& gmx1, const Gmx &gmx2);
    Gmx operator-(const Gmx& gmx1, const Gmx &gmx2);
    Gmx operator*(const Gmx& gmx1, const Gmx &gmx2);
    Gmx operator/(const Gmx& gmx1, const Gmx &gmx2);
    Gmx operator+(const Gmx& gmx1, float val);
    Gmx operator-(const Gmx& gmx1, float val);
    Gmx operator*(const Gmx& gmx1, float val);
    Gmx operator/(const Gmx& gmx1, float val);
} // namespace mach
#endif //USE_CUDA