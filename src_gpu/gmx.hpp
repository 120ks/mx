#pragma once
#include "lifetime_table.hpp"
#include <type_traits>
#include <mutex>

namespace mach
{   
    class Gmx;
    template<typename, typename>
    class Matrix_base;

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
        template<typename Tmx, typename T>
        Gmx& operator=(const Matrix_base<Tmx, T> &mxb);
    };

    template<typename, typename>
    class Matrix_base;

    template<typename>
    class Matrix;

    class Gmx{  
        template<typename, typename>
        friend class Matrix_base;

        friend class gmx_assign_flag;

    private:
        long long m_rows{0};
        long long m_cols{0};
        float* m_data{nullptr};
        long long m_total_alloc{0};
        long long m_gmx_id{lifetime_table::get_new_id()};

    public:
        mutable std::mutex m_mxt;
        Gmx(long long rows, long long cols);
        Gmx(Gmx&& other)noexcept;
        Gmx(const Gmx& other);


        template<typename Tmx, typename T>
        Gmx(const Matrix_base<Tmx, T>& mxb);


        ~Gmx();
        Gmx& operator=(Gmx other);
        Gmx& operator=(float value);

        template<typename Tmx, typename T>
        Gmx& operator=(const Matrix_base<Tmx, T>& mx);

        long long get_rows()const;
        long long get_cols()const;
        long long get_alloc()const;
        float* data();
        const float* data()const;
        Gmx matmul(const Gmx& gmx2);
        Gmx& transpose();

        Gmx& relu(float multiplier = 0);

        Gmx& operator+=(const Gmx &gmx2);
        Gmx& operator-=(const Gmx &gmx2);
        Gmx& operator*=(const Gmx &gmx2);
        Gmx& operator/=(const Gmx &gmx2);
        Gmx& operator+=(float val);
        Gmx& operator-=(float val);
        Gmx& operator*=(float val);
        Gmx& operator/=(float val);

        operator bool()const{
            return lifetime_table::check_id(m_gmx_id);
        }

        long long get_gen()const{
            return lifetime_table::get_gen(m_gmx_id);
        }

        long long get_id()const{
            return m_gmx_id;
        }

        gmx_assign_flag A(){
            return *this;
        }
        Matrix<float> X();

        Gmx& G(){
            return *this;
        }
        const Gmx& G()const{
            return *this;
        }
        const Gmx copy()const{
            return *this;
        }

        Gmx& rolling_sum(int trail);
        Gmx& rolling_mean(int trail);
        Gmx& rolling_var(int trail, int degree = 1);
        Gmx& rolling_std(int trail, int degree = 1);


        friend void cuda_transpose(Gmx& mx); //make this use lifetime table on assigning back to update gen
    };

    //TODO: make all operations so that if for example gmx + mxb, then converts to mxb -> gmx2 and operation works like normal
    Gmx operator+(const Gmx& gmx1, const Gmx &gmx2);
    Gmx operator-(const Gmx& gmx1, const Gmx &gmx2);
    Gmx operator*(const Gmx& gmx1, const Gmx &gmx2);
    Gmx operator/(const Gmx& gmx1, const Gmx &gmx2);
    Gmx operator+(const Gmx& gmx1, float val);
    Gmx operator-(const Gmx& gmx1, float val);
    Gmx operator*(const Gmx& gmx1, float val);
    Gmx operator/(const Gmx& gmx1, float val);
} // namespace mach
