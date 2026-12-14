#include "gmx_copy.hpp"
#include <iostream>
#include "gmx.hpp"
#include "gmx_copy.hpp"
#include "matrix_view.hpp"
#include "mask_view.hpp"
#include "mach_gpu.hpp"
#include <cuda_runtime.h>

namespace mach
{   

    /**
     * @brief convert To gpu_matrix (Gmx) with auto gmx = matrix.G() flag, for speed during hot loops, 
     * convert back with matrix = gmx or if you expect dimensions to change use assign flag matrix.A() = gmx;
     */
    Gmx::Gmx(long long rows, long long cols)
    : m_rows{rows}
    , m_cols{cols}
    , m_total_alloc{rows*cols*static_cast<long long>(sizeof(float))}
    {   
        memory_pool();
        throw_if::empty(*this, "Gmx");
        check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), "failed malloc Gmx()"); 
    }

    Gmx::Gmx(Gmx&& other)noexcept
    : m_rows{other.m_rows}
    , m_cols{other.m_cols}
    , m_data{other.m_data}
    , m_total_alloc{other.m_total_alloc}
    {
        memory_pool();
        other.m_data = nullptr;
        other.m_rows = 0;
        other.m_cols = 0;
        other.m_total_alloc = 0;
        lifetime_table::no_data(other.m_gmx_id);
    }

    Gmx::Gmx(const Gmx& other)
    : m_rows{other.m_rows}
    , m_cols{other.m_cols}
    , m_data{nullptr}
    , m_total_alloc{other.m_total_alloc}
    {   
        memory_pool();
        if(other.m_data == nullptr){
            return;
        }
        throw_if::empty(*this, "Gmx");
        check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), 
                    "failed cuda mallo Gmx(&)");

        check_cuda(cudaMemcpyAsync(m_data, other.m_data, other.m_total_alloc, 
                    cudaMemcpyDeviceToDevice, cudaStreamPerThread), 
                    "failed cuda memcpy Gmx(&)");
    }


    template<typename Tmx, typename T>
    Gmx::Gmx(const Matrix_base<Tmx, T>& mxb)
    : m_rows{mxb.get_rows()}
    , m_cols{mxb.get_cols()}
    {   
        memory_pool();
        throw_if::empty(*this, "Gmx");
        m_total_alloc = m_rows*m_cols*sizeof(float);

        check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), 
                    "failed malloc gmx(mx)");
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), 
                    "cudaStreamSynchronize Gmx(mxb)");
        copy_host(*this, mxb);
    }


    Gmx::~Gmx(){
        if(m_data) {
            cudaFreeAsync(m_data, cudaStreamPerThread);
            m_data = nullptr;
        }
        lifetime_table::remove_id(m_gmx_id);
    }

    Gmx& Gmx::operator=(Gmx other){
        throw_if::not_same_dims(*this, other, "assigning different dims without assign flag .A() is prohibited");
        std::swap(m_rows, other.m_rows);
        std::swap(m_cols, other.m_cols);
        std::swap(m_total_alloc, other.m_total_alloc);
        std::swap(m_data, other.m_data);
        return *this;
    }   
    template<typename Tmx, typename T>
    Gmx& Gmx::operator=(const Matrix_base<Tmx, T> &mx){
        *this = mx.G();
        return *this;
    }

    Gmx& Gmx::operator=(float value){
        cuda_broadcast(*this, value, operation::equal);
        return *this;
    }

    long long Gmx::get_rows()const{
        return this->m_rows;
    }
    long long Gmx::get_cols()const{
        return this->m_cols;
    }
    long long Gmx::get_alloc()const{
        return this->m_total_alloc;
    }
    float* Gmx::data(){
        return m_data;
    }
    const float* Gmx::data()const{
        return m_data;
    }
    Gmx Gmx::matmul(const Gmx &gmx2){
        auto rows1 = this->get_rows();
        auto ks = this->get_cols();
        auto rows2 = gmx2.get_rows();
        auto cols2 = gmx2.get_cols();

        Gmx gmx3{rows1, cols2};
        cuda_matmul(*this, gmx2, gmx3);
        return gmx3;
    }

    Gmx& Gmx::transpose(){
        cuda_transpose(*this);
        return *this;
    }

    Gmx& Gmx::relu(float multiplier){
        cuda_relu(*this, multiplier);
        return *this;
    }

    Matrix<float> Gmx::X(){
        return {*this};
    }

    //operator for base = 
    template<typename Tmx, typename T>
    Tmx& Matrix_base<Tmx, T>::operator=(const Gmx& gmx){
        copy_device(*this, gmx);
        return static_cast<Tmx&>(*this);
    }

    Gmx& Gmx::rolling_sum(int trail){
        cuda_rolling_sum(*this, trail);
        std::cerr<<"here\n";
        return *this;
    }
    Gmx& Gmx::rolling_var(int trail, int degree){
        cuda_rolling_var(*this, trail, degree);
        return *this;
    }
    Gmx& Gmx::rolling_mean(int trail){
        cuda_rolling_mean(*this, trail);
        return *this;
    }
    Gmx& Gmx::rolling_std(int trail, int degree){
        cuda_rolling_std(*this, trail, degree);
        return *this;
    }
}

namespace mach{
    //PREDFINITIONS FOR FUNCTIONS
    class Gmx;
    template<typename> class Matrix;
    template<typename> class Matrix_view;
    template<typename> class Mask_view;


    template Gmx::Gmx(const Matrix_base<Matrix<double>, double>&);
    template Gmx::Gmx(const Matrix_base<Matrix_view<double>, double>&);
    template Gmx::Gmx(const Matrix_base<Mask_view<double>, double>&);

    template Gmx::Gmx(const Matrix_base<Matrix<float>, float>&);
    template Gmx::Gmx(const Matrix_base<Matrix_view<float>, float>&);
    template Gmx::Gmx(const Matrix_base<Mask_view<float>, float>&);

    template Gmx::Gmx(const Matrix_base<Matrix<bool>, bool>&);
    template Gmx::Gmx(const Matrix_base<Matrix_view<bool>, bool>&);
    template Gmx::Gmx(const Matrix_base<Mask_view<bool>, bool>&);

    template Gmx::Gmx(const Matrix_base<Matrix<int>, int>&);
    template Gmx::Gmx(const Matrix_base<Matrix_view<int>, int>&);
    template Gmx::Gmx(const Matrix_base<Mask_view<int>, int>&);

    template Gmx::Gmx(const Matrix_base<Matrix<char>, char>&);
    template Gmx::Gmx(const Matrix_base<Matrix_view<char>, char>&);
    template Gmx::Gmx(const Matrix_base<Mask_view<char>, char>&);

    template Gmx::Gmx(const Matrix_base<Matrix<long long>, long long>&);
    template Gmx::Gmx(const Matrix_base<Matrix_view<long long>, long long>&);
    template Gmx::Gmx(const Matrix_base<Mask_view<long long>, long long>&);

    template Gmx::Gmx(const Matrix_base<Matrix<size_t>, size_t>&);
    template Gmx::Gmx(const Matrix_base<Matrix_view<size_t>, size_t>&);
    template Gmx::Gmx(const Matrix_base<Mask_view<size_t>, size_t>&);

    // Gmx::operator=(const Matrix_base<Derived, T>&)
    template Gmx& Gmx::operator=(const Matrix_base<Matrix<double>, double>&);
    template Gmx& Gmx::operator=(const Matrix_base<Matrix_view<double>, double>&);
    template Gmx& Gmx::operator=(const Matrix_base<Mask_view<double>, double>&);

    template Gmx& Gmx::operator=(const Matrix_base<Matrix<float>, float>&);
    template Gmx& Gmx::operator=(const Matrix_base<Matrix_view<float>, float>&);
    template Gmx& Gmx::operator=(const Matrix_base<Mask_view<float>, float>&);

    template Gmx& Gmx::operator=(const Matrix_base<Matrix<bool>, bool>&);
    template Gmx& Gmx::operator=(const Matrix_base<Matrix_view<bool>, bool>&);
    template Gmx& Gmx::operator=(const Matrix_base<Mask_view<bool>, bool>&);

    template Gmx& Gmx::operator=(const Matrix_base<Matrix<int>, int>&);
    template Gmx& Gmx::operator=(const Matrix_base<Matrix_view<int>, int>&);
    template Gmx& Gmx::operator=(const Matrix_base<Mask_view<int>, int>&);

    template Gmx& Gmx::operator=(const Matrix_base<Matrix<char>, char>&);
    template Gmx& Gmx::operator=(const Matrix_base<Matrix_view<char>, char>&);
    template Gmx& Gmx::operator=(const Matrix_base<Mask_view<char>, char>&);

    template Gmx& Gmx::operator=(const Matrix_base<Matrix<long long>, long long>&);
    template Gmx& Gmx::operator=(const Matrix_base<Matrix_view<long long>, long long>&);
    template Gmx& Gmx::operator=(const Matrix_base<Mask_view<long long>, long long>&);

    template Gmx& Gmx::operator=(const Matrix_base<Matrix<size_t>, size_t>&);
    template Gmx& Gmx::operator=(const Matrix_base<Matrix_view<size_t>, size_t>&);
    template Gmx& Gmx::operator=(const Matrix_base<Mask_view<size_t>, size_t>&);

    // Matrix_base<Derived, T>::operator=(const Gmx&)
    template Matrix<double>& Matrix_base<Matrix<double>, double>::operator=(const Gmx&);
    template Matrix_view<double>& Matrix_base<Matrix_view<double>, double>::operator=(const Gmx&);
    template Mask_view<double>& Matrix_base<Mask_view<double>, double>::operator=(const Gmx&);

    template Matrix<float>& Matrix_base<Matrix<float>, float>::operator=(const Gmx&);
    template Matrix_view<float>& Matrix_base<Matrix_view<float>, float>::operator=(const Gmx&);
    template Mask_view<float>& Matrix_base<Mask_view<float>, float>::operator=(const Gmx&);

    template Matrix<bool>& Matrix_base<Matrix<bool>, bool>::operator=(const Gmx&);
    template Matrix_view<bool>& Matrix_base<Matrix_view<bool>, bool>::operator=(const Gmx&);
    template Mask_view<bool>& Matrix_base<Mask_view<bool>, bool>::operator=(const Gmx&);

    template Matrix<int>& Matrix_base<Matrix<int>, int>::operator=(const Gmx&);
    template Matrix_view<int>& Matrix_base<Matrix_view<int>, int>::operator=(const Gmx&);
    template Mask_view<int>& Matrix_base<Mask_view<int>, int>::operator=(const Gmx&);

    template Matrix<char>& Matrix_base<Matrix<char>, char>::operator=(const Gmx&);
    template Matrix_view<char>& Matrix_base<Matrix_view<char>, char>::operator=(const Gmx&);
    template Mask_view<char>& Matrix_base<Mask_view<char>, char>::operator=(const Gmx&);

    template Matrix<long long>& Matrix_base<Matrix<long long>, long long>::operator=(const Gmx&);
    template Matrix_view<long long>& Matrix_base<Matrix_view<long long>, long long>::operator=(const Gmx&);
    template Mask_view<long long>& Matrix_base<Mask_view<long long>, long long>::operator=(const Gmx&);

    template Matrix<size_t>& Matrix_base<Matrix<size_t>, size_t>::operator=(const Gmx&);
    template Matrix_view<size_t>& Matrix_base<Matrix_view<size_t>, size_t>::operator=(const Gmx&);
    template Mask_view<size_t>& Matrix_base<Mask_view<size_t>, size_t>::operator=(const Gmx&);
}