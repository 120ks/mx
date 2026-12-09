#include "mach_gpu.hpp"
#include "matrix.hpp"
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/functional.h>

namespace mach::gpu
{       

    //error check
    inline void check_cuda(cudaError_t err, const char* msg) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    }

    /**
     * @brief convert To gpu_matrix (Gmx) with auto gmx = matrix.G() flag, for speed during hot loops, 
     * convert back with matrix = gmx or if you expect dimensions to change use assign flag matrix.A() = gmx;
     */
    Gmx::Gmx(long long rows, long long cols, float val)
    : m_rows{rows}
    , m_cols{cols}
    , m_total_alloc{rows*cols*static_cast<long long>(sizeof(float))}
    {   
        memory_pool();

        if(rows < 0 || cols < 0){
            throw dimension_mismatch("rows or cols cant be negative Gmx()");
        }
        if(rows == 0 || cols == 0){
            return;
        }
        check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), "failed malloc Gmx()"); 
        check_cuda(cudaMemsetAsync(m_data, val, m_total_alloc, cudaStreamPerThread), "failed Memset Gmx()");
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
    }

    Gmx::Gmx(const Gmx& other)
    : m_rows{other.m_rows}
    , m_cols{other.m_cols}
    , m_data{other.m_data}
    , m_total_alloc{other.m_total_alloc}
    {   
        memory_pool();
        if(other.m_data == nullptr){
            return;
        }
        if(other.m_rows>0 || other.m_cols > 0){
            return;
        }
        check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), "failed cuda mallo Gmx(&)");
        check_cuda(cudaMemcpyAsync(m_data, other.m_data, other.m_total_alloc, cudaMemcpyDeviceToDevice, cudaStreamPerThread), "failed cuda memcpy Gmx(&)");
    }
    template<typename R>
    Gmx::Gmx(const Matrix<R>& mx)
    : m_rows{mx.get_rows()}
    , m_cols{mx.get_cols()}
    {
        memory_pool();
        if(m_rows<0 || m_cols<0){
            throw dimension_mismatch("rows or cols cant be under 0 Gmx(mx)");
        }
        m_total_alloc = m_rows*m_cols*sizeof(float);
        if(m_rows == 0 || m_cols == 0){
            return;
        }

        if constexpr(std::is_same_v<R, float>){
            check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), "failed malloc gmx(mx)");
            check_cuda(cudaMemcpyAsync(m_data, mx.begin(), m_total_alloc, cudaMemcpyHostToDevice, cudaStreamPerThread), "Memcpy operator= gmx");
            return;
        }
        auto alloc = this->m_rows * this->m_cols;
        auto host_ptr = std::make_unique<float[]>(alloc);
        std::copy(mx.begin(), mx.end(), host_ptr.get());
        
        check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), "failed malloc gmx(mx)");
        check_cuda(cudaMemcpyAsync(m_data, host_ptr.get(), m_total_alloc, cudaMemcpyHostToDevice, cudaStreamPerThread), "Memcpy operator= gmx");
    }


    Gmx::~Gmx(){
        if(m_data){
            cudaFree(m_data);
            m_data = nullptr;
        }
    }

    Gmx& Gmx::operator=(Gmx other){
        std::swap(m_rows, other.m_rows);
        std::swap(m_cols, other.m_cols);
        std::swap(m_total_alloc, other.m_total_alloc);
        std::swap(m_data, other.m_data);
        return *this;
    }
    template<typename R>
    Gmx& Gmx::operator=(const Matrix<R>& mx){
        if(!(m_rows == mx.get_rows() && m_cols == mx.get_cols())){
            throw dimension_mismatch("Gmx operator=(const Matrix<R>&");
        }
        
        if(m_total_alloc>0){
            if constexpr(std::is_same_v<R, float>){
                check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), "failed malloc gmx(mx)");
                check_cuda(cudaMemcpyAsync(m_data, mx.begin(), m_total_alloc, cudaMemcpyHostToDevice, cudaStreamPerThread), "Memcpy operator= gmx");
                return *this;
            }   
            auto alloc = this->m_rows * this->m_cols;
            auto host_ptr = std::make_unique<float[]>(alloc);
            std::copy(mx.begin(), mx.end(), host_ptr.get());
            
            check_cuda(cudaMemcpyAsync(m_data, host_ptr.get(), m_total_alloc,cudaMemcpyHostToDevice, cudaStreamPerThread), "Memcpy operator= gmx");
        }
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
    Gmx Gmx::matmul(const Gmx bmx2){
        auto rows1 = this->get_rows();
        auto ks = this->get_cols();
        auto rows2 = bmx2.get_rows();
        auto cols2 = bmx2.get_cols();

        if(ks != rows2){
            throw dimension_mismatch("matmul ks = rows2");
        }
        Gmx bmx3{rows1, cols2, 0};
        cuda_matmul(*this, bmx2, bmx3); 
        return bmx3;
    }

    Gmx& Gmx::transpose(){
        cuda_transpose(*this);
        return *this;
    }

    Gmx& Gmx::Relu(float multiplier){
        cuda_Relu(*this, multiplier);
        return *this;
    }


    Gmx& Gmx::operator+=(const Gmx& gmx){
        cuda_broadcast(*this, gmx, operation::add);
        return *this;
    }
    Gmx& Gmx::operator-=(const Gmx& gmx){
        cuda_broadcast(*this, gmx, operation::substract);
        return *this;
    }
    Gmx& Gmx::operator*=(const Gmx& gmx){
        cuda_broadcast(*this, gmx, operation::multiply);
        return *this;
    }
    Gmx& Gmx::operator/=(const Gmx& gmx){
        cuda_broadcast(*this, gmx, operation::divide);
        return *this;
    }

    Gmx operator+(const Gmx& gmx1, const Gmx& gmx2){
        Gmx gmx3 = gmx1;
        return gmx3 += gmx2;
    }
    Gmx operator-(const Gmx& gmx1, const Gmx& gmx2){
        Gmx gmx3 = gmx1;
        return gmx3 -= gmx2;
    }
    Gmx operator*(const Gmx& gmx1, const Gmx& gmx2){
        Gmx gmx3 = gmx1;
        return gmx3 *= gmx2;
    }
    Gmx operator/(const Gmx& gmx1, const Gmx& gmx2){
        Gmx gmx3 = gmx1;
        return gmx3 /= gmx2;
    }









    //PREDFINITIONS FOR FUNCTIONS
    template Gmx::Gmx(const Matrix<float>&);
    template Gmx::Gmx(const Matrix<double>&);
    template Gmx::Gmx(const Matrix<int>&);
    template Gmx::Gmx(const Matrix<bool>&);
    template Gmx::Gmx(const Matrix<long long>&);
    template Gmx::Gmx(const Matrix<size_t>&);
    template Gmx::Gmx(const Matrix<char>&);

    template Gmx& Gmx::operator=(const Matrix<float>&);
    template Gmx& Gmx::operator=(const Matrix<double>&);
    template Gmx& Gmx::operator=(const Matrix<int>&);
    template Gmx& Gmx::operator=(const Matrix<bool>&);
    template Gmx& Gmx::operator=(const Matrix<long long>&);
    template Gmx& Gmx::operator=(const Matrix<size_t>&);
    template Gmx& Gmx::operator=(const Matrix<char>&);
}
 // namespace mach::gpu


namespace mach{
    template<typename T>
    Matrix<T>& Matrix<T>::operator=(const mach::gpu::Gmx& bmx){
        if(!(this->rows == bmx.get_rows() && this->cols == bmx.get_cols())){
            throw dimension_mismatch("Matrix operator=(const Gmx<R>&");
        }
        auto alloc = this->rows * this->cols;
        if constexpr(std::is_same_v<T, float>){
            mach::gpu::check_cuda(cudaMemcpyAsync(this->begin(), bmx.data(), alloc*sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread), 
                    "Matrix operator=(const Gmx<R>&");

            return *this;
        }
        auto host_ptr = std::make_unique<float[]>(alloc);

        mach::gpu::check_cuda(cudaMemcpyAsync(host_ptr.get(), bmx.data(), alloc*sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread), 
                    "Matrix operator=(const Gmx<R>&");
                    
        std::copy(host_ptr.get(), host_ptr.get() + alloc, this->begin());
        return *this;
    }

    template mach::Matrix<float>& mach::Matrix<float>::operator=(const mach::gpu::Gmx&);
    template mach::Matrix<double>& mach::Matrix<double>::operator=(const mach::gpu::Gmx&);
    template mach::Matrix<int>& mach::Matrix<int>::operator=(const mach::gpu::Gmx&);
    template mach::Matrix<bool>& mach::Matrix<bool>::operator=(const mach::gpu::Gmx&);
    template mach::Matrix<long long>& mach::Matrix<long long>::operator=(const mach::gpu::Gmx&);
    template mach::Matrix<size_t>& mach::Matrix<size_t>::operator=(const mach::gpu::Gmx&);
    template mach::Matrix<char>& mach::Matrix<char>::operator=(const mach::gpu::Gmx&);

}
