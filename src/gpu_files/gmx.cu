#ifdef USE_CUDA
#include <iostream>
#include "gmx_def.hpp"
#include <cuda_runtime.h>

namespace mach::mx
{   
    //FUNCTIONS
    void cuda_transpose(Gmx& mx);
    void cuda_relu(Gmx& mx1, float multiplier = 0);
    void cuda_broadcast(Gmx& mx1, float val, const mach::mx::operation op);
    void cuda_broadcast(Gmx& mx1, const Gmx& mx2, const mach::mx::operation op);
    void memory_pool();
    void sqrt(Gmx&);
    void cuda_row_norm(Gmx& gmx, int degree);
    void cuda_col_norm(Gmx& gmx, int degree);
    void cuda_group_norm(Gmx& gmx, int groups, int degree);
    void copy_device(Matrix<float> &mx, const Gmx &gmx);
    void copy_host(Gmx &gmx, const Matrix<float> &mx);

    void check_cuda(cudaError_t err, const char* msg){
        if(err != cudaSuccess){
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    }
    //GMX define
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
        throw_if::empty(other, "Gmx");
        check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), 
                    "failed cuda mallo Gmx(&)");

        check_cuda(cudaMemcpyAsync(m_data, other.m_data, other.m_total_alloc, 
                    cudaMemcpyDeviceToDevice, cudaStreamPerThread), 
                    "failed cuda memcpy Gmx(&)");
    }

    Gmx::Gmx(const Matrix<float>& mx)
    : m_rows{mx.get_rows()}
    , m_cols{mx.get_cols()}
    {   
        memory_pool();
        throw_if::empty(mx, "mx");
        m_total_alloc = m_rows*m_cols*sizeof(float);

        check_cuda(cudaMallocAsync(&m_data, m_total_alloc, cudaStreamPerThread), 
                    "failed malloc gmx(mx)");
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), 
                    "cudaStreamSynchronize Gmx(mxb)");
        copy_host(*this, mx);
    }
    Gmx::~Gmx(){
        if(m_data) {
            cudaFreeAsync(m_data, cudaStreamPerThread);
            m_data = nullptr;
        }
    }
    Gmx& Gmx::operator=(Gmx other){
        throw_if::not_same_dims(*this, other, "assigning different dims without assign flag .A() is prohibited");
        std::swap(m_rows, other.m_rows);
        std::swap(m_cols, other.m_cols);
        std::swap(m_total_alloc, other.m_total_alloc);
        std::swap(m_data, other.m_data);
        return *this;
    }   

    Gmx& Gmx::operator=(const Matrix<float> &mx){
        *this = mx.G();
        return *this;
    }

    Gmx& Gmx::operator=(float value){
        cuda_broadcast(*this, value, operation::EQUAL);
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

    Gmx& Gmx::transpose(){
        cuda_transpose(*this);
        return *this;
    }

    Gmx& Gmx::relu(float multiplier){
        cuda_relu(*this, multiplier);
        return *this;
    }

    Matrix<float> Gmx::X()const{
        Matrix<float> mx{m_rows, m_cols};
        copy_device(mx, *this);
        return mx;
    }

    Gmx& Gmx::row_norm(int degree){
        cuda_row_norm(*this, degree);
        return *this;
    }

    Gmx& Gmx::col_norm(int degree){
        cuda_col_norm(*this, degree);
        return *this;
    }

    Gmx& Gmx::group_norm(int groups, int degree){
        cuda_group_norm(*this, groups, degree);
        return *this;
    }
}
#endif //USE_CUDA