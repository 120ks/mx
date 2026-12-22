#include "gmx_def.hpp"


__global__ void row_norm_kernel(float* mx, int rows, int cols, int degree, int start_col = 0, int total_cols = -1) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || cols <= 0) {
        return;
    }
    float* row_ptr = mx + static_cast<size_t>(row) * cols;
    if(total_cols<=0){
        total_cols = cols;
    }

    float sum = 0.0f;
    for(int col = start_col; col < total_cols; col++){
        sum += row_ptr[col];
    }
    float mean = sum / static_cast<float>(total_cols);

    float denom = static_cast<float>(total_cols - degree);
    float std = 0.0f;
    if(denom > 0.0f){
        float sq_diff_sum = 0.0f;

        for(int col = start_col; col < total_cols; col++){
            float diff = row_ptr[col] - mean;
            sq_diff_sum += diff * diff;
        }
        float variance = sq_diff_sum / denom;
        std = sqrtf(fmaxf(variance, 0.0f));
    }

    float inv_std = (std > 1e-8f) ? (1.0f / std) : 0.0f;

    for(int col = start_col; col < total_cols; col++){
        row_ptr[col] = (row_ptr[col] - mean) * inv_std;
    }
}


namespace mach::mx{

    void cuda_row_norm(Gmx &gmx, int degree){
        auto rows = gmx.get_rows();
        auto cols = gmx.get_cols();

        long long threads = 256;
        auto blocks = (rows + threads-1)/threads;
        row_norm_kernel<<<blocks, threads>>>(gmx.data(), rows, cols, degree);
    }

    void cuda_col_norm(Gmx &gmx, int degree){
        gmx.transpose();
        gmx.row_norm(degree);
        gmx.transpose();
    }

    void cuda_group_norm(Gmx& gmx, int groups, int degree){
        auto rows = gmx.get_rows();
        auto cols = gmx.get_cols();
        if(cols % groups != 0){
            throw std::invalid_argument("cols % groups must be 0");
        }
        if(cols < groups){
            throw std::invalid_argument("groups cant be more than cols");
        }
        auto per_group = cols / groups;

        long long threads = 256;
        auto blocks = (rows + threads-1)/threads;
        for(int g = 0; g<groups; g++){
            row_norm_kernel<<<blocks, threads>>>(gmx.data(), rows, cols, degree, g*per_group, per_group);
        }
    }
}