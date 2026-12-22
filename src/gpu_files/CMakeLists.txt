add_library(GMX STATIC)
add_library(GMX::GMX ALIAS GMX)

set_target_properties(GMX PROPERTIES
    CUDA_ARCHITECTURES native
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED YES
)
#used for matmul, should be included if cuda_toolkit is active
target_link_libraries(GMX PUBLIC CUDA::cudart CUDA::cublas)
target_compile_definitions(GMX PUBLIC USE_CUDA)

target_include_directories(GMX PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_include_directories(GMX PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(GMX PUBLIC mx_headers::mx_headers)

#.cu files
target_sources(GMX 
    PRIVATE
    arithmetic.cu
    gmx_arithmetic_operators.cu
    gmx.cu
    matmul.cu
    memory_pool.cu
    relu.cu
    transpose.cu
    norm.cu
    copy_gmx.cu
)


