cmake_minimum_required(VERSION 3.24)
project(matrix_lib LANGUAGES CXX)

set(OSBitness 32)
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(OSBitness 64)
endif()

add_executable(matrix_lib 
    main.cpp
)

set_target_properties(matrix_lib PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO
)

find_package(OpenMP REQUIRED)
target_link_libraries(matrix_lib PRIVATE OpenMP::OpenMP_CXX)

# no throw check cuda toolkit
include(CheckLanguage)
check_language(CUDA)
find_package(CUDAToolkit QUIET)

if(CMAKE_CUDA_COMPILER AND CUDAToolkit_FOUND)
    message(STATUS "CUDA active")
    
    set(CMAKE_CUDA_ARCHITECTURES native)
    enable_language(CUDA)

    set_target_properties(matrix_lib PROPERTIES
        CUDA_ARCHITECTURES native
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED YES
    )

    target_sources(matrix_lib PRIVATE 
        src_gpu/matmul.cu
        src_gpu/arithmetic.cu
        src_gpu/transpose.cu
        src_gpu/Gmx.cu
        src_gpu/relu.cu
        src_gpu/memory_pool.cu
        src_gpu/gmx_arithmetic_operators.cu
        src_gpu/rolling.cu
        )

    target_link_libraries(matrix_lib PRIVATE CUDA::cudart CUDA::cublas)
    target_compile_definitions(matrix_lib PRIVATE USE_CUDA)
    target_include_directories(matrix_lib PRIVATE src_gpu)
else()
    message(STATUS "CUDA not detected: Building CPU-only version")
endif()

if(MSVC)
    target_compile_options(matrix_lib PRIVATE 
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /fp:precise /arch:AVX2>
    )
else()
    target_compile_options(matrix_lib PRIVATE 
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -fno-fast-math>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math>
    )
endif()

target_include_directories(matrix_lib PRIVATE
    interface_based/matrix_math
    interface_based/statistics
    src/matrix_io
    src/optimized_math
    src/base_member_f
    src/matrix_core
    src/core_helper_f
    src/subtypes
    src
    test_functions
)
