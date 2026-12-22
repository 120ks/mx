cmake_minimum_required(VERSION 3.24)
project(mxlib 
    VERSION 2.0
    DESCRIPTION "matrix lib for numerical computing and storage"
    LANGUAGES CXX
)

add_library(MX INTERFACE)
add_library(MX::MX ALIAS MX) #alias
target_compile_features(MX INTERFACE cxx_std_20)

#no throw open mp
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(MX INTERFACE OpenMP::OpenMP_CXX)
endif()

# no throw check cuda toolkit
include(CheckLanguage)
check_language(CUDA)
find_package(CUDAToolkit QUIET)

#cuda code branch 
add_subdirectory(src)
if(CMAKE_CUDA_COMPILER AND CUDAToolkit_FOUND)
    enable_language(CUDA)
    message(STATUS "CUDA active")
    set(CMAKE_CUDA_ARCHITECTURES native)
    add_subdirectory(src/gpu_files)
    target_link_libraries(MX INTERFACE GMX::GMX) #cuda features
else()
    message(STATUS "CUDA not detected: Building CPU-only version")
    target_link_libraries(MX INTERFACE mx_headers::mx_headers)
endif()
