#this for easier dependency include (headers) used on gmx
add_library(mx_headers INTERFACE)
add_library(mx_headers::mx_headers ALIAS mx_headers)

target_include_directories(mx_headers INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/base_member_f
    ${CMAKE_CURRENT_SOURCE_DIR}/core_helper_f
    ${CMAKE_CURRENT_SOURCE_DIR}/matrix_core
    ${CMAKE_CURRENT_SOURCE_DIR}/matrix_io
    ${CMAKE_CURRENT_SOURCE_DIR}/optimized_math
    ${CMAKE_CURRENT_SOURCE_DIR}/subtypes
    ${CMAKE_CURRENT_SOURCE_DIR}
)