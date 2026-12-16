cmake_minimum_required(VERSION 3.18)
project(my_gbp_cpp_examples LANGUAGES CXX)

find_package(my_gbp_cpp CONFIG REQUIRED)
add_executable(scalar_gbp scalar_gbp.cpp)
target_link_libraries(scalar_gbp PRIVATE my_gbp_cpp::my_gbp_cpp)
