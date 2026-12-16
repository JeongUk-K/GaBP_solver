cmake_minimum_required(VERSION 3.18)
project(my_gbp_cpp LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(MY_GBP_BUILD_PYTHON "Build the Python bindings" ON)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(my_gbp_cpp STATIC
    src/manifold.cpp
    src/se3.cpp
    src/variable.cpp
    src/factor.cpp
    src/graph.cpp
    src/se2_factor_registration.cpp
    src/se3_factor_registration.cpp
    src/factors/se2_factors.cpp
    src/factors/se3_factors.cpp
    src/multirobot/MultiRobotGraph_my_gbp.cpp
)
add_library(my_gbp_cpp::my_gbp_cpp ALIAS my_gbp_cpp)
target_include_directories(my_gbp_cpp PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(my_gbp_cpp PUBLIC cxx_std_17)
target_compile_definitions(my_gbp_cpp PUBLIC EIGEN_DONT_PARALLELIZE)
target_link_libraries(my_gbp_cpp PUBLIC Eigen3::Eigen OpenMP::OpenMP_CXX)
set_target_properties(my_gbp_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(NOT SKBUILD)
    set(MY_GBP_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/my_gbp_cpp")
    configure_package_config_file(
        cmake/my_gbp_cppConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/my_gbp_cppConfig.cmake"
        INSTALL_DESTINATION "${MY_GBP_CMAKE_INSTALL_DIR}"
    )
    install(TARGETS my_gbp_cpp EXPORT my_gbp_cppTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(DIRECTORY include/my_gbp_cpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    install(EXPORT my_gbp_cppTargets NAMESPACE my_gbp_cpp:: DESTINATION "${MY_GBP_CMAKE_INSTALL_DIR}")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/my_gbp_cppConfig.cmake" DESTINATION "${MY_GBP_CMAKE_INSTALL_DIR}")
endif()

if(MY_GBP_BUILD_PYTHON)
    find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE MY_GBP_NANOBIND_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE MY_GBP_NANOBIND_STATUS
    )
    if(NOT MY_GBP_NANOBIND_STATUS EQUAL 0)
        message(FATAL_ERROR "Install nanobind using ${Python_EXECUTABLE} -m pip install nanobind")
    endif()
    find_package(nanobind CONFIG REQUIRED PATHS "${MY_GBP_NANOBIND_DIR}")
    nanobind_add_module(_my_gbp_cpp NB_STATIC src/bindings.cpp)
    target_link_libraries(_my_gbp_cpp PRIVATE my_gbp_cpp)
    if(SKBUILD)
        set(MY_GBP_PYTHON_INSTALL_DIR ".")
    else()
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c
                    "import os, sys, sysconfig; print(os.path.relpath(sysconfig.get_path('platlib'), sys.prefix))"
            OUTPUT_VARIABLE MY_GBP_PYTHON_INSTALL_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE MY_GBP_PYTHON_INSTALL_STATUS
        )
        if(NOT MY_GBP_PYTHON_INSTALL_STATUS EQUAL 0 OR NOT MY_GBP_PYTHON_INSTALL_DIR)
            message(FATAL_ERROR "Could not find the site-packages path for ${Python_EXECUTABLE}")
        endif()
    endif()
    install(TARGETS _my_gbp_cpp
        LIBRARY DESTINATION "${MY_GBP_PYTHON_INSTALL_DIR}"
        RUNTIME DESTINATION "${MY_GBP_PYTHON_INSTALL_DIR}")
    set(MY_GBP_PACKAGE_DIR "${MY_GBP_PYTHON_INSTALL_DIR}/my_gbp_cpp")
    install(FILES __init__.py factor.py gaussian.py gbp.py multirobot.py variable_node.py
        DESTINATION "${MY_GBP_PACKAGE_DIR}")
    install(DIRECTORY manifold utils DESTINATION "${MY_GBP_PACKAGE_DIR}"
        FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
endif()
