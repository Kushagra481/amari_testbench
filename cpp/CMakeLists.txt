cmake_minimum_required(VERSION 3.18)
project(amari_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# Prefer an installed Eigen; otherwise fetch the pinned header-only release.
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
  include(FetchContent)
  FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    SOURCE_SUBDIR _headers_only)  # A missing subdirectory skips Eigen's own build.
  FetchContent_MakeAvailable(eigen)
  add_library(eigen_headers INTERFACE)
  target_include_directories(eigen_headers SYSTEM INTERFACE ${eigen_SOURCE_DIR})
  add_library(Eigen3::Eigen ALIAS eigen_headers)
endif()

pybind11_add_module(amari_core amari_core.cpp)
target_link_libraries(amari_core PRIVATE Eigen3::Eigen)
target_compile_options(amari_core PRIVATE -Wall -Wextra)

# Install next to the Python package, where `from amari import amari_core` finds it.
install(TARGETS amari_core LIBRARY DESTINATION ${CMAKE_CURRENT_SOURCE_DIR}/../src/amari)
