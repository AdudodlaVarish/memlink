cmake_minimum_required(VERSION 3.18)
project(GpuLink LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "GpuLink requires 64-bit Linux")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(gpulink_control OBJECT src/socket.cpp src/protocol.cpp)
target_compile_options(gpulink_control PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)

option(GPULINK_WITH_CUDA "Build the CUDA library and tools" ON)
if(GPULINK_WITH_CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(gpulink STATIC src/gpulink.cpp $<TARGET_OBJECTS:gpulink_control>)
    target_include_directories(gpulink PUBLIC include)
    target_compile_features(gpulink PUBLIC cxx_std_17)
    target_compile_options(gpulink PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(gpulink PUBLIC CUDA::cudart)
endif()
