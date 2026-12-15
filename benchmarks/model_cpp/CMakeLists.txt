cmake_minimum_required(VERSION 4.0)
project(onnx_model_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(MODEL_BENCHMARK_BACKEND "onnx-light" CACHE STRING "onnx or onnx-light")
set(ONNX_GIT_TAG "v1.23.2" CACHE STRING "ONNX reference version")

add_executable(model_benchmark main.cc)
if(MODEL_BENCHMARK_BACKEND STREQUAL "onnx-light")
    find_package(onnx_light CONFIG REQUIRED)
    target_compile_definitions(model_benchmark PRIVATE BENCH_ONNX_LIGHT)
    target_link_libraries(model_benchmark PRIVATE
        onnx_light::lib_onnx_op onnx_light::lib_onnx_shape onnx_light::lib_onnx_patterns)
elseif(MODEL_BENCHMARK_BACKEND STREQUAL "onnx")
    include(FetchContent)
    set(ONNX_BUILD_CUSTOM_PROTOBUF ON CACHE BOOL "Use the pinned ONNX Protobuf dependency")
    FetchContent_Declare(onnx
        GIT_REPOSITORY https://github.com/onnx/onnx.git
        GIT_TAG "${ONNX_GIT_TAG}"
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(onnx)
    target_link_libraries(model_benchmark PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,onnx>")
else()
    message(FATAL_ERROR "Unknown model benchmark backend: ${MODEL_BENCHMARK_BACKEND}")
endif()
