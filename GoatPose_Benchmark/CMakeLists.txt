cmake_minimum_required(VERSION 3.10)
project(GoatPose_Benchmark)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ======================== OpenCV ========================
find_package(OpenCV REQUIRED)

# ======================== librknn_api ========================
set(RKNN_INCLUDE_DIR ${CMAKE_SOURCE_DIR}/libs/librknn_api/include)
set(RKNN_LIB_DIR ${CMAKE_SOURCE_DIR}/libs/librknn_api/aarch64)
set(RKNN_LIB ${RKNN_LIB_DIR}/librknnrt.so)

include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${RKNN_INCLUDE_DIR}
)

link_directories(${RKNN_LIB_DIR})

# ======================== 公共源文件 ========================
set(COMMON_SRC
    src/preprocess.cpp
    src/rknn_engine.cpp
    src/postprocess.cpp
)

# ======================== benchmark ========================
add_executable(benchmark src/benchmark.cpp ${COMMON_SRC})
target_link_libraries(benchmark
    ${OpenCV_LIBS}
    ${RKNN_LIB}
    pthread
)

# ======================== evaluation ========================
add_executable(evaluation src/evaluation.cpp ${COMMON_SRC})
target_link_libraries(evaluation
    ${OpenCV_LIBS}
    ${RKNN_LIB}
    pthread
)

# ======================== benchmark_rga (可选) ========================
option(USE_RGA "Enable RGA hardware acceleration" OFF)
if(USE_RGA)
    find_library(RGA_LIB rga REQUIRED)
    add_executable(benchmark_rga src/benchmark.cpp src/preprocess_rga.cpp
                   src/rknn_engine.cpp src/postprocess.cpp)
    target_compile_definitions(benchmark_rga PRIVATE USE_RGA)
    target_link_libraries(benchmark_rga
        ${OpenCV_LIBS}
        ${RKNN_LIB}
        ${RGA_LIB}
        pthread
    )
    message(STATUS "RGA acceleration: ENABLED")
else()
    message(STATUS "RGA acceleration: DISABLED (use -DUSE_RGA=ON to enable)")
endif()
