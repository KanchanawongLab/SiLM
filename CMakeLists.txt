cmake_minimum_required(VERSION 3.18)
project(silm_cuda LANGUAGES CUDA CXX)

# ============================================================================
#  CMakeLists.txt — Cross-platform build for SiLM CUDA libraries
#
#  Usage:
#    mkdir build && cd build
#    cmake .. -DCMAKE_CUDA_ARCHITECTURES="75;86"   # specify your GPU
#    cmake --build . --config Release
#
#  Or auto-detect GPU:
#    cmake .. -DCMAKE_CUDA_ARCHITECTURES=native
#    cmake --build . --config Release
# ============================================================================

# Require CUDA
find_package(CUDAToolkit REQUIRED)

# Default to native GPU architecture if not specified
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Toolkit: ${CUDAToolkit_VERSION}")

# Optimization flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3")

# --- Library 1: silm_gauss_fit ---
add_library(silm_gauss_fit SHARED silm_gauss_fit.cu)
set_target_properties(silm_gauss_fit PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    PREFIX ""                          # no "lib" prefix on Linux
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(silm_gauss_fit CUDA::cudart)

# --- Library 2: gaussfit_Nbg ---
add_library(gaussfit_Nbg SHARED gaussfit_Nbg.cu)
set_target_properties(gaussfit_Nbg PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    PREFIX ""
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(gaussfit_Nbg CUDA::cudart)

# --- Library 3: silm_lse_zrange ---
add_library(silm_lse_zrange SHARED silm_lse_zrange.cu)
set_target_properties(silm_lse_zrange PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    PREFIX ""
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(silm_lse_zrange CUDA::cudart)

# --- Library 4: gmm_align ---
add_library(gmm_align SHARED gmm_align.cu)
set_target_properties(gmm_align PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    PREFIX ""
    POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(gmm_align CUDA::cudart)

# --- Install ---
install(TARGETS silm_gauss_fit gaussfit_Nbg silm_lse_zrange gmm_align
        RUNTIME DESTINATION bin      # .dll on Windows
        LIBRARY DESTINATION lib      # .so on Linux
)

message(STATUS "")
message(STATUS "Build targets:")
message(STATUS "  silm_gauss_fit   — 2D Gaussian MLE fitting (x, y, N, bg, sx, sy)")
message(STATUS "  gaussfit_Nbg     — Fixed-position N/bg fitting")
message(STATUS "  silm_lse_zrange  — SiLM LSE z-fitting")
message(STATUS "  gmm_align        — GMM point-cloud multi-FOV registration")
message(STATUS "")
