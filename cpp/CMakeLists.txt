cmake_minimum_required(VERSION 3.16)
project(pic_mcc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenMP (multi-coeurs). MSVC: /openmp ; MinGW/GCC/Clang: -fopenmp (automatique)
find_package(OpenMP REQUIRED)

add_executable(pic_mcc pic_mcc.cpp)
target_link_libraries(pic_mcc PRIVATE OpenMP::OpenMP_CXX)

# optimisation
if(MSVC)
    target_compile_options(pic_mcc PRIVATE /O2 /arch:AVX2)
else()
    target_compile_options(pic_mcc PRIVATE -O3 -march=native)
endif()

# sans OpenMP le code compile aussi (mono-thread) : retirer find_package/target_link ci-dessus
