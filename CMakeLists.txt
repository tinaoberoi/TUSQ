cmake_minimum_required(VERSION 3.20)

# Default to custatevec, can override at configure time
set(COMPUTATION_BACKEND "custatevec" CACHE STRING
    "Choose computation backend: custatevec, cutensornet, or distributed_custatevec")
if(NOT COMPUTATION_BACKEND STREQUAL "custatevec" AND
   NOT COMPUTATION_BACKEND STREQUAL "cutensornet" AND
   NOT COMPUTATION_BACKEND STREQUAL "distributed_custatevec")
    message(FATAL_ERROR
        "Invalid COMPUTATION_BACKEND: ${COMPUTATION_BACKEND}. "
        "Must be 'custatevec', 'cutensornet', or 'distributed_custatevec'")
endif()

# Decide which macro to define
if(COMPUTATION_BACKEND STREQUAL "custatevec")
    set(BACKEND_MACRO "USE_CUSTATEVEC")
elseif(COMPUTATION_BACKEND STREQUAL "cutensornet")
    set(BACKEND_MACRO "USE_CUTENSORNET")
elseif(COMPUTATION_BACKEND STREQUAL "distributed_custatevec")
    set(BACKEND_MACRO "USE_DISTRIBUTED_CUSTATEVEC")
endif()

# This applies to all targets in this CMake directory and subdirectories
add_compile_definitions(${BACKEND_MACRO})

set(CMAKE_CXX_COMPILER nvcc)
project(tusq LANGUAGES CXX CUDA)

include(GNUInstallDirs)

# Set default build type to Release if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Add optimization flags for nvcc
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -G")

set(SOURCES src/helper.cpp src/qasm/qasm_parser.cpp)

# Resolve CUQUANTUM_DIR: cmake -DCUQUANTUM_DIR=..., env var CUQUANTUM_DIR, or $SCRATCH/cuquantum fallback
if(NOT DEFINED CUQUANTUM_DIR)
    if(DEFINED ENV{CUQUANTUM_DIR})
        set(CUQUANTUM_DIR "$ENV{CUQUANTUM_DIR}" CACHE PATH "Path to cuQuantum installation")
    elseif(DEFINED ENV{SCRATCH})
        set(CUQUANTUM_DIR "$ENV{SCRATCH}/cuquantum" CACHE PATH "Path to cuQuantum installation")
    endif()
endif()

if(DEFINED CUQUANTUM_DIR AND IS_DIRECTORY "${CUQUANTUM_DIR}")
    set(CMAKE_SKIP_RPATH ON)
    include_directories(${CUQUANTUM_DIR}/include)
    link_directories(${CUQUANTUM_DIR}/lib)
else()
    message(WARNING "cuQuantum not found. Set via -DCUQUANTUM_DIR=<path> or env var CUQUANTUM_DIR.")
endif()

# Unit tests. Build and run them all with: cmake --build build --target run_test_all
enable_testing()
add_subdirectory(tests)

# CLI tool: tusq <circuit.qasm> [OPTIONS]
add_executable(tusq src/tusq.cpp ${SOURCES})
target_compile_options(tusq PUBLIC -std=c++17)
target_include_directories(tusq PUBLIC include)
target_link_libraries(tusq cudart custatevec cutensornet)
install(TARGETS tusq DESTINATION ${CMAKE_INSTALL_BINDIR})

# Example: GHZ state with amplitude damping, compared with bit flip noise on the same qubit
add_executable(ghz_noise_comparison examples/ghz_noise_comparison.cpp ${SOURCES})
target_compile_options(ghz_noise_comparison PUBLIC -std=c++17)
target_include_directories(ghz_noise_comparison PUBLIC include)
target_link_libraries(ghz_noise_comparison cudart custatevec cutensornet)

# Example: a simple circuit with amplitude damping in the middle of the trie
add_executable(damping_mid_tree examples/damping_mid_tree.cpp ${SOURCES})
target_compile_options(damping_mid_tree PUBLIC -std=c++17)
target_include_directories(damping_mid_tree PUBLIC include)
target_link_libraries(damping_mid_tree cudart custatevec cutensornet)

# Install headers so users can do: cmake --install build --prefix /usr/local
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tusq)
