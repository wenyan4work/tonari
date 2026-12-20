cmake_minimum_required(VERSION 3.24...4.4)
project(tonari VERSION 0.1.0 LANGUAGES CXX)

option(TONARI_BUILD_MPI "Build the CUDA+MPI adapter" OFF)
option(TONARI_BUILD_BENCHMARKS "Build optional CUDA microbenchmarks" OFF)
option(TONARI_ENABLE_ANALYZER "Enable GCC -fanalyzer static analysis" OFF)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
enable_language(CUDA)
find_package(CUDAToolkit 13.0 REQUIRED)

# Internal exact-geometry and MPI-partitioning support objects linked into tonari::cuda.
add_library(tonari_core OBJECT
  csrc/core/geometry.cpp
  csrc/core/partition.cpp)
target_compile_features(tonari_core PUBLIC cxx_std_20)
target_include_directories(tonari_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
set_target_properties(tonari_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(tonari_core PRIVATE /W4 /fp:strict)
else()
  target_compile_options(tonari_core PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
  if(TONARI_ENABLE_ANALYZER AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(tonari_core PRIVATE -fanalyzer)
  endif()
endif()

add_subdirectory(csrc/cuda)
if(TONARI_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks/tensor_core)
endif()
if(TONARI_BUILD_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  add_subdirectory(csrc/mpi)
endif()

option(TONARI_BUILD_PYTHON "Build the Python extension" OFF)
if(TONARI_BUILD_PYTHON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_native csrc/python/bindings.cpp)
  target_link_libraries(_native PRIVATE tonari::cuda)
  target_include_directories(_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda)
  set_target_properties(_native PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)
  if(MSVC)
    target_compile_options(_native PRIVATE /W4)
  else()
    target_compile_options(_native PRIVATE -Wall -Wextra)
  endif()
  install(TARGETS _native
    LIBRARY DESTINATION tonari COMPONENT python
    RUNTIME DESTINATION tonari COMPONENT python)
endif()

set(tonari_cmakedir "${CMAKE_INSTALL_LIBDIR}/cmake/tonari")
foreach(component IN ITEMS cuda mpi)
  if(TARGET tonari_${component})
    install(TARGETS tonari_${component} EXPORT tonari-${component}
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(EXPORT tonari-${component} NAMESPACE tonari:: DESTINATION ${tonari_cmakedir})
  endif()
endforeach()
install(FILES include/tonari/neighbor_list.hpp include/tonari/cuda.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tonari)
if(TARGET tonari_mpi)
  install(FILES include/tonari/mpi.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tonari)
endif()
configure_package_config_file(cmake/tonariConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/tonariConfig.cmake" INSTALL_DESTINATION ${tonari_cmakedir})
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/tonariConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/tonariConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/tonariConfigVersion.cmake" DESTINATION ${tonari_cmakedir})

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
endif()
if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
  add_subdirectory(tests/native)
endif()
