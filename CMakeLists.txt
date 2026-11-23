cmake_minimum_required(VERSION 3.24...4.4)
project(tonari VERSION 0.1.0 LANGUAGES CXX)

option(TONARI_BUILD_CUDA "Build the standalone CUDA backend" OFF)
option(TONARI_BUILD_MPI "Build the MPI adapter" OFF)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

add_library(tonari_cpu
  csrc/core/public_cpu.cpp csrc/core/robust_neighbors_cpu.cpp
  csrc/core/robust_geometry.cpp csrc/core/robust_partition.cpp
  csrc/core/thread_pool.cpp)
add_library(tonari::cpu ALIAS tonari_cpu)
target_compile_features(tonari_cpu PUBLIC cxx_std_20)
target_include_directories(tonari_cpu PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(tonari_cpu PRIVATE Threads::Threads)
set_target_properties(tonari_cpu PROPERTIES EXPORT_NAME cpu POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(tonari_cpu PRIVATE /fp:strict)
else()
  target_compile_options(tonari_cpu PRIVATE -fno-fast-math -ffp-contract=off)
endif()

if(TONARI_BUILD_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_subdirectory(csrc/cuda)
endif()
if(TONARI_BUILD_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  add_subdirectory(csrc/mpi)
endif()

set(tonari_cmakedir "${CMAKE_INSTALL_LIBDIR}/cmake/tonari")
foreach(component IN ITEMS cpu cuda mpi)
  if(TARGET tonari_${component})
    install(TARGETS tonari_${component} EXPORT tonari-${component}
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(EXPORT tonari-${component} NAMESPACE tonari:: DESTINATION ${tonari_cmakedir})
  endif()
endforeach()
install(FILES include/tonari/neighbor_list.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tonari)
foreach(component IN ITEMS cuda mpi)
  if(TARGET tonari_${component})
    install(FILES include/tonari/${component}.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tonari)
  endif()
endforeach()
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
