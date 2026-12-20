add_library(tonari_cuda STATIC search.cu gpu_distributed.cu $<TARGET_OBJECTS:tonari_core>)
add_library(tonari::cuda ALIAS tonari_cuda)
target_link_libraries(tonari_cuda PUBLIC CUDA::cudart PRIVATE Threads::Threads)
target_include_directories(tonari_cuda
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../core")
target_compile_features(tonari_cuda PUBLIC cxx_std_20 PRIVATE cuda_std_20)
set_target_properties(tonari_cuda PROPERTIES
  EXPORT_NAME cuda
  POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 20
  CUDA_STANDARD_REQUIRED ON)
target_compile_options(tonari_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--ftz=false;-Xcompiler=-Wall,-Wextra,-fno-fast-math,-ffp-contract=off>)
