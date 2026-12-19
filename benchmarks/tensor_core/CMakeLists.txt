add_executable(tc_peak tc_peak.cu)
set_target_properties(tc_peak PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)

add_executable(tc_explore tc_explore.cu)
target_link_libraries(tc_explore PRIVATE tonari::cuda)
target_include_directories(tc_explore PRIVATE "${PROJECT_SOURCE_DIR}/csrc/cuda")
set_target_properties(tc_explore PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
target_compile_options(tc_explore PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--ftz=false;-Xcompiler=-fno-fast-math,-ffp-contract=off>)
