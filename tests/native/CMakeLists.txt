add_executable(check_partition check_partition.cpp $<TARGET_OBJECTS:tonari_core>)
target_include_directories(check_partition PRIVATE
  "${PROJECT_SOURCE_DIR}/include"
  "${PROJECT_SOURCE_DIR}/csrc/core")
target_compile_features(check_partition PRIVATE cxx_std_20)
foreach(case IN ITEMS masks halos containment environment cuts nonuniform_halos predicate)
  add_test(NAME partition.${case} COMMAND check_partition ${case})
endforeach()

add_executable(check_regressions check_regressions.cpp)
target_include_directories(check_regressions PRIVATE "${PROJECT_SOURCE_DIR}/csrc/core")
target_link_libraries(check_regressions PRIVATE tonari::cuda)
add_test(NAME cuda.regressions COMMAND check_regressions)
set_tests_properties(cuda.regressions PROPERTIES RESOURCE_LOCK tonari_cuda)
include(fixtures.cmake)

add_executable(check_cuda check_cuda.cu)
target_link_libraries(check_cuda PRIVATE tonari::cuda)
set_target_properties(check_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME cuda.refinement COMMAND check_cuda)
set_tests_properties(cuda.refinement PROPERTIES RESOURCE_LOCK tonari_cuda)

add_executable(check_distributed_gpu check_distributed_gpu.cu)
target_include_directories(check_distributed_gpu PRIVATE
  "${PROJECT_SOURCE_DIR}/csrc/core"
  "${PROJECT_SOURCE_DIR}/csrc/cuda")
target_link_libraries(check_distributed_gpu PRIVATE tonari::cuda)
set_target_properties(check_distributed_gpu PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
add_test(NAME cuda.distributed_gpu COMMAND check_distributed_gpu)
set_tests_properties(cuda.distributed_gpu PROPERTIES RESOURCE_LOCK tonari_cuda)

add_executable(check_public consumer/main.cpp)
target_link_libraries(check_public PRIVATE tonari::cuda)
add_test(NAME cuda.public COMMAND check_public)
set_tests_properties(cuda.public PROPERTIES RESOURCE_LOCK tonari_cuda)

if(TONARI_BUILD_MPI)
  add_executable(check_mpi check_mpi.cpp)
  target_link_libraries(check_mpi PRIVATE tonari::mpi)
  foreach(ranks RANGE 1 4)
    add_test(NAME mpi.cuda.${ranks} COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${ranks}
      ${MPIEXEC_PREFLAGS} $<TARGET_FILE:check_mpi> ${MPIEXEC_POSTFLAGS} --cuda)
    set_tests_properties(mpi.cuda.${ranks} PROPERTIES PROCESSORS ${ranks} TIMEOUT 300 RESOURCE_LOCK tonari_cuda)
  endforeach()

  add_executable(mpi_capacity mpi_capacity.cpp)
  target_link_libraries(mpi_capacity PRIVATE tonari::mpi)
endif()
