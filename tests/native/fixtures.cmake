set(_tonari_geometry_archive "${CMAKE_CURRENT_LIST_DIR}/../data/geometry/cases.json")
set(_tonari_geometry_converter "${CMAKE_CURRENT_LIST_DIR}/convert_geometry_fixtures.cmake")
set(_tonari_native_archive "${CMAKE_CURRENT_BINARY_DIR}/geometry-fixtures.txt")

add_custom_command(
  OUTPUT "${_tonari_native_archive}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT=${_tonari_geometry_archive}"
          "-DOUTPUT=${_tonari_native_archive}" -P "${_tonari_geometry_converter}"
  DEPENDS "${_tonari_geometry_archive}" "${_tonari_geometry_converter}"
  VERBATIM)
add_custom_target(tonari_geometry_fixtures DEPENDS "${_tonari_native_archive}")

add_executable(tonari_check_fixtures_cuda "${CMAKE_CURRENT_LIST_DIR}/check_fixtures.cpp")
add_dependencies(tonari_check_fixtures_cuda tonari_geometry_fixtures)
target_link_libraries(tonari_check_fixtures_cuda PRIVATE tonari::cuda)
foreach(dtype IN ITEMS float32 float64)
  foreach(algorithm IN ITEMS brute_force cell_list automatic experimental_tensor_core)
    add_test(NAME tonari.cuda.${dtype}.${algorithm}.fixtures
      COMMAND tonari_check_fixtures_cuda
        "${_tonari_native_archive}" ${dtype} ${algorithm})
    set_tests_properties(tonari.cuda.${dtype}.${algorithm}.fixtures
      PROPERTIES LABELS "cuda;geometry" TIMEOUT 180 RESOURCE_LOCK tonari_cuda)
  endforeach()
endforeach()
