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

foreach(backend IN ITEMS cpu cuda)
  if(TARGET tonari::${backend})
    add_executable(tonari_check_fixtures_${backend} "${CMAKE_CURRENT_LIST_DIR}/check_fixtures.cpp")
    add_dependencies(tonari_check_fixtures_${backend} tonari_geometry_fixtures)
    target_link_libraries(tonari_check_fixtures_${backend} PRIVATE tonari::${backend})
    if(backend STREQUAL "cuda")
      target_compile_definitions(tonari_check_fixtures_${backend} PRIVATE TONARI_TEST_CUDA)
    endif()
    foreach(dtype IN ITEMS float32 float64)
      set(_algorithms brute_force cell_list automatic)
      if(backend STREQUAL "cuda")
        list(APPEND _algorithms experimental_tensor_core)
      endif()
      foreach(algorithm IN LISTS _algorithms)
        add_test(NAME tonari.${backend}.${dtype}.${algorithm}.fixtures
          COMMAND tonari_check_fixtures_${backend}
            "${_tonari_native_archive}" ${dtype} ${algorithm})
        set_tests_properties(tonari.${backend}.${dtype}.${algorithm}.fixtures
          PROPERTIES LABELS "${backend};geometry" TIMEOUT 180)
        if(backend STREQUAL "cuda")
          set_tests_properties(tonari.${backend}.${dtype}.${algorithm}.fixtures
            PROPERTIES RESOURCE_LOCK tonari_cuda)
        endif()
      endforeach()
    endforeach()
  endif()
endforeach()
