cmake_minimum_required(VERSION 3.16)
project(v5_standalone VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

set(native_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/native_search")
add_library(v5_planner STATIC
  src/model.cpp src/search.cpp src/shooting.cpp src/circulation.cpp src/planner.cpp src/io.cpp
  "${native_dir}/src/hybrid_astar.cpp"
  "${native_dir}/src/reeds_shepp.cpp"
  "${native_dir}/src/baseline_endpoint.cpp")
target_include_directories(v5_planner PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE "${native_dir}/include" "${native_dir}/ros2_compat/include")
if(MSVC)
  target_compile_options(v5_planner PRIVATE /W4 /permissive-)
  target_compile_options(v5_planner PUBLIC /EHsc $<$<CONFIG:Release>:/O2>)
else()
  target_compile_options(v5_planner PRIVATE -Wall -Wextra -Wpedantic)
endif()
target_compile_definitions(v5_planner PUBLIC $<$<CONFIG:Release>:NDEBUG>)
add_executable(v5_plan app/main.cpp)
target_link_libraries(v5_plan PRIVATE v5_planner)

if(BUILD_TESTING)
  foreach(test_name kernel search shooting circulation pipeline agilex)
    add_executable(v5_${test_name}_tests tests/${test_name}_tests.cpp)
    target_link_libraries(v5_${test_name}_tests PRIVATE v5_planner)
    add_test(NAME v5_${test_name} COMMAND v5_${test_name}_tests)
    set_tests_properties(v5_${test_name} PROPERTIES TIMEOUT 45)
  endforeach()
  target_include_directories(v5_search_tests PRIVATE "${native_dir}/include" "${native_dir}/ros2_compat/include")
  add_test(NAME v5_cli_help COMMAND v5_plan --help)
  # Explicit developer diagnostic; never run automatically or installed.
  add_executable(v5_context_probe tests/context_probe.cpp)
  target_link_libraries(v5_context_probe PRIVATE v5_planner)
endif()

install(TARGETS v5_planner v5_plan EXPORT v5Targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT v5Targets FILE v5Targets.cmake NAMESPACE v5:: DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/v5")
configure_package_config_file(cmake/v5Config.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/v5Config.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/v5")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/v5ConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/v5Config.cmake" "${CMAKE_CURRENT_BINARY_DIR}/v5ConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/v5")
