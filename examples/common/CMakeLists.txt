# Build the shared C++ mesh/graph library ams_examples_mfem.
# AMS supplies graph arrays; MFEM supplies numerical meshes.
# BUILD_TESTING also builds the small geometry test.

cmake_minimum_required(VERSION 3.21)
project(AMSExampleCommon LANGUAGES CXX)
find_package(AMS CONFIG REQUIRED)
find_package(MFEM CONFIG REQUIRED)
include(CTest)

add_library(ams_examples_mfem
  src/cpp/mfem/mesh.cpp
  src/cpp/mfem/p1_vertex_graph.cpp
  src/cpp/mfem/field_sampling.cpp)
target_compile_features(ams_examples_mfem PUBLIC cxx_std_17)
target_include_directories(ams_examples_mfem PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp)
target_link_libraries(ams_examples_mfem PUBLIC AMS::AMS mfem)

if(BUILD_TESTING)
  add_executable(test_mfem_graph tests/cpp/test_mfem_graph.cpp)
  target_link_libraries(test_mfem_graph PRIVATE ams_examples_mfem)
  add_test(NAME examples_mfem_graph COMMAND test_mfem_graph)
endif()
