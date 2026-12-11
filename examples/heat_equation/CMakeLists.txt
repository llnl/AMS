# Build the heat_equation command and its heat physics/prediction libraries.
# Reuse common mesh helpers; AMS::TorchInterop connects arrays to PyTorch.
# BUILD_TESTING also builds the heat step test and shared mesh test.

cmake_minimum_required(VERSION 3.21)
project(AMSHeatEquation LANGUAGES CXX)
find_package(AMS CONFIG REQUIRED)
if(NOT AMS_ENABLE_TORCH)
  message(FATAL_ERROR "The heat surrogate example requires AMS built with ENABLE_TORCH=ON")
endif()
find_package(MFEM CONFIG REQUIRED)
find_package(Torch CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
include(CTest)
add_subdirectory(../common ${CMAKE_CURRENT_BINARY_DIR}/common)

add_library(heat_physics src/cpp/heat_solver.cpp src/cpp/heat_features.cpp)
target_link_libraries(heat_physics PUBLIC ams_examples_mfem)
target_include_directories(heat_physics PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp)
add_library(heat_surrogate src/cpp/surrogate_step.cpp)
target_link_libraries(heat_surrogate PUBLIC heat_physics AMS::TorchInterop)
add_executable(heat_equation src/cpp/main.cpp)
target_link_libraries(heat_equation PRIVATE heat_surrogate nlohmann_json::nlohmann_json)
set_target_properties(heat_equation PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

if(BUILD_TESTING)
  add_executable(test_heat tests/cpp/test_heat.cpp)
  target_link_libraries(test_heat PRIVATE heat_surrogate)
  add_test(NAME heat_physics_and_commit COMMAND test_heat)
endif()
