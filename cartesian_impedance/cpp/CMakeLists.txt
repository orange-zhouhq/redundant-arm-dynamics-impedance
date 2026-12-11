cmake_minimum_required(VERSION 3.16)
project(redundant_arm_impedance LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(redundant_impedance
  src/cartesian_impedance.cpp
  src/dual_arm_cooperative_admittance.cpp
)
target_include_directories(redundant_impedance PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(redundant_impedance PUBLIC Eigen3::Eigen)
target_compile_options(redundant_impedance PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()
add_executable(test_impedance tests/test_impedance.cpp)
target_link_libraries(test_impedance PRIVATE redundant_impedance)
add_test(NAME test_impedance COMMAND test_impedance)
