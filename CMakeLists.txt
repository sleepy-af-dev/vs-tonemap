cmake_minimum_required(VERSION 3.24)
project(vs-tonemap LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Emit compile_commands.json so clangd reads the real flags. Without it the
# editor guesses, and the guess carries neither the SLEEF include directory nor
# the Highway target defines, so src/simd.cpp reports errors the compiler does
# not. Regenerated on every configure, which a hand-copied database is not.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The ictcp kernel can be built with float lanes instead of double, to
# measure what the precision decision costs. It is off in the shipped build
# and exists only so the decision rests on a number rather than a guess.
option(TONEMAP_FLOAT32_ICTCP "build the ictcp kernel with float lanes" OFF)

# The option was TONEMAPPER_FLOAT32_ICTCP before the project was renamed. A
# build directory whose cache still holds the old name silently builds double
# lanes while claiming float, so refuse rather than ignore it. Only a build
# directory that predates the rename can trip this; a fresh clone never
# defines the old name, so the guard is here purely for whoever still has one
# of those directories around and can go once that stops being a concern.
if(DEFINED TONEMAPPER_FLOAT32_ICTCP)
  message(FATAL_ERROR
    "TONEMAPPER_FLOAT32_ICTCP is the pre-rename name and is not read. "
    "Use -DTONEMAP_FLOAT32_ICTCP=${TONEMAPPER_FLOAT32_ICTCP}, and delete the "
    "stale entry with: cmake -U TONEMAPPER_FLOAT32_ICTCP <build-dir>")
endif()
if(TONEMAP_FLOAT32_ICTCP)
  message(STATUS "ictcp kernel lanes: float")
else()
  message(STATUS "ictcp kernel lanes: double")
endif()

# Link the C and C++ runtimes statically. The plugin is distributed as one DLL
# that someone drops into an autoload directory, and a dynamic CRT makes that
# fail on any machine without the Microsoft Visual C++ redistributable, with an
# error that says nothing useful. Set before FetchContent so Highway and SLEEF
# are built the same way; mixing runtimes across static libraries does not link.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

include(FetchContent)

# Google Highway: portable SIMD with one binary per instruction set and
# runtime dispatch. Contrib, tests and examples are not needed.
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_Declare(highway
  GIT_REPOSITORY https://github.com/google/highway.git
  # The commit the 1.4.0 tag named on 2026-12-09. A tag name can be moved on
  # the remote; the SHA is what binds the fetched source to what was reviewed
  # here. Bumping follows the manual process noted in .github/dependabot.yml.
  GIT_TAG 2607d3b5b0113992fe84d3848859eae13b3b52c1  # tag 1.4.0
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(highway)

# SLEEF: vector math. Only its pow and exp are used, from the static library,
# whose per-instruction-set objects carry their own compiler flags. src/simd.cpp
# declares the entry points it needs, because the header hides them behind
# macros Highway never sets. Nothing else SLEEF builds is wanted.
set(SLEEF_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_DFT OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_GNUABI_LIBS OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_QUAD OFF CACHE BOOL "" FORCE)
set(SLEEF_BUILD_SCALAR_LIB OFF CACHE BOOL "" FORCE)
FetchContent_Declare(sleef
  GIT_REPOSITORY https://github.com/shibatch/sleef.git
  # The commit the 3.9.0 tag named on 2026-12-09; see the note on highway.
  GIT_TAG 906ca7512ee483296780a81a21b9ca715d40dfe1  # tag 3.9.0
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(sleef)

add_library(vs-tonemap MODULE
  src/plugin.cpp src/bt2390.cpp src/bt2407.cpp src/hlg.cpp src/simd.cpp)
set_target_properties(vs-tonemap PROPERTIES
  PREFIX ""
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
# src is on the include path because Highway re-includes simd.cpp once per
# target from inside its own header; without it the include only resolves
# through Microsoft's non-standard search rules, which clang warns about.
target_include_directories(vs-tonemap PRIVATE
  src include/vapoursynth ${sleef_BINARY_DIR}/include)
target_link_libraries(vs-tonemap PRIVATE hwy sleef)
if(TONEMAP_FLOAT32_ICTCP)
  target_compile_definitions(vs-tonemap PRIVATE TONEMAP_FLOAT32_ICTCP=1)
endif()
target_compile_options(vs-tonemap PRIVATE
  $<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-Wall -Wextra -Wconversion -Wno-unused-parameter>
  $<$<CXX_COMPILER_ID:MSVC>:/W4>)
