cmake_minimum_required(VERSION 3.24)
project(fluxion LANGUAGES CXX)

# ---- Language standard -------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)          # -std=c++20, not -std=gnu++20
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # compile_commands.json for clangd/editors

# Default to Debug so sanitizers are on unless you ask otherwise.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

# ---- Shared compile settings (warnings + sanitizers) -------------------------
# Linked into our own targets only, so Catch2 isn't built with -Wpedantic.
add_library(fluxion_options INTERFACE)
target_compile_options(fluxion_options INTERFACE -Wall -Wextra -Wpedantic)

option(FLUXION_SANITIZE "Use ASan + UBSan in Debug builds" ON)
if(FLUXION_SANITIZE)
  set(_san -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  target_compile_options(fluxion_options INTERFACE $<$<CONFIG:Debug>:${_san}>)
  target_link_options(fluxion_options INTERFACE $<$<CONFIG:Debug>:${_san}>)
endif()

# ---- The library -------------------------------------------------------------
# Headers go in include/fluxion/, sources in src/.
# It's an INTERFACE (header-only) target for now because there are no .cpp files
# yet. When you add your first src/*.cpp, change this to:
#
#   add_library(fluxion src/value.cpp)
#   target_include_directories(fluxion PUBLIC include)
#   target_link_libraries(fluxion PRIVATE fluxion_options)
#
add_library(fluxion INTERFACE)
target_include_directories(fluxion INTERFACE include)

# ---- Tests -------------------------------------------------------------------
option(FLUXION_BUILD_TESTS "Build the test suite" ON)
if(FLUXION_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.7.1
    GIT_SHALLOW    TRUE
  )
  FetchContent_MakeAvailable(Catch2)

  enable_testing()
  add_subdirectory(tests)
endif()
