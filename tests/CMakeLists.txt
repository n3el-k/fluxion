# Add each new test file to this list.
add_executable(fluxion_tests
  test_value.cpp
  test_types.cpp
  test_storage.cpp
  test_tensor.cpp
  test_ops.cpp
)

target_link_libraries(fluxion_tests PRIVATE
  fluxion
  fluxion_options
  Catch2::Catch2WithMain   # provides main()
)

# Registers every TEST_CASE with CTest individually.
include(Catch)
catch_discover_tests(fluxion_tests)
