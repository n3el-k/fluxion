// Sanity check that the build, Catch2 and the sanitizers are wired up.
// Delete this file once you have real tests.
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

TEST_CASE("toolchain works") {
    REQUIRE(2 + 3 == 5);
    REQUIRE(0.1 + 0.2 == Catch::Approx(0.3));
}
