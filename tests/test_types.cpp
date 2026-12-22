#include <catch2/catch_test_macros.hpp>

#include <fluxion/dtype.h>
#include <fluxion/errors.h>

using fluxion::DType;
using fluxion::DTypeError;
using fluxion::elementSize;

TEST_CASE("elementSize of float32 is 4 bytes", "[dtype]") {
    REQUIRE(elementSize(DType::float32) == 4);
}

// An enum class is stored as an int underneath, so 99 is a valid DType value
// that simply has no name. elementSize has no case for it and must throw.
TEST_CASE("elementSize of an unknown dtype throws DTypeError", "[dtype]") {
    const auto unknown = static_cast<DType>(99);
    REQUIRE_THROWS_AS(elementSize(unknown), DTypeError);
}
