#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <type_traits>
#include <vector>

#include <fluxion/dtype.h>
#include <fluxion/errors.h>
#include <fluxion/tensor.h>

using fluxion::DType;
using fluxion::ShapeError;
using fluxion::Tensor;

using Dims = std::vector<std::int64_t>;

// Compile-time check: a shape must not silently turn into a Tensor.
static_assert(!std::is_convertible_v<Dims, Tensor>);

// Expected strides are worked out by hand: the last stride is 1, and
// stride[k-1] = stride[k] * shape[k].
TEST_CASE("Tensor computes strides and element count from its shape", "[tensor]") {
    struct Case {
        Dims shape;
        Dims stride;
        std::int64_t numElem;
    };
    const std::vector<Case> cases = {
        {Dims{2, 3, 4}, Dims{12, 4, 1}, 24},
        {Dims{3, 2}, Dims{2, 1}, 6},
        {Dims{5}, Dims{1}, 5},
        {Dims{}, Dims{}, 1},         // 0-d scalar: one element, no strides
        {Dims{2, 0}, Dims{0, 1}, 0}, // empty tensor
    };

    for (const Case& c : cases) {
        CAPTURE(c.shape);
        const Tensor t(c.shape);
        REQUIRE(t.shape() == c.shape);
        REQUIRE(t.stride() == c.stride);
        REQUIRE(t.numElem() == c.numElem);
    }
}

TEST_CASE("a new Tensor has offset 0 and defaults to float32", "[tensor]") {
    const Tensor t({2, 3});
    REQUIRE(t.offset() == 0);
    REQUIRE((t.dtype() == DType::float32));
}

TEST_CASE("Tensor accepts an explicit dtype", "[tensor]") {
    const Tensor t({2, 3}, DType::float32);
    REQUIRE((t.dtype() == DType::float32));
}

TEST_CASE("a negative size throws ShapeError", "[tensor]") {
    REQUIRE_THROWS_AS(Tensor(Dims{2, -3}), ShapeError);
    REQUIRE_THROWS_AS(Tensor(Dims{-1}), ShapeError);
}
