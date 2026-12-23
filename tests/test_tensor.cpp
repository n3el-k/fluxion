#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <fluxion/dtype.h>
#include <fluxion/errors.h>
#include <fluxion/tensor.h>

using fluxion::DType;
using fluxion::IndexError;
using fluxion::ShapeError;
using fluxion::Tensor;

using Dims = std::vector<std::int64_t>;

// Compile-time check: a shape must not silently turn into a Tensor.
static_assert(!std::is_convertible_v<Dims, Tensor>);
// at() is writable on a Tensor, and read-only (a copy) on a const Tensor.
static_assert(std::is_same_v<decltype(std::declval<Tensor&>().at(Dims{})), float&>);
static_assert(std::is_same_v<decltype(std::declval<const Tensor&>().at(Dims{})), float>);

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

TEST_CASE("at throws IndexError for bad indices", "[tensor][at]") {
    Tensor t({3, 2});
    const Tensor& view = t;

    const std::vector<Dims> bad = {
        Dims{3, 1},    // one past the end of dimension 0
        Dims{0, 2},    // one past the end of dimension 1, but still inside storage
        Dims{-1, 0},   // negative
        Dims{0, -1},
        Dims{},        // wrong number of indices
        Dims{1},
        Dims{1, 0, 0},
    };

    for (const Dims& indices : bad) {
        CAPTURE(indices);
        REQUIRE_THROWS_AS(t.at(indices), IndexError);
        REQUIRE_THROWS_AS(view.at(indices), IndexError);
    }
}

TEST_CASE("at accepts the first and last index", "[tensor][at]") {
    Tensor t({3, 2});
    REQUIRE_NOTHROW(t.at({0, 0}));
    REQUIRE_NOTHROW(t.at({2, 1}));
}

// Every element gets a different value, and all writes finish before any read,
// so two indices that land on the same position are caught.
TEST_CASE("values written with at can be read back", "[tensor][at]") {
    Tensor t({2, 3});
    t.at({0, 0}) = 0.0f;
    t.at({0, 1}) = 1.0f;
    t.at({0, 2}) = 2.0f;
    t.at({1, 0}) = 3.0f;
    t.at({1, 1}) = 4.0f;
    t.at({1, 2}) = 5.0f;

    SECTION("through the tensor") {
        REQUIRE(t.at({0, 0}) == 0.0f);
        REQUIRE(t.at({0, 1}) == 1.0f);
        REQUIRE(t.at({0, 2}) == 2.0f);
        REQUIRE(t.at({1, 0}) == 3.0f);
        REQUIRE(t.at({1, 1}) == 4.0f);
        REQUIRE(t.at({1, 2}) == 5.0f);
    }

    SECTION("through a const reference") {
        const Tensor& view = t;
        REQUIRE(view.at({0, 0}) == 0.0f);
        REQUIRE(view.at({0, 1}) == 1.0f);
        REQUIRE(view.at({0, 2}) == 2.0f);
        REQUIRE(view.at({1, 0}) == 3.0f);
        REQUIRE(view.at({1, 1}) == 4.0f);
        REQUIRE(view.at({1, 2}) == 5.0f);
    }
}

TEST_CASE("a 0-d tensor holds one element, reached with no indices", "[tensor][at]") {
    Tensor t(Dims{});
    t.at({}) = 3.5f;
    REQUIRE(t.at({}) == 3.5f);
    REQUIRE_THROWS_AS(t.at({0}), IndexError);
}

TEST_CASE("an empty tensor has no valid index", "[tensor][at]") {
    Tensor t({2, 0});
    REQUIRE_THROWS_AS(t.at({0, 0}), IndexError);
    REQUIRE_THROWS_AS(t.at({1, 0}), IndexError);
}

TEST_CASE("copying a Tensor shares its storage", "[tensor][at]") {
    Tensor a({2, 3});
    Tensor b = a;
    b.at({1, 2}) = 7.0f;
    REQUIRE(a.at({1, 2}) == 7.0f);
}

TEST_CASE("a new Tensor is filled with zeros", "[tensor][at]") {
    const Tensor t({2, 2});
    REQUIRE(t.at({0, 0}) == 0.0f);
    REQUIRE(t.at({0, 1}) == 0.0f);
    REQUIRE(t.at({1, 0}) == 0.0f);
    REQUIRE(t.at({1, 1}) == 0.0f);
}
