#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <fluxion/dtype.h>
#include <fluxion/errors.h>
#include <fluxion/tensor.h>

using fluxion::Dims;
using fluxion::DType;
using fluxion::IndexError;
using fluxion::ShapeError;
using fluxion::Tensor;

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

// t is 0 1 / 2 3 / 4 5, so its transpose reads 0 2 4 / 1 3 5.
TEST_CASE("transpose swaps shape and strides", "[tensor][transpose]") {
    Tensor t({3, 2});
    t.at({0, 0}) = 0.0f;
    t.at({0, 1}) = 1.0f;
    t.at({1, 0}) = 2.0f;
    t.at({1, 1}) = 3.0f;
    t.at({2, 0}) = 4.0f;
    t.at({2, 1}) = 5.0f;

    const Tensor u = t.transpose(0, 1);

    REQUIRE(u.shape() == Dims{2, 3});
    REQUIRE(u.stride() == Dims{1, 2});
    REQUIRE(u.offset() == 0);
    REQUIRE(u.numElem() == 6);

    REQUIRE(u.at({0, 0}) == 0.0f);
    REQUIRE(u.at({0, 1}) == 2.0f);
    REQUIRE(u.at({0, 2}) == 4.0f);
    REQUIRE(u.at({1, 0}) == 1.0f);
    REQUIRE(u.at({1, 1}) == 3.0f);
    REQUIRE(u.at({1, 2}) == 5.0f);

    // Bounds follow the new shape, not the old one.
    REQUIRE_THROWS_AS(u.at({2, 1}), IndexError);

    // The original is unchanged.
    REQUIRE(t.shape() == Dims{3, 2});
    REQUIRE(t.stride() == Dims{2, 1});
}

TEST_CASE("transpose shares storage with the original", "[tensor][transpose]") {
    Tensor t({3, 2});
    Tensor u = t.transpose(0, 1);

    u.at({1, 2}) = 9.0f;
    REQUIRE(t.at({2, 1}) == 9.0f);

    t.at({1, 0}) = 4.0f;
    REQUIRE(u.at({0, 1}) == 4.0f);
}

TEST_CASE("transposing twice restores shape and strides", "[tensor][transpose]") {
    const Tensor t({3, 2});
    const Tensor u = t.transpose(0, 1).transpose(0, 1);
    REQUIRE(u.shape() == Dims{3, 2});
    REQUIRE(u.stride() == Dims{2, 1});
}

TEST_CASE("transposing a dimension with itself changes nothing", "[tensor][transpose]") {
    const Tensor t({3, 2});
    const Tensor u = t.transpose(1, 1);
    REQUIRE(u.shape() == Dims{3, 2});
    REQUIRE(u.stride() == Dims{2, 1});
}

// (2, 3, 4) has strides (12, 4, 1). After transpose(0, 2), (3, 1, 0) is at
// 3*1 + 1*4 + 0*12 = 7, which is (0, 1, 3) in the original: 0*12 + 1*4 + 3*1.
TEST_CASE("transpose of a 3-D tensor leaves the middle dimension alone", "[tensor][transpose]") {
    Tensor t({2, 3, 4});
    t.at({0, 1, 3}) = 7.0f;

    const Tensor u = t.transpose(0, 2);
    REQUIRE(u.shape() == Dims{4, 3, 2});
    REQUIRE(u.stride() == Dims{1, 4, 12});
    REQUIRE(u.at({3, 1, 0}) == 7.0f);
}

TEST_CASE("transpose throws IndexError for a bad dimension", "[tensor][transpose]") {
    const Tensor t({3, 2});
    REQUIRE_THROWS_AS(t.transpose(0, 2), IndexError);
    REQUIRE_THROWS_AS(t.transpose(2, 0), IndexError);
    REQUIRE_THROWS_AS(t.transpose(5, 5), IndexError);

    const Tensor scalar(Dims{});
    REQUIRE_THROWS_AS(scalar.transpose(0, 0), IndexError);
}

// Contiguous: reading row by row walks through storage in order, with no gaps.
TEST_CASE("a new Tensor is contiguous", "[tensor][contiguous]") {
    REQUIRE(Tensor(Dims{2, 3, 4}).isContiguous());
    REQUIRE(Tensor(Dims{2, 1, 3}).isContiguous());
    REQUIRE(Tensor(Dims{}).isContiguous());
    REQUIRE(Tensor(Dims{2, 0}).isContiguous());
}

TEST_CASE("transpose can make a Tensor non-contiguous", "[tensor][contiguous]") {
    const Tensor t({3, 2});
    const Tensor u = t.transpose(0, 1);
    REQUIRE_FALSE(u.isContiguous());
    REQUIRE(t.isContiguous());
    REQUIRE(u.transpose(0, 1).isContiguous());
}

// The only index into a size-1 dimension is 0, so its stride never matters.
TEST_CASE("size-1 dimensions don't affect contiguity", "[tensor][contiguous]") {
    REQUIRE(Tensor(Dims{1, 3}).transpose(0, 1).isContiguous());

    const Tensor t({2, 1, 3});
    REQUIRE(t.transpose(0, 1).isContiguous());
    // Shape (3, 1, 2), strides (1, 3, 3): dimensions 0 and 2 are out of order.
    REQUIRE_FALSE(t.transpose(0, 2).isContiguous());
}

TEST_CASE("an empty Tensor is always contiguous", "[tensor][contiguous]") {
    REQUIRE(Tensor(Dims{2, 0}).transpose(0, 1).isContiguous());

    // Recomputing strides for (0, 4e9, 4e9) would overflow; this must not throw.
    const Tensor t({4'000'000'000, 0, 4'000'000'000});
    REQUIRE(t.transpose(0, 1).isContiguous());
}

// t is 0 1 2 / 3 4 5. As (3, 2) the same storage reads 0 1 / 2 3 / 4 5.
TEST_CASE("view gives the same elements a new shape", "[tensor][view]") {
    Tensor t({2, 3});
    t.at({0, 0}) = 0.0f;
    t.at({0, 1}) = 1.0f;
    t.at({0, 2}) = 2.0f;
    t.at({1, 0}) = 3.0f;
    t.at({1, 1}) = 4.0f;
    t.at({1, 2}) = 5.0f;

    const Tensor u = t.view({3, 2});

    REQUIRE(u.shape() == Dims{3, 2});
    REQUIRE(u.stride() == Dims{2, 1});
    REQUIRE(u.offset() == 0);
    REQUIRE(u.numElem() == 6);

    REQUIRE(u.at({0, 0}) == 0.0f);
    REQUIRE(u.at({0, 1}) == 1.0f);
    REQUIRE(u.at({1, 0}) == 2.0f);
    REQUIRE(u.at({1, 1}) == 3.0f);
    REQUIRE(u.at({2, 0}) == 4.0f);
    REQUIRE(u.at({2, 1}) == 5.0f);

    // The original is unchanged.
    REQUIRE(t.shape() == Dims{2, 3});
    REQUIRE(t.stride() == Dims{3, 1});
}

// (2, 0) in the view and (1, 1) in the original are both storage position 4.
TEST_CASE("view shares storage with the original", "[tensor][view]") {
    Tensor t({2, 3});
    Tensor u = t.view({3, 2});
    u.at({2, 0}) = 9.0f;
    REQUIRE(t.at({1, 1}) == 9.0f);
}

TEST_CASE("view throws ShapeError when the element count differs", "[tensor][view]") {
    const Tensor t({2, 3});
    REQUIRE_THROWS_AS(t.view({4, 2}), ShapeError);
    REQUIRE_THROWS_AS(t.view(Dims{}), ShapeError);
    REQUIRE_THROWS_AS(t.view({4'000'000'000, 4'000'000'000}), ShapeError);
    REQUIRE_THROWS_AS(Tensor(Dims{2, 0}).view(Dims{3}), ShapeError);
}

// -2 * -3 is 6, so the element count alone would not catch this.
TEST_CASE("view throws ShapeError for negative sizes", "[tensor][view]") {
    const Tensor t({2, 3});
    REQUIRE_THROWS_AS(t.view({-2, -3}), ShapeError);
}

TEST_CASE("view of a non-contiguous Tensor throws ShapeError", "[tensor][view]") {
    const Tensor u = Tensor(Dims{3, 2}).transpose(0, 1);
    REQUIRE_THROWS_AS(u.view(Dims{6}), ShapeError);
}

TEST_CASE("view works on a transposed Tensor that is still contiguous", "[tensor][view]") {
    Tensor t({1, 3});
    t.at({0, 0}) = 1.0f;
    t.at({0, 1}) = 2.0f;
    t.at({0, 2}) = 3.0f;

    const Tensor u = t.transpose(0, 1).view(Dims{3});
    REQUIRE(u.shape() == Dims{3});
    REQUIRE(u.stride() == Dims{1});
    REQUIRE(u.at({0}) == 1.0f);
    REQUIRE(u.at({1}) == 2.0f);
    REQUIRE(u.at({2}) == 3.0f);
}

TEST_CASE("view works on 0-d and empty Tensors", "[tensor][view]") {
    Tensor scalar(Dims{});
    scalar.at({}) = 3.5f;
    const Tensor u = scalar.view({1, 1});
    REQUIRE(u.shape() == Dims{1, 1});
    REQUIRE(u.at({0, 0}) == 3.5f);

    const Tensor e = Tensor(Dims{2, 0}).view({0, 5});
    REQUIRE(e.shape() == Dims{0, 5});
    REQUIRE(e.numElem() == 0);
}

TEST_CASE("fromData fills the Tensor row by row", "[tensor][creation]") {
    const Tensor t = Tensor::fromData({1, 2, 3, 4, 5, 6}, {2, 3});

    REQUIRE(t.shape() == Dims{2, 3});
    REQUIRE(t.stride() == Dims{3, 1});
    REQUIRE(t.numElem() == 6);

    REQUIRE(t.at({0, 0}) == 1.0f);
    REQUIRE(t.at({0, 1}) == 2.0f);
    REQUIRE(t.at({0, 2}) == 3.0f);
    REQUIRE(t.at({1, 0}) == 4.0f);
    REQUIRE(t.at({1, 1}) == 5.0f);
    REQUIRE(t.at({1, 2}) == 6.0f);
}

TEST_CASE("fromData works on 0-d and empty Tensors", "[tensor][creation]") {
    const Tensor scalar = Tensor::fromData({3.5f}, Dims{});
    REQUIRE(scalar.shape() == Dims{});
    REQUIRE(scalar.at({}) == 3.5f);

    const Tensor empty = Tensor::fromData({}, {2, 0});
    REQUIRE(empty.shape() == Dims{2, 0});
    REQUIRE(empty.numElem() == 0);
}

TEST_CASE("fromData throws ShapeError when the data doesn't fit the shape", "[tensor][creation]") {
    REQUIRE_THROWS_AS(Tensor::fromData({1, 2, 3, 4, 5}, {2, 3}), ShapeError);        // one too few
    REQUIRE_THROWS_AS(Tensor::fromData({1, 2, 3, 4, 5, 6, 7}, {2, 3}), ShapeError);  // one too many
    REQUIRE_THROWS_AS(Tensor::fromData({}, Dims{}), ShapeError);                     // 0-d needs one value
}

TEST_CASE("full, ones and zeros set every element", "[tensor][creation]") {
    struct Case {
        Tensor tensor;
        float expected;
    };
    const std::vector<Case> cases = {
        {Tensor::full({2, 3}, 2.5f), 2.5f},
        {Tensor::ones({2, 3}), 1.0f},
        {Tensor::zeros({2, 3}), 0.0f},
    };

    for (const Case& c : cases) {
        CAPTURE(c.expected);
        REQUIRE(c.tensor.shape() == Dims{2, 3});
        REQUIRE(c.tensor.numElem() == 6);
        for (std::int64_t i = 0; i < 2; ++i) {
            for (std::int64_t j = 0; j < 3; ++j) {
                CAPTURE(i, j);
                REQUIRE(c.tensor.at({i, j}) == c.expected);
            }
        }
    }
}

TEST_CASE("creation functions throw ShapeError for negative sizes", "[tensor][creation]") {
    // -2 * -3 is 6, so the element count alone would not catch this.
    REQUIRE_THROWS_AS(Tensor::fromData({1, 2, 3, 4, 5, 6}, {-2, -3}), ShapeError);
    REQUIRE_THROWS_AS(Tensor::full({2, -3}, 1.0f), ShapeError);
    REQUIRE_THROWS_AS(Tensor::ones({2, -3}), ShapeError);
    REQUIRE_THROWS_AS(Tensor::zeros({2, -3}), ShapeError);
}
