#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <vector>

#include <fluxion/errors.h>
#include <fluxion/ops.h>
#include <fluxion/tensor.h>

using fluxion::add;
using fluxion::Dims;
using fluxion::div;
using fluxion::mul;
using fluxion::ShapeError;
using fluxion::sub;
using fluxion::Tensor;

namespace {

// Checks a (2, 3) Tensor against its six values, written row by row.
void requireValues(const Tensor& t, const std::vector<float>& expected) {
    REQUIRE(t.shape() == Dims{2, 3});
    REQUIRE(t.at({0, 0}) == expected[0]);
    REQUIRE(t.at({0, 1}) == expected[1]);
    REQUIRE(t.at({0, 2}) == expected[2]);
    REQUIRE(t.at({1, 0}) == expected[3]);
    REQUIRE(t.at({1, 1}) == expected[4]);
    REQUIRE(t.at({1, 2}) == expected[5]);
}

// [0 1 2]
// [3 4 5]
Tensor makeA() {
    return Tensor::fromData({0, 1, 2, 3, 4, 5}, {2, 3});
}

// 0 to 5 stored as (3, 2), then transposed to (2, 3). Memory order is still
// 0 1 2 3 4 5, so an op that ignores strides gets the wrong answer.
// [0 2 4]
// [1 3 5]
Tensor makeTransposed() {
    return Tensor::fromData({0, 1, 2, 3, 4, 5}, {3, 2}).transpose(0, 1);
}

}  // namespace

// All expected values in this file are worked out by hand.

TEST_CASE("add, sub and mul work element by element", "[ops]") {
    const Tensor a = makeA();
    const Tensor b = Tensor::fromData({10, 20, 30, 40, 50, 60}, {2, 3});

    requireValues(add(a, b), {10, 21, 32, 43, 54, 65});
    requireValues(sub(a, b), {-10, -19, -28, -37, -46, -55});
    requireValues(mul(a, b), {0, 20, 60, 120, 200, 300});
}

TEST_CASE("ops follow strides when the second input is transposed", "[ops]") {
    const Tensor a = makeA();
    const Tensor t = makeTransposed();

    requireValues(add(a, t), {0, 3, 6, 4, 7, 10});
    requireValues(sub(a, t), {0, -1, -2, 2, 1, 0});
    requireValues(mul(a, t), {0, 2, 8, 3, 12, 25});
}

// sub also has the opposite signs to the test above, which catches swapped inputs.
TEST_CASE("ops follow strides when the first input is transposed", "[ops]") {
    const Tensor a = makeA();
    const Tensor t = makeTransposed();

    requireValues(add(t, a), {0, 3, 6, 4, 7, 10});
    requireValues(sub(t, a), {0, 1, 2, -2, -1, 0});
    requireValues(mul(t, a), {0, 2, 8, 3, 12, 25});
}

TEST_CASE("ops follow strides when both inputs are transposed", "[ops]") {
    const Tensor t = makeTransposed();

    requireValues(add(t, t), {0, 4, 8, 2, 6, 10});
    requireValues(sub(t, t), {0, 0, 0, 0, 0, 0});
    requireValues(mul(t, t), {0, 4, 16, 1, 9, 25});
}

TEST_CASE("ops work on 0-d Tensors", "[ops]") {
    const Tensor a = Tensor::full(Dims{}, 2.0f);
    const Tensor b = Tensor::full(Dims{}, 3.5f);

    REQUIRE(add(a, b).shape() == Dims{});
    REQUIRE(add(a, b).at({}) == 5.5f);
    REQUIRE(sub(a, b).at({}) == -1.5f);
    REQUIRE(mul(a, b).at({}) == 7.0f);
}

TEST_CASE("ops on empty Tensors give an empty Tensor", "[ops]") {
    const Tensor a(Dims{2, 0});
    const Tensor b(Dims{2, 0});

    for (const Tensor& out : {add(a, b), sub(a, b), mul(a, b)}) {
        REQUIRE(out.shape() == Dims{2, 0});
        REQUIRE(out.numElem() == 0);
    }
}

TEST_CASE("ops throw ShapeError when the shapes don't match", "[ops]") {
    const Tensor a = makeA();
    const Tensor sameCount = Tensor::ones({3, 2});
    const Tensor flat = Tensor::ones({6});

    REQUIRE_THROWS_AS(add(a, sameCount), ShapeError);
    REQUIRE_THROWS_AS(sub(a, sameCount), ShapeError);
    REQUIRE_THROWS_AS(mul(a, sameCount), ShapeError);
    REQUIRE_THROWS_AS(add(a, flat), ShapeError);
    REQUIRE_THROWS_AS(sub(a, flat), ShapeError);
    REQUIRE_THROWS_AS(mul(a, flat), ShapeError);
}

// Writing to each result afterwards also checks it has its own storage.
TEST_CASE("ops leave their inputs unchanged", "[ops]") {
    const Tensor a = makeA();
    const Tensor t = makeTransposed();

    Tensor sum = add(a, t);
    Tensor difference = sub(a, t);
    Tensor product = mul(a, t);
    sum.at({0, 0}) = 99.0f;
    difference.at({0, 0}) = 99.0f;
    product.at({0, 0}) = 99.0f;

    requireValues(a, {0, 1, 2, 3, 4, 5});
    requireValues(t, {0, 2, 4, 1, 3, 5});
}

// The div inputs are powers of two, so every finite result is exact and == is safe.

TEST_CASE("div works element by element", "[ops]") {
    const Tensor a = Tensor::fromData({1, 2, 4, 8, 16, 32}, {2, 3});
    const Tensor b = Tensor::fromData({2, 2, 8, 2, 32, 4}, {2, 3});

    requireValues(div(a, b), {0.5f, 1, 0.5f, 4, 0.5f, 8});
    requireValues(div(b, a), {2, 1, 2, 0.25f, 2, 0.125f});
}

TEST_CASE("div follows strides and leaves its inputs unchanged", "[ops]") {
    // [1 4 16]
    // [2 8 32]
    const Tensor u = Tensor::fromData({1, 2, 4, 8, 16, 32}, {3, 2}).transpose(0, 1);
    // [2 8 16]
    // [1 4 64]
    const Tensor t = Tensor::fromData({2, 1, 8, 4, 16, 64}, {3, 2}).transpose(0, 1);

    Tensor quotient = div(u, t);
    requireValues(quotient, {0.5f, 0.5f, 1, 2, 2, 0.5f});

    // Writing to the result also checks it has its own storage.
    quotient.at({0, 0}) = 99.0f;
    requireValues(u, {1, 4, 16, 2, 8, 32});
    requireValues(t, {2, 8, 16, 1, 4, 64});
}

TEST_CASE("div works on 0-d Tensors", "[ops]") {
    const Tensor out = div(Tensor::full(Dims{}, 7.0f), Tensor::full(Dims{}, 2.0f));

    REQUIRE(out.shape() == Dims{});
    REQUIRE(out.at({}) == 3.5f);
}

TEST_CASE("div on empty Tensors gives an empty Tensor", "[ops]") {
    const Tensor out = div(Tensor(Dims{2, 0}), Tensor(Dims{2, 0}));

    REQUIRE(out.shape() == Dims{2, 0});
    REQUIRE(out.numElem() == 0);
}

TEST_CASE("div by zero gives inf or nan", "[ops]") {
    const Tensor out = div(Tensor::fromData({1, -1, 0}, {3}), Tensor::zeros({3}));
    const float inf = std::numeric_limits<float>::infinity();

    REQUIRE(out.at({0}) == inf);
    REQUIRE(out.at({1}) == -inf);
    REQUIRE(std::isnan(out.at({2})));
}
