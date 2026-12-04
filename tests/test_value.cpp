#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <fluxion/value.h>

using fluxion::Value;

// Exact == is fine here: 3.0 is stored and read back with no arithmetic.

TEST_CASE("Value stores the number it was given", "[value]") {
    Value x(3.0);
    REQUIRE(x.getValue() == 3.0);
}

TEST_CASE("a const Value can be read", "[value]") {
    const Value x(3.0);
    REQUIRE(x.getValue() == 3.0);
}

TEST_CASE("a copied Value reads the same number", "[value]") {
    Value x(3.0);
    Value y = x;
    REQUIRE(y.getValue() == 3.0);
}

// ---- operator+ (forward) ----
// Small whole numbers are exact in a double, so == is still fine.

TEST_CASE("adding two Values", "[value][add]") {
    Value x(2.0);
    Value y(3.0);
    Value sum = x + y;
    REQUIRE(sum.getValue() == 5.0);
}

TEST_CASE("adding a Value and a double, in either order", "[value][add]") {
    REQUIRE((Value(2.0) + 3.0).getValue() == 5.0);
    REQUIRE((2.0 + Value(3.0)).getValue() == 5.0);
}

TEST_CASE("adding a Value to itself", "[value][add]") {
    Value x(3.0);
    REQUIRE((x + x).getValue() == 6.0);
}

TEST_CASE("adding leaves the inputs unchanged", "[value][add]") {
    Value x(2.0);
    Value y(3.0);
    Value sum = x + y;
    REQUIRE(sum.getValue() == 5.0);
    REQUIRE(x.getValue() == 2.0);
    REQUIRE(y.getValue() == 3.0);
}

TEST_CASE("adding const Values", "[value][add]") {
    const Value x(2.0);
    const Value y(3.0);
    REQUIRE((x + y).getValue() == 5.0);
}

// ---- operator* (forward) ----

TEST_CASE("multiplying two Values", "[value][mul]") {
    Value x(2.0);
    Value y(3.0);
    Value product = x * y;
    REQUIRE(product.getValue() == 6.0);
}

TEST_CASE("multiplying a Value and a double, in either order", "[value][mul]") {
    REQUIRE((Value(2.0) * 3.0).getValue() == 6.0);
    REQUIRE((2.0 * Value(3.0)).getValue() == 6.0);
}

TEST_CASE("multiplying a Value by itself", "[value][mul]") {
    Value x(3.0);
    REQUIRE((x * x).getValue() == 9.0);
}

TEST_CASE("multiplying by zero", "[value][mul]") {
    Value x(3.0);
    REQUIRE((x * 0.0).getValue() == 0.0);
}

TEST_CASE("multiplying leaves the inputs unchanged", "[value][mul]") {
    Value x(2.0);
    Value y(3.0);
    Value product = x * y;
    REQUIRE(product.getValue() == 6.0);
    REQUIRE(x.getValue() == 2.0);
    REQUIRE(y.getValue() == 3.0);
}

TEST_CASE("chaining + and *", "[value][add][mul]") {
    Value x(3.0);
    Value y(4.0);
    Value p = x + y;
    Value q = p * x;
    REQUIRE(p.getValue() == 7.0);
    REQUIRE(q.getValue() == 21.0);
}

TEST_CASE("gradient is unchanged without backwards") {
    Value x(3.0);
    Value y(4.0);
    Value p = x + y;
    Value q = p * x;
    REQUIRE(p.getGrad() == 0);
    REQUIRE(q.getGrad() == 0);
}

// ---- backward() for a single operation ----
// Expected gradients were worked out by hand.

TEST_CASE("backward through one addition", "[value][grad][add]") {
    Value a(2.0);
    Value b(3.0);
    Value c = a + b;
    c.backward();
    REQUIRE(c.getGrad() == 1.0);
    REQUIRE(a.getGrad() == 1.0);
    REQUIRE(b.getGrad() == 1.0);
}

TEST_CASE("backward through one multiplication", "[value][grad][mul]") {
    Value a(2.0);
    Value b(3.0);
    Value c = a * b;
    c.backward();
    REQUIRE(c.getGrad() == 1.0);
    REQUIRE(a.getGrad() == 3.0);
    REQUIRE(b.getGrad() == 2.0);
}

TEST_CASE("backward adds up both uses in x + x", "[value][grad][add]") {
    Value x(3.0);
    Value c = x + x;
    c.backward();
    REQUIRE(c.getGrad() == 1.0);
    REQUIRE(x.getGrad() == 2.0);
}

TEST_CASE("backward adds up both uses in x * x", "[value][grad][mul]") {
    Value x(3.0);
    Value c = x * x;
    c.backward();
    REQUIRE(c.getGrad() == 1.0);
    REQUIRE(x.getGrad() == 6.0);
}

TEST_CASE("backward on a leaf sets its own gradient to 1", "[value][grad]") {
    Value x(3.0);
    x.backward();
    REQUIRE(x.getGrad() == 1.0);
}

// ---- backward() through a whole graph ----
// Expected gradients were worked out by hand.

namespace {
    // p is a local variable here, so only q's inputs keep its node alive.
    Value makeQ(const Value& x, const Value& y) {
        Value p = x + y;
        return p * x;
    }
}

TEST_CASE("backward when a is used by both c and d", "[value][grad][graph]") {
    Value a(2.0);
    Value b(3.0);
    Value c = a * b;
    Value d = c + a;
    d.backward();
    CHECK(d.getGrad() == 1.0);
    CHECK(c.getGrad() == 1.0);
    CHECK(b.getGrad() == 2.0);
    CHECK(a.getGrad() == 4.0);
}

TEST_CASE("backward when x is used by both p and q", "[value][grad][graph]") {
    Value x(3.0);
    Value y(4.0);
    Value p = x + y;
    Value q = p * x;
    q.backward();
    CHECK(q.getGrad() == 1.0);
    CHECK(p.getGrad() == 3.0);
    CHECK(y.getGrad() == 3.0);
    CHECK(x.getGrad() == 10.0);
}

// The next two differ only in the order of d's inputs. Both must wait until
// b's gradient is complete before b passes it on.
TEST_CASE("backward waits for every user, d = b + c", "[value][grad][graph]") {
    Value a(1.0);
    Value b = a + 1.0;
    Value c = b + b;
    Value d = b + c;
    d.backward();
    CHECK(d.getGrad() == 1.0);
    CHECK(c.getGrad() == 1.0);
    CHECK(b.getGrad() == 3.0);
    CHECK(a.getGrad() == 3.0);
}

TEST_CASE("backward waits for every user, d = c + b", "[value][grad][graph]") {
    Value a(1.0);
    Value b = a + 1.0;
    Value c = b + b;
    Value d = c + b;
    d.backward();
    CHECK(d.getGrad() == 1.0);
    CHECK(c.getGrad() == 1.0);
    CHECK(b.getGrad() == 3.0);
    CHECK(a.getGrad() == 3.0);
}

TEST_CASE("backward works after an inner variable is gone", "[value][grad][graph]") {
    Value x(3.0);
    Value y(4.0);
    Value q = makeQ(x, y);
    q.backward();
    CHECK(q.getGrad() == 1.0);
    CHECK(y.getGrad() == 3.0);
    CHECK(x.getGrad() == 10.0);
}

TEST_CASE("a second backward resets instead of accumulating", "[value][grad][graph]") {
    Value x(3.0);
    Value y(4.0);
    Value p = x + y;
    Value q = p * x;
    q.backward();
    q.backward();
    CHECK(q.getGrad() == 1.0);
    CHECK(p.getGrad() == 3.0);
    CHECK(y.getGrad() == 3.0);
    CHECK(x.getGrad() == 10.0);
}

// ---- relu ----
// Expected values and gradients were worked out by hand.

TEST_CASE("relu of a positive number", "[value][grad][relu]") {
    Value x(3.0);
    Value q = relu(x);
    q.backward();
    CHECK(q.getValue() == 3.0);
    CHECK(q.getGrad() == 1.0);
    CHECK(x.getGrad() == 1.0);
}

TEST_CASE("relu of a negative number", "[value][grad][relu]") {
    Value x(-2.0);
    Value q = relu(x);
    q.backward();
    CHECK(q.getValue() == 0.0);
    CHECK(q.getGrad() == 1.0);
    CHECK(x.getGrad() == 0.0);
}

// relu has a corner at 0. We chose 0 as its derivative there.
TEST_CASE("relu of zero", "[value][grad][relu]") {
    Value x(0.0);
    Value q = relu(x);
    q.backward();
    CHECK(q.getValue() == 0.0);
    CHECK(q.getGrad() == 1.0);
    CHECK(x.getGrad() == 0.0);
}

TEST_CASE("relu passes gradient back through a positive product", "[value][grad][relu][graph]") {
    Value x(2.0);
    Value y(3.0);
    Value q = relu(x * y);
    q.backward();
    CHECK(q.getValue() == 6.0);
    CHECK(x.getGrad() == 3.0);
    CHECK(y.getGrad() == 2.0);
}

TEST_CASE("relu blocks gradient from a negative product", "[value][grad][relu][graph]") {
    Value x(-2.0);
    Value y(3.0);
    Value q = relu(x * y);
    q.backward();
    CHECK(q.getValue() == 0.0);
    CHECK(x.getGrad() == 0.0);
    CHECK(y.getGrad() == 0.0);
}

TEST_CASE("relu's input is also used directly", "[value][grad][relu][graph]") {
    Value x(3.0);
    Value q = relu(x) * x;
    q.backward();
    CHECK(q.getValue() == 9.0);
    CHECK(x.getGrad() == 6.0);
}

// relu's own gradient is 4 here, so it must not just pass on 1.
TEST_CASE("relu multiplies by its own gradient", "[value][grad][relu][graph]") {
    Value x(3.0);
    Value y(4.0);
    Value q = relu(x) * y;
    q.backward();
    CHECK(q.getValue() == 12.0);
    CHECK(x.getGrad() == 4.0);
    CHECK(y.getGrad() == 3.0);
}

// x gets 1 directly from the +. relu must add 0, not overwrite it.
TEST_CASE("relu keeps gradient from another path", "[value][grad][relu][graph]") {
    Value x(-2.0);
    Value q = relu(x) + x;
    q.backward();
    CHECK(q.getValue() == -2.0);
    CHECK(x.getGrad() == 1.0);
}

// ---- tanh ----
// Reference values come from Python's math.tanh, not from this library.

using Catch::Matchers::WithinAbs;

namespace {
    constexpr double tol = 1e-12;
}

TEST_CASE("tanh of zero", "[value][grad][tanh]") {
    Value x(0.0);
    Value q = tanh(x);
    q.backward();
    CHECK(q.getValue() == 0.0);
    CHECK(q.getGrad() == 1.0);
    CHECK(x.getGrad() == 1.0);
}

TEST_CASE("tanh of a positive and a negative number", "[value][grad][tanh]") {
    Value x(0.5);
    Value q = tanh(x);
    q.backward();
    CHECK_THAT(q.getValue(), WithinAbs(0.46211715726000974, tol));
    CHECK_THAT(x.getGrad(), WithinAbs(0.7864477329659274, tol));

    Value y(-0.5);
    Value r = tanh(y);
    r.backward();
    CHECK_THAT(r.getValue(), WithinAbs(-0.46211715726000974, tol));
    CHECK_THAT(y.getGrad(), WithinAbs(0.7864477329659274, tol));
}

TEST_CASE("tanh is flat for large inputs", "[value][grad][tanh]") {
    Value x(20.0);
    Value q = tanh(x);
    q.backward();
    CHECK_THAT(q.getValue(), WithinAbs(1.0, tol));
    CHECK_THAT(x.getGrad(), WithinAbs(0.0, tol));
}

TEST_CASE("tanh of a product", "[value][grad][tanh][graph]") {
    Value x(0.5);
    Value y(2.0);
    Value q = tanh(x * y);
    q.backward();
    CHECK_THAT(q.getValue(), WithinAbs(0.7615941559557649, tol));
    CHECK_THAT(x.getGrad(), WithinAbs(0.8399486832280523, tol));
    CHECK_THAT(y.getGrad(), WithinAbs(0.20998717080701307, tol));
}

// tanh's own gradient is 4 here, so it must not just pass on its local.
TEST_CASE("tanh multiplies by its own gradient", "[value][grad][tanh][graph]") {
    Value x(0.5);
    Value y(4.0);
    Value q = tanh(x) * y;
    q.backward();
    CHECK_THAT(q.getValue(), WithinAbs(1.848468629040039, tol));
    CHECK_THAT(x.getGrad(), WithinAbs(3.1457909318637096, tol));
    CHECK_THAT(y.getGrad(), WithinAbs(0.46211715726000974, tol));
}

// x also gets 1 directly from the +, so tanh must add to it.
TEST_CASE("tanh keeps gradient from another path", "[value][grad][tanh][graph]") {
    Value x(0.5);
    Value q = tanh(x) + x;
    q.backward();
    CHECK_THAT(q.getValue(), WithinAbs(0.9621171572600098, tol));
    CHECK_THAT(x.getGrad(), WithinAbs(1.7864477329659274, tol));
}
