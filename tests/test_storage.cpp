#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

#include <fluxion/device.h>
#include <fluxion/storage.h>

using fluxion::Device;
using fluxion::Storage;

// Compile-time checks: if one of these is wrong, this file doesn't build.
static_assert(!std::is_copy_constructible_v<Storage>);
static_assert(!std::is_copy_assignable_v<Storage>);
static_assert(!std::is_move_constructible_v<Storage>);
static_assert(!std::is_move_assignable_v<Storage>);
// Storage s = 24; must not compile (the constructor is explicit).
static_assert(!std::is_convertible_v<std::size_t, Storage>);
// A const Storage only gives out read-only bytes.
static_assert(std::is_same_v<decltype(std::declval<Storage&>().data()), std::byte*>);
static_assert(std::is_same_v<decltype(std::declval<const Storage&>().data()), const std::byte*>);

TEST_CASE("Storage reports its size and defaults to the CPU", "[storage]") {
    const Storage s(24);
    REQUIRE(s.nbytes() == 24);
    REQUIRE((s.device() == Device::cpu));
}

TEST_CASE("Storage accepts an explicit device", "[storage]") {
    const Storage s(24, Device::cpu);
    REQUIRE(s.nbytes() == 24);
    REQUIRE((s.device() == Device::cpu));
}

TEST_CASE("new Storage is filled with zeros", "[storage]") {
    const Storage s(24);
    for (std::size_t i = 0; i < 24; ++i) {
        CAPTURE(i);
        REQUIRE(std::to_integer<int>(s.data()[i]) == 0);
    }
}

TEST_CASE("bytes written to Storage can be read back", "[storage]") {
    Storage s(24);
    s.data()[0] = std::byte{7};
    s.data()[23] = std::byte{255};

    const Storage& view = s;
    REQUIRE(std::to_integer<int>(s.data()[0]) == 7);
    REQUIRE(std::to_integer<int>(view.data()[0]) == 7);
    REQUIRE(std::to_integer<int>(view.data()[23]) == 255);
    // The byte next to a written one is untouched.
    REQUIRE(std::to_integer<int>(view.data()[1]) == 0);
}

TEST_CASE("Storage of 0 bytes is allowed", "[storage]") {
    const Storage s(0);
    REQUIRE(s.nbytes() == 0);
}
