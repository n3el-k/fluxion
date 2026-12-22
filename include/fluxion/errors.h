#pragma once

#include <stdexcept>
#include <string>

namespace fluxion {

    class ShapeError : public std::invalid_argument {
    public:
        explicit ShapeError(const std::string& message) : std::invalid_argument(message) {}
    };

    class IndexError : public std::out_of_range {
    public:
        explicit IndexError(const std::string& message) : std::out_of_range(message) {}
    };

    class DTypeError : public std::invalid_argument {
    public:
        explicit DTypeError(const std::string& message) : std::invalid_argument(message) {}
    };

}