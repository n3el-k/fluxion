#pragma once
#include <cstddef>
#include "fluxion/errors.h"

namespace fluxion {

    enum class DType {
        float32
    };

    constexpr std::size_t elementSize(DType dtype) {
        static_assert(sizeof(float) == 4);
        switch (dtype) {

            case DType::float32:
                return sizeof(float);            
        }

        throw DTypeError("Wrong type. Only float32 is currently supported");
    }
}