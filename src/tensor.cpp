#include <vector>
#include <memory>
#include <string>
#include <cstdint>

#include "fluxion/tensor.h"
#include "fluxion/errors.h"
#include "fluxion/dtype.h"
#include "fluxion/storage.h"

namespace {

    std::vector<std::int64_t> calcStrides(const std::vector<std::int64_t>& shape) {
        
        std::vector<std::int64_t> strides (shape.size());

        if (shape.size() == 0) { return strides; }

        strides[shape.size() - 1] = 1;

        for (std::size_t i = shape.size() - 1; i >= 1; i--) {
            strides[i - 1] = strides[i] * shape[i];
        }
        
        return strides;
    }

    std::int64_t calcNumElem(const std::vector<std::int64_t>& shape) {

        std::int64_t num {1};
        for (std::int64_t dim : shape) {
            num *= dim;
        }
        return num;
    }

    void checkShape(const std::vector<std::int64_t>& shape) {
        
        for (auto dim : shape ) {
            if (dim < 0) {
                throw fluxion::ShapeError("Invalid tensor shape: " + std::to_string(dim));
            }
        }
    }
}

namespace fluxion {

    Tensor::Tensor(const std::vector<std::int64_t>& shape, DType dtype)
        : shape_(shape), dtype_(dtype) {

            checkShape(shape);
            numElem_ = calcNumElem(shape);
            stride_ = calcStrides(shape_);

            storage_ = std::make_shared<Storage>(static_cast<std::size_t>(numElem_) * elementSize(dtype_));
        }
}