#include <vector>
#include <memory>
#include <string>
#include <cstdint>
#include <limits>
#include <utility>

#include "fluxion/tensor.h"
#include "fluxion/errors.h"
#include "fluxion/dtype.h"
#include "fluxion/storage.h"

namespace {

    // Returns a * b, or throws ShapeError if it doesn't fit in an int64_t.
    // Both must be non-negative (checkShape runs first).
    std::int64_t checkedMul(std::int64_t a, std::int64_t b) {

        if (b != 0 && a > std::numeric_limits<std::int64_t>::max() / b) {
            throw fluxion::ShapeError("Numeric overflow. Invalid shape size");
        }

        return a * b;
    }

    std::vector<std::int64_t> calcStrides(const std::vector<std::int64_t>& shape) {
        
        std::vector<std::int64_t> strides (shape.size());

        if (shape.size() == 0) { return strides; }

        strides[shape.size() - 1] = 1;

        for (std::size_t i = shape.size() - 1; i >= 1; i--) {
            strides[i - 1] = checkedMul(strides[i], shape[i]);
        }
        
        return strides;
    }

    std::int64_t calcNumElem(const std::vector<std::int64_t>& shape) {

        std::int64_t num {1};
        for (std::int64_t dim : shape) {
            num = checkedMul(num, dim);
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
            
            const std::int64_t nbytes = checkedMul(numElem_, static_cast<std::int64_t>(elementSize(dtype_)));
            storage_ = std::make_shared<Storage>(static_cast<std::size_t>(nbytes));
        }

        float &Tensor::at(const std::vector<std::int64_t>& indices)
        {
            checkAccess(indices);
            std::int64_t pos = position(indices);
            float* start = reinterpret_cast<float*>(storage_->data());
            return start[pos];
        }

        float Tensor::at(const std::vector<std::int64_t>& indices) const
        {
            checkAccess(indices);
            std::int64_t pos = position(indices);
            const float* start = reinterpret_cast<float*>(storage_->data());
            return start[pos];
        }

        Tensor Tensor::transpose(std::size_t a, std::size_t b) const
        {
            // Check that the input dims are valid
            if (a >= shape_.size() || b >= shape_.size()) {
                throw IndexError("Transpose dimension out of range");
            }

            Tensor out = *this;
            std::swap(out.shape_[a], out.shape_[b]);
            std::swap(out.stride_[a], out.stride_[b]);
            return out;
        }

        Tensor Tensor::view(const std::vector<std::int64_t> &shape) const
        {
            // Perform checks
            checkShape(shape);
            if (!isContiguous()) {
                throw ShapeError("Tensor is currently not contiguous. Can not create a new view");
            }
            if (calcNumElem(shape) != numElem_) {
                throw ShapeError("Provided shape with: " + std::to_string(calcNumElem(shape)) + 
                    " elements does not match number of elements currently in tensor " + std::to_string(numElem_));
            }

            Tensor out = *this;
            out.shape_ = shape;
            out.stride_ = calcStrides(out.shape_);
            return out;
        }
        
        bool Tensor::isContiguous() const
        {
            if (numElem_ == 0) return true;
            auto expected_strides = calcStrides(shape_);
            for (std::size_t i = 0; i < shape_.size(); ++i) {
                if (shape_[i] == 1) continue; // only possible indices for dim is 0
                if (stride_[i] != expected_strides[i]) return false;
            }

            return true;
        }

        std::int64_t Tensor::position(const std::vector<std::int64_t>& indices) const
        {
            std::int64_t idx {offset_};
            for (std::size_t i = 0; i < indices.size(); ++i) {
                idx += stride_[i] * indices[i];
            }
            return idx;
        }

        void Tensor::checkAccess(const std::vector<std::int64_t>& indices) const
        {
            // Confirm indices are valid
            if (indices.size() != shape_.size()) {
                throw IndexError("Expected " + std::to_string(shape_.size()) + " indices, got " + std::to_string(indices.size()));
            }
            if (dtype_ != DType::float32) {
                throw DTypeError("Invalid DType for tensor");
            }
            for (std::size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] >= shape_[i] || indices[i] < 0) {
                    throw IndexError("Invalid index given: " + std::to_string(indices[i]));
                }
            }
        }
}
