#include <vector>
#include <memory>
#include <string>
#include <cstdint>
#include <algorithm>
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

    fluxion::Dims calcStrides(const fluxion::Dims& shape) {
        
        fluxion::Dims strides (shape.size());

        if (shape.size() == 0) { return strides; }

        strides[shape.size() - 1] = 1;

        for (std::size_t i = shape.size() - 1; i >= 1; i--) {
            strides[i - 1] = checkedMul(strides[i], shape[i]);
        }
        
        return strides;
    }

    std::int64_t calcNumElem(const fluxion::Dims& shape) {

        std::int64_t num {1};
        for (std::int64_t dim : shape) {
            num = checkedMul(num, dim);
        }
        return num;
    }

    void checkShape(const fluxion::Dims& shape) {
        
        for (auto dim : shape ) {
            if (dim < 0) {
                throw fluxion::ShapeError("Invalid tensor shape: " + std::to_string(dim));
            }
        }
    }
}

namespace fluxion {

    Tensor::Tensor(const Dims& shape, DType dtype)
        : shape_(shape), dtype_(dtype) {

            checkShape(shape);
            numElem_ = calcNumElem(shape);
            stride_ = calcStrides(shape_);
            
            const std::int64_t nbytes = checkedMul(numElem_, static_cast<std::int64_t>(elementSize(dtype_)));
            storage_ = std::make_shared<Storage>(static_cast<std::size_t>(nbytes));
        }

        Tensor Tensor::fromData(const std::vector<float>& data, const Dims& shape)
        {
            Tensor out {shape};
            if (static_cast<std::int64_t>(data.size()) != out.numElem_) {
                throw ShapeError("Data size of " + std::to_string(data.size()) + 
                " does not match number of elements " + std::to_string(out.numElem_));
            }
            std::copy(data.begin(), data.end(), out.storageStart());
            return out;
        }
        
        Tensor Tensor::full(const Dims &shape, float value)
        {
            Tensor out {shape};

            std::fill_n(out.storageStart(), out.numElem_, value);
            return out;
        }

        Tensor Tensor::ones(const Dims &shape)
        {
            return full(shape, 1.0f);
        }

        Tensor Tensor::zeros(const Dims &shape)
        {
            return Tensor{shape};
        }

        float &Tensor::at(const Dims &indices)
        {
            checkAccess(indices);
            std::int64_t pos = position(indices);
            return storageStart()[pos];
        }

        float Tensor::at(const Dims& indices) const
        {
            checkAccess(indices);
            std::int64_t pos = position(indices);
            return storageStart()[pos];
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

        Tensor Tensor::view(const Dims &shape) const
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
        
        const float* Tensor::storageStart() const
        {
            if (dtype_ != DType::float32) {
                throw DTypeError("Invalid DType for tensor");
            }
            return reinterpret_cast<float*>(storage_->data());
        }

        float* Tensor::storageStart() {

            if (dtype_ != DType::float32) {
                throw DTypeError("Invalid DType for tensor");
            }
            return reinterpret_cast<float*>(storage_->data());
        }

        std::int64_t Tensor::position(const Dims& indices) const
        {
            std::int64_t idx {offset_};
            for (std::size_t i = 0; i < indices.size(); ++i) {
                idx += stride_[i] * indices[i];
            }
            return idx;
        }

        void Tensor::checkAccess(const Dims& indices) const
        {
            // Confirm indices are valid
            if (indices.size() != shape_.size()) {
                throw IndexError("Expected " + std::to_string(shape_.size()) + " indices, got " + std::to_string(indices.size()));
            }
            for (std::size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] >= shape_[i] || indices[i] < 0) {
                    throw IndexError("Invalid index given: " + std::to_string(indices[i]));
                }
            }
        }
}
