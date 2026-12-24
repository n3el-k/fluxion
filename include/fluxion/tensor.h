#pragma once

#include <vector>
#include <memory>
#include <cstdint>

#include "fluxion/storage.h"
#include "fluxion/dtype.h"

namespace fluxion {

    // A shape, a list of strides, or a list of indices: one entry per dimension.
    using Dims = std::vector<std::int64_t>;

    class Tensor {
    public:

        explicit Tensor(const Dims& shape, DType dtype = DType::float32);

        // Tensor creation
        static Tensor fromData(const std::vector<float>& data, const Dims& shape);
        static Tensor full(const Dims& shape, float value);
        static Tensor ones(const Dims& shape);
        static Tensor zeros(const Dims& shape);
        
        float& at(const Dims& indices);
        float at(const Dims& indices) const;

        Tensor transpose(std::size_t a, std::size_t b) const;
        Tensor view(const Dims& shape) const;
        
        bool isContiguous() const;

        // Getters
        const Dims& shape() const { return shape_; }
        const Dims& stride() const { return stride_; }
        std::int64_t numElem() const { return numElem_; }
        DType dtype() const { return dtype_; }
        std::int64_t offset() const { return offset_; }

        // Gives the start of the storage. Offset has to be applied.
        // No bounds checking done
        float* storageStart();
        const float* storageStart() const;

    private:

        std::int64_t position(const Dims& indices) const;
        void checkAccess(const Dims& indices) const;

        Dims shape_;
        std::int64_t numElem_ {};
        Dims stride_ {};
        std::int64_t offset_ {};
        
        DType dtype_;

        std::shared_ptr<Storage> storage_;
    };
}
