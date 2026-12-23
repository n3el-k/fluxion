#pragma once

#include <vector>
#include <memory>
#include <cstdint>

#include "fluxion/storage.h"
#include "fluxion/dtype.h"

namespace fluxion {

    class Tensor {
    public:

        explicit Tensor(const std::vector<std::int64_t>& shape, DType dtype = DType::float32);

        float& at(const std::vector<std::int64_t>& indices);
        float at(const std::vector<std::int64_t>& indices) const;

        Tensor transpose(std::size_t a, std::size_t b) const;
        Tensor view(const std::vector<std::int64_t>& shape) const;
        
        bool isContiguous() const;

        // Getters
        const std::vector<std::int64_t>& shape() const { return shape_; }
        const std::vector<std::int64_t>& stride() const { return stride_; }
        std::int64_t numElem() const { return numElem_; }
        DType dtype() const { return dtype_; }
        std::int64_t offset() const { return offset_; }
 
    private:

        std::int64_t position(const std::vector<std::int64_t>& indices) const;
        void checkAccess(const std::vector<std::int64_t>& indices) const;

        std::vector<std::int64_t> shape_;
        std::int64_t numElem_ {};
        std::vector<std::int64_t> stride_ {};
        std::int64_t offset_ {};
        
        DType dtype_;

        std::shared_ptr<Storage> storage_;
    };
}
