#include "fluxion/ops.h"
#include "fluxion/errors.h"

namespace {

    void step(fluxion::Dims& currIdx, const fluxion::Dims& shape) {

        for (std::size_t i = shape.size(); i >= 1; i--) {

            if (currIdx[i-1] >= shape[i-1] - 1) {
                currIdx[i-1] = 0;
                continue;
            }
            currIdx[i-1]++;
            break;
        }
    }

    std::int64_t position(const fluxion::Tensor& tensor, const fluxion::Dims& indices) {
        std::int64_t idx {tensor.offset()};
        for (std::size_t i = 0; i < indices.size(); ++i) {
            idx += tensor.stride()[i] * indices[i];
        }
        return idx;
    }

    fluxion::Tensor elementwise(const fluxion::Tensor& a, const fluxion::Tensor& b, auto operation) {
        if (a.shape() != b.shape()) {
            throw fluxion::ShapeError("Tensor shapes must match.");
        }
        if (a.dtype() != b.dtype()) {
            throw fluxion::DTypeError("Tensor types must match");
        }

        fluxion::Tensor out {a.shape(), a.dtype()};

        const float* aStart = a.storageStart();
        const float* bStart = b.storageStart();
        float* oStart = out.storageStart();

        fluxion::Dims index(a.shape().size(), 0);
        for (std::int64_t n = 0; n < out.numElem(); ++n) {
            const std::int64_t aPos = position(a, index);
            const std::int64_t bPos = position(b, index);
            const std::int64_t oPos = position(out, index);
            oStart[oPos] = operation(aStart[aPos], bStart[bPos]);
            step(index, a.shape());
        }
        return out;
    }
}

namespace fluxion {

    Tensor add(const Tensor& a, const Tensor& b) {
        return elementwise(a, b, [](float x, float y){return x + y; });
    }

    Tensor sub(const Tensor &a, const Tensor &b)
    {
        return elementwise(a, b, [](float x, float y){return x - y; });
    }
    Tensor mul(const Tensor &a, const Tensor &b)
    {
        return elementwise(a, b, [](float x, float y){return x * y; });
    }

    Tensor div(const Tensor& a, const Tensor& b) {
        return elementwise(a, b, [](float x, float y){return x / y; });
    }
}
