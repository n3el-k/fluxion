#pragma once

#include <cstddef>
#include <memory>

#include "fluxion/device.h"

namespace fluxion {

    class Storage {
    public:

        explicit Storage(std::size_t nbytes, Device device = Device::cpu) : nbytes_(nbytes), device_(device), 
            buffer_(std::make_unique<std::byte[]>(nbytes)) {}

        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;

        std::size_t nbytes() const { return nbytes_; }
        Device device() const { return device_; }
        std::byte* data() { return buffer_.get(); }
        const std::byte* data() const { return buffer_.get(); }
        
    private:

        std::size_t nbytes_;
        Device device_;
        std::unique_ptr<std::byte[]> buffer_;
    };
}
