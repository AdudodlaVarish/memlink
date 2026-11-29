#pragma once

#include "protocol.hpp"

#include <cuda_runtime_api.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace gpulink::detail {

inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorName(status) +
                                 " (" + cudaGetErrorString(status) + ")");
    }
}

inline Uuid device_uuid(int device) {
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    Uuid uuid;
    static_assert(sizeof(properties.uuid.bytes) == uuid.size());
    std::memcpy(uuid.data(), properties.uuid.bytes, uuid.size());
    return uuid;
}

} // namespace gpulink::detail
