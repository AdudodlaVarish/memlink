#pragma once

#include "cuda_check.hpp"

namespace gpulink::detail {

inline void record_event(cudaEvent_t event, cudaStream_t stream) {
    check_cuda(cudaEventRecord(event, stream), "cudaEventRecord");
}

inline void wait_event(cudaStream_t stream, cudaEvent_t event) {
    check_cuda(cudaStreamWaitEvent(stream, event, 0), "cudaStreamWaitEvent");
}

inline void complete_event(cudaEvent_t event) {
    check_cuda(cudaEventSynchronize(event), "cudaEventSynchronize");
}

struct IpcEvents {
    cudaEvent_t owned = nullptr;
    cudaEvent_t imported = nullptr;
    cudaStream_t stream = nullptr;

    Handle create() {
        cudaEvent_t event = nullptr;
        check_cuda(cudaEventCreateWithFlags(&event, cudaEventInterprocess | cudaEventDisableTiming),
                   "cudaEventCreateWithFlags(interprocess)");
        owned = event;
        cudaIpcEventHandle_t ipc{};
        check_cuda(cudaIpcGetEventHandle(&ipc, owned), "cudaIpcGetEventHandle");
        Handle handle;
        static_assert(sizeof(ipc) == handle.size());
        std::memcpy(handle.data(), &ipc, sizeof(ipc));
        return handle;
    }

    void open(const Handle& handle) {
        cudaIpcEventHandle_t ipc{};
        std::memcpy(&ipc, handle.data(), sizeof(ipc));
        cudaEvent_t event = nullptr;
        check_cuda(cudaIpcOpenEventHandle(&event, ipc), "cudaIpcOpenEventHandle");
        imported = event;
    }

    void check_stream(cudaStream_t candidate) const {
        if (candidate == nullptr || candidate == cudaStreamLegacy || candidate == cudaStreamPerThread) {
            throw std::invalid_argument("event IPC requires an explicit non-default CUDA stream");
        }
        if (stream != nullptr && stream != candidate) {
            throw std::invalid_argument("event IPC requires the same CUDA stream throughout a session");
        }
    }

    void bind(cudaStream_t candidate) {
        check_stream(candidate);
#if CUDART_VERSION >= 13000
        if (stream == nullptr) {
            int device, stream_device;
            check_cuda(cudaGetDevice(&device), "cudaGetDevice");
            check_cuda(cudaStreamGetDevice(candidate, &stream_device), "cudaStreamGetDevice");
            if (device != stream_device) {
                throw std::invalid_argument("event IPC stream belongs to a different CUDA device");
            }
        }
#endif
        cudaStreamCaptureStatus status;
        check_cuda(cudaStreamIsCapturing(candidate, &status), "cudaStreamIsCapturing");
        if (status != cudaStreamCaptureStatusNone) {
            throw std::logic_error("event IPC does not support CUDA Graph capture");
        }
        stream = candidate;
    }

    void drain() const {
        if (stream != nullptr) {
            check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(event IPC drain)");
        }
    }

    void close_import() { destroy(imported, "cudaEventDestroy(imported)"); }
    void close_export() { destroy(owned, "cudaEventDestroy(exported)"); }

private:
    static void destroy(cudaEvent_t& event, const char* name) {
        if (event != nullptr) {
            check_cuda(cudaEventDestroy(event), name);
            event = nullptr;
        }
    }
};

} // namespace gpulink::detail
