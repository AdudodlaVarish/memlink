#include <cuda_runtime.h>

#include "ptrace_peer.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include <sys/socket.h>
#include <unistd.h>

namespace {

void check(cudaError_t status, const char* api) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(api) + ": " + cudaGetErrorName(status) +
                                 " (" + cudaGetErrorString(status) + ")");
    }
}

constexpr std::array<std::size_t, 7> sizes = {1, 3, 4096, 4099, 64 << 10, 1 << 20, (16 << 20) + 1};
constexpr std::size_t capacity = sizes.back();
constexpr unsigned iterations = 10000;
constexpr unsigned threads = 256;

__device__ unsigned char pattern(std::size_t offset, unsigned sequence) {
    return static_cast<unsigned char>((offset ^ (offset >> 8) ^ (offset >> 16)) +
                                      sequence * 29 + (sequence >> 8));
}

__global__ void write(unsigned char* data, std::size_t bytes, unsigned sequence) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes;
         i += gridDim.x * blockDim.x) {
        data[i] = pattern(i, sequence);
    }
}

__global__ void verify(const unsigned char* data, std::size_t bytes, unsigned sequence,
                       unsigned* mismatch) {
    bool bad = false;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes;
         i += gridDim.x * blockDim.x) {
        bad |= data[i] != pattern(i, sequence);
    }
    if (bad) {
        atomicCAS(mismatch, 0u, sequence);
    }
}

unsigned blocks(std::size_t bytes) {
    return std::min<std::size_t>(1024, (bytes + threads - 1) / threads);
}

std::size_t payload(unsigned sequence) {
    return sizes[(sequence - 1) % sizes.size()];
}

unsigned mismatch_at(const unsigned* mismatch) {
    unsigned result = 0;
    check(cudaMemcpy(&result, mismatch, sizeof(result), cudaMemcpyDeviceToHost), "cudaMemcpy(mismatch)");
    return result;
}

void local() {
    unsigned char* data = nullptr;
    unsigned* mismatch = nullptr;
    cudaStream_t writer, reader;
    cudaEvent_t ready, done;
    check(cudaMalloc(&data, capacity), "cudaMalloc(payload)");
    check(cudaMalloc(&mismatch, sizeof(*mismatch)), "cudaMalloc(mismatch)");
    check(cudaStreamCreateWithFlags(&writer, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(writer)");
    check(cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(reader)");
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "cudaEventCreateWithFlags(ready)");
    check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "cudaEventCreateWithFlags(done)");

    check(cudaMemsetAsync(mismatch, 0, sizeof(*mismatch), reader), "cudaMemsetAsync(mismatch)");
    for (unsigned sequence = 1; sequence <= iterations; ++sequence) {
        const auto bytes = payload(sequence);
        write<<<blocks(bytes), threads, 0, writer>>>(data, bytes, sequence);
        check(cudaGetLastError(), "write kernel launch");
        check(cudaEventRecord(ready, writer), "cudaEventRecord(ready)");
        check(cudaStreamWaitEvent(reader, ready, 0), "cudaStreamWaitEvent(ready)");
        verify<<<blocks(bytes), threads, 0, reader>>>(data, bytes, sequence, mismatch);
        check(cudaGetLastError(), "verify kernel launch");
        check(cudaEventRecord(done, reader), "cudaEventRecord(done)");
        check(cudaStreamWaitEvent(writer, done, 0), "cudaStreamWaitEvent(done)");
    }
    check(cudaStreamSynchronize(writer), "cudaStreamSynchronize(final done wait)");
    const auto first = mismatch_at(mismatch);
    if (first != 0) {
        throw std::runtime_error("payload mismatch at sequence " + std::to_string(first));
    }
    std::printf("PASS %u two-stream handoffs, %zu to %zu bytes\n", iterations, sizes[0], capacity);

    // Hold the write back so reading without a ready wait deterministically sees the sentinel.
    check(cudaMemsetAsync(data, 0, 1, reader), "cudaMemsetAsync(sentinel)");
    verify<<<1, 1, 0, reader>>>(data, 1, 1, mismatch);
    check(cudaGetLastError(), "verify kernel launch (negative control)");
    check(cudaStreamSynchronize(reader), "cudaStreamSynchronize(early read)");
    write<<<1, 1, 0, writer>>>(data, 1, 1);
    check(cudaGetLastError(), "write kernel launch (negative control)");
    check(cudaStreamSynchronize(writer), "cudaStreamSynchronize(late write)");
    if (mismatch_at(mismatch) != 1) {
        throw std::runtime_error("missing wait did not trigger the negative control");
    }
    std::puts("PASS negative control caught a read before the write");

    check(cudaEventDestroy(done), "cudaEventDestroy(done)");
    check(cudaEventDestroy(ready), "cudaEventDestroy(ready)");
    check(cudaStreamDestroy(reader), "cudaStreamDestroy(reader)");
    check(cudaStreamDestroy(writer), "cudaStreamDestroy(writer)");
    check(cudaFree(mismatch), "cudaFree(mismatch)");
    check(cudaFree(data), "cudaFree(payload)");
}

// The driver connects the independently exec'd workers with a private sequenced-packet socket.
// Each transfer is an opaque CUDA handle, a UUID, or a one-byte protocol token.
template<class T>
void send(const T& value) {
    ssize_t bytes;
    do {
        bytes = ::send(STDIN_FILENO, &value, sizeof(value), MSG_NOSIGNAL);
    } while (bytes == -1 && errno == EINTR);
    if (bytes == -1) {
        throw std::system_error(errno, std::generic_category(), "send");
    }
    if (bytes != static_cast<ssize_t>(sizeof(value))) {
        throw std::runtime_error("short probe send");
    }
}

template<class T>
T receive() {
    T value{};
    ssize_t bytes;
    do {
        bytes = ::recv(STDIN_FILENO, &value, sizeof(value), MSG_TRUNC);
    } while (bytes == -1 && errno == EINTR);
    if (bytes == -1) {
        throw std::system_error(errno, std::generic_category(), "recv");
    }
    if (bytes != static_cast<ssize_t>(sizeof(value))) {
        throw std::runtime_error(bytes == 0 ? "peer disconnected" : "invalid probe packet length");
    }
    return value;
}

void expect(char token) {
    if (receive<char>() != token) {
        throw std::runtime_error(std::string("expected probe token ") + token);
    }
}

struct Ipc {
    bool memory;
    bool events;
    bool exposed = false;
    cudaStream_t stream = nullptr;
    cudaEvent_t own_event = nullptr;
    cudaEvent_t peer_event = nullptr;
    unsigned char* owned = nullptr;
    void* mapped = nullptr;
    unsigned* mismatch = nullptr;

    void export_event() {
        check(cudaEventCreateWithFlags(&own_event, cudaEventInterprocess | cudaEventDisableTiming),
              "cudaEventCreateWithFlags(interprocess)");
        cudaIpcEventHandle_t handle{};
        check(cudaIpcGetEventHandle(&handle, own_event), "cudaIpcGetEventHandle");
        exposed = true;
        send(handle);
    }

    void import_event() {
        const auto handle = receive<cudaIpcEventHandle_t>();
        check(cudaIpcOpenEventHandle(&peer_event, handle), "cudaIpcOpenEventHandle");
    }

    void boundary() {
        if (events) {
            check(cudaEventRecord(own_event, stream), "cudaEventRecord(owned IPC event)");
        } else {
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(memory probe)");
        }
    }

    void wait_peer() {
        if (events) {
            check(cudaStreamWaitEvent(stream, peer_event, 0), "cudaStreamWaitEvent(imported IPC event)");
        }
    }

    void close_imports() {
        if (peer_event != nullptr || mapped != nullptr) {
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(before closing imports)");
        }
        if (peer_event != nullptr) {
            check(cudaEventDestroy(peer_event), "cudaEventDestroy(imported IPC event)");
            peer_event = nullptr;
        }
        if (mapped != nullptr) {
            check(cudaIpcCloseMemHandle(mapped), "cudaIpcCloseMemHandle");
            mapped = nullptr;
        }
    }

    void run_producer(const cudaUUID_t& uuid, unsigned count, pid_t consumer_pid) {
        send(uuid);
        expect('U');
        std::optional<gpulink::detail::PtracePeer> permission;
        if (consumer_pid != 0) {
            permission.emplace(consumer_pid);
        }
        if (memory) {
            constexpr std::size_t alignment = 2 << 20;
            constexpr auto allocation = (capacity + alignment - 1) / alignment * alignment;
            check(cudaMalloc(&owned, allocation), "cudaMalloc(export)");
            cudaIpcMemHandle_t handle{};
            check(cudaIpcGetMemHandle(&handle, owned), "cudaIpcGetMemHandle");
            exposed = true;
            send(handle);
        }
        if (events) {
            export_event();
            import_event();
        }
        expect('O');
        if (permission) {
            permission->revoke();
        }
        send('E');
        for (unsigned sequence = 1; sequence <= count; ++sequence) {
            if (memory) {
                const auto bytes = payload(sequence);
                write<<<blocks(bytes), threads, 0, stream>>>(owned, bytes, sequence);
                check(cudaGetLastError(), "write kernel launch");
            }
            boundary();
            send('R');
            expect('A');
            wait_peer();
        }
        if (events && count != 0) {
            check(cudaEventSynchronize(peer_event), "cudaEventSynchronize(final imported done event)");
        }
        close_imports();
        send('F');
        expect('C');
        exposed = false;
    }

    void run_consumer(const cudaUUID_t& uuid, unsigned count) {
        const auto remote_uuid = receive<cudaUUID_t>();
        if (std::memcmp(remote_uuid.bytes, uuid.bytes, sizeof(uuid.bytes)) != 0) {
            throw std::runtime_error("peer selected a different CUDA device UUID");
        }
        send('U');
        if (memory) {
            const auto handle = receive<cudaIpcMemHandle_t>();
            check(cudaIpcOpenMemHandle(&mapped, handle, cudaIpcMemLazyEnablePeerAccess),
                  "cudaIpcOpenMemHandle");
            check(cudaMalloc(&mismatch, sizeof(*mismatch)), "cudaMalloc(mismatch)");
            check(cudaMemsetAsync(mismatch, 0, sizeof(*mismatch), stream), "cudaMemsetAsync(mismatch)");
        }
        if (events) {
            import_event();
            export_event();
        }
        send('O');
        expect('E');
        for (unsigned sequence = 1; sequence <= count; ++sequence) {
            expect('R');
            wait_peer();
            if (memory) {
                const auto bytes = payload(sequence);
                verify<<<blocks(bytes), threads, 0, stream>>>(
                    static_cast<const unsigned char*>(mapped), bytes, sequence, mismatch);
                check(cudaGetLastError(), "verify kernel launch");
            }
            boundary();
            send('A');
        }
        expect('F');
        exposed = false;
        close_imports();
        if (memory) {
            const auto first = mismatch_at(mismatch);
            if (first != 0) {
                throw std::runtime_error("payload mismatch at sequence " + std::to_string(first));
            }
            std::printf("PASS verified all %u payloads\n", count);
            check(cudaFree(mismatch), "cudaFree(mismatch)");
        }
    }

    bool run(bool producer, int device, unsigned count, pid_t consumer_pid) {
        try {
            check(cudaSetDevice(device), "cudaSetDevice");
            cudaDeviceProp properties{};
            check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
            if (producer) {
                run_producer(properties.uuid, count, consumer_pid);
            } else {
                run_consumer(properties.uuid, count);
            }
            if (own_event != nullptr) {
                check(cudaEventDestroy(own_event), "cudaEventDestroy(exported IPC event)");
            }
            if (owned != nullptr) {
                check(cudaFree(owned), "cudaFree(export)");
            }
            check(cudaStreamDestroy(stream), "cudaStreamDestroy");
            if (!producer) {
                send('C');
            }
            std::printf("PASS %u IPC handoffs and teardown\n", count);
            return true;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "%s\n", error.what());
            if (::shutdown(STDIN_FILENO, SHUT_WR) == -1 && errno != ENOTCONN) {
                std::perror("shutdown");
            }
            try {
                close_imports();
            } catch (const std::exception& cleanup) {
                std::fprintf(stderr, "cleanup: %s\n", cleanup.what());
            }
            // Let the driver stop the failed session after allowing both sides to close imports.
            while (exposed) {
                ::pause();
            }
            return false;
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 5 || argc == 6) {
            const std::string_view role(argv[1]), mode(argv[2]);
            const int count = std::stoi(argv[3]);
            if ((role != "producer" && role != "consumer") ||
                (mode != "memory" && mode != "events" && mode != "combined") ||
                count < 0 || count > 1000000) {
                throw std::invalid_argument("invalid IPC probe role, mode, or count");
            }
            const pid_t consumer_pid = argc == 6 ? std::stoi(argv[5]) : 0;
            if (argc == 6 && (role != "producer" || mode == "events" || consumer_pid <= 0)) {
                throw std::invalid_argument("consumer PID requires a producer exporting memory");
            }
            const bool success = Ipc{mode != "events", mode != "memory"}.run(
                role == "producer", std::stoi(argv[4]), count, consumer_pid);
            return success ? EXIT_SUCCESS : EXIT_FAILURE;
        }
        if (argc > 2) {
            throw std::invalid_argument("usage: cuda_event_probe [device] or run tests/cuda_ipc_probe.py");
        }
        check(cudaSetDevice(argc == 2 ? std::stoi(argv[1]) : 0), "cudaSetDevice");
        local();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
