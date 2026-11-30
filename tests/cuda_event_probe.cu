#include <cuda_runtime.h>

#include "interop_events.hpp"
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
#include <thread>
#include <vector>

#include <sys/socket.h>
#include <unistd.h>

namespace {

using namespace gpulink::detail;
using std::chrono::nanoseconds;

inline void check(cudaError_t status, const char* api) { check_cuda(status, api); }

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

void negative_controls(unsigned char* data, unsigned* mismatch, cudaStream_t writer,
                       cudaStream_t reader, cudaEvent_t ready) {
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

    check(cudaMemsetAsync(mismatch, 0, sizeof(*mismatch), reader), "cudaMemsetAsync(mismatch)");
    // Force the overwrite to complete before the read when the reverse dependency is omitted.
    write<<<1, 1, 0, writer>>>(data, 1, 2);
    check(cudaGetLastError(), "write kernel launch (overwrite control)");
    record_event(ready, writer);
    wait_event(reader, ready);
    verify<<<1, 1, 0, reader>>>(data, 1, 1, mismatch);
    check(cudaGetLastError(), "verify kernel launch (overwrite control)");
    check(cudaStreamSynchronize(reader), "cudaStreamSynchronize(overwritten read)");
    if (mismatch_at(mismatch) != 1) {
        throw std::runtime_error("missing reverse wait did not trigger the negative control");
    }
    std::puts("PASS negative control caught an overwrite before the read");
}

void stream_contract(cudaStream_t writer, cudaStream_t reader) {
    IpcEvents events;
    events.bind(writer);
    for (const auto invalid : {cudaStream_t{}, cudaStreamLegacy, cudaStreamPerThread, reader}) {
        try {
            events.check_stream(invalid);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("event stream contract accepted an invalid stream");
    }
    std::puts("PASS explicit and fixed stream contract");
}

void local(unsigned count = iterations, std::size_t size = 0, unsigned warmup = 0,
           bool events = true, bool latency = false) {
    const auto setup_start = Clock::now();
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

    const auto setup = Clock::now() - setup_start;
    check(cudaMemsetAsync(mismatch, 0, sizeof(*mismatch), reader), "cudaMemsetAsync(mismatch)");
    const auto handoff = [&](unsigned sequence) {
        const auto bytes = size == 0 ? payload(sequence) : size;
        if (size == 0 && sequence == 3) {
            std::this_thread::sleep_for(Timeout(10));
        }
        write<<<blocks(bytes), threads, 0, writer>>>(data, bytes, sequence);
        check(cudaGetLastError(), "write kernel launch");
        if (events) {
            record_event(ready, writer);
            wait_event(reader, ready);
        } else {
            check(cudaStreamSynchronize(writer), "cudaStreamSynchronize(writer)");
        }
        if (size == 0 && sequence == 2) {
            std::this_thread::sleep_for(Timeout(10));
        }
        verify<<<blocks(bytes), threads, 0, reader>>>(data, bytes, sequence, mismatch);
        check(cudaGetLastError(), "verify kernel launch");
        if (events) {
            record_event(done, reader);
            if (latency) {
                complete_event(done);
            } else {
                wait_event(writer, done);
            }
        } else {
            check(cudaStreamSynchronize(reader), "cudaStreamSynchronize(reader)");
        }
    };
    for (unsigned sequence = 1; sequence <= warmup; ++sequence) {
        handoff(sequence);
    }
    check(cudaStreamSynchronize(writer), "cudaStreamSynchronize(warm-up writer)");
    check(cudaStreamSynchronize(reader), "cudaStreamSynchronize(warm-up reader)");
    std::vector<long long> samples;
    if (latency) {
        samples.reserve(count);
    }
    const auto start = Clock::now();
    for (unsigned sequence = warmup + 1; sequence <= warmup + count; ++sequence) {
        if (latency) {
            const auto submitted = Clock::now();
            handoff(sequence);
            samples.push_back(std::chrono::duration_cast<nanoseconds>(Clock::now() - submitted).count());
        } else {
            handoff(sequence);
        }
    }
    const auto submitted = Clock::now();
    check(cudaStreamSynchronize(writer), "cudaStreamSynchronize(final done wait)");
    const auto complete = Clock::now();
    const auto first = mismatch_at(mismatch);
    if (first != 0) {
        throw std::runtime_error("payload mismatch at sequence " + std::to_string(first));
    }
    if (size != 0) {
        std::printf("setup_ns %lld\nsubmit_ns %lld\ncomplete_ns %lld\n",
                    static_cast<long long>(std::chrono::duration_cast<nanoseconds>(setup).count()),
                    static_cast<long long>(std::chrono::duration_cast<nanoseconds>(submitted - start).count()),
                    static_cast<long long>(std::chrono::duration_cast<nanoseconds>(complete - start).count()));
        for (const auto sample : samples) {
            std::printf("sample_ns %lld\n", sample);
        }
        std::printf("PASS verified %u warm-up and %u measured payloads\n", warmup, count);
    } else {
        std::printf("PASS %u two-stream handoffs, %zu to %zu bytes\n", count, sizes[0], capacity);
        stream_contract(writer, reader);
        negative_controls(data, mismatch, writer, reader, ready);
    }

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
            record_event(own_event, stream);
        } else {
            check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(memory probe)");
        }
    }

    void wait_peer() {
        if (events) {
            wait_event(stream, peer_event);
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
            complete_event(peer_event);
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

Socket protocol_socket() {
    const int fd = ::dup(STDIN_FILENO);
    if (fd == -1) {
        throw std::system_error(errno, std::generic_category(), "dup(probe socket)");
    }
    return Socket(fd);
}

// The all-zero memory handle is test framing only. Both roles use independent CUDA work.
bool event_protocol(bool producer, int device, unsigned count, int delay_ms, bool bad_ack) {
    IpcEvents events;
    cudaStream_t stream = nullptr;
    unsigned char* marker = nullptr;
    std::optional<Sender> sender;
    std::optional<Receiver> receiver;
    const Timeout timeout(5000);
    try {
        const auto uuid = device_uuid(device);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(probe)");
        check(cudaMalloc(&marker, 1), "cudaMalloc(probe marker)");
        if (producer) {
            sender.emplace(protocol_socket(), timeout, true);
            Offer offer{1, uuid};
            offer.ready_event = events.create();
            events.open(sender->open(offer, true));
            sender->established();
            for (unsigned n = 1; n <= count; ++n) {
                sender->acquire();
                if (n == 1) {
                    events.bind(stream);
                } else {
                    wait_event(stream, events.imported);
                }
                check(cudaMemsetAsync(marker, n & 255, 1, stream), "cudaMemsetAsync(producer marker)");
                record_event(events.owned, stream);
                sender->publish(1);
            }
            sender->wait();
            if (count != 0) {
                complete_event(events.imported);
            }
            events.drain();
            events.close_import();
            sender->close();
        } else {
            receiver.emplace(protocol_socket(), timeout, true);
            const auto offer = receiver->offer(true, 1);
            if (offer.uuid != uuid || offer.handle != Handle{}) {
                throw std::runtime_error("invalid event-only fixture offer");
            }
            events.open(offer.ready_event);
            receiver->opened(events.create());
            unsigned received = 0;
            while (const auto ready = receiver->receive()) {
                if (++received == 1) {
                    events.bind(stream);
                }
                wait_event(stream, events.imported);
                check(cudaMemsetAsync(marker, received & 255, 1, stream), "cudaMemsetAsync(consumer marker)");
                record_event(events.owned, stream);
                if (delay_ms != 0 && received == 1) {
                    std::this_thread::sleep_for(Timeout(delay_ms));
                }
                if (bad_ack) {
                    Wire malformed(protocol_socket(), timeout, true);
                    std::uint8_t wrong[8];
                    put_u64(wrong, ready->sequence + 1);
                    malformed.send(Type::ack, wrong, sizeof(wrong));
                    throw std::runtime_error("injected bad ACK sequence");
                }
                receiver->release();
            }
            if (received != count) {
                throw std::runtime_error("unexpected event-only handoff count");
            }
            events.drain();
            events.close_import();
            events.close_export();
            receiver->close();
        }
        if (count != 0) {
            unsigned char value = 0;
            check(cudaMemcpy(&value, marker, 1, cudaMemcpyDeviceToHost), "cudaMemcpy(probe marker)");
            if (value != (count & 255)) {
                throw std::runtime_error("incomplete event-only device work");
            }
        }
        events.close_export();
        check(cudaFree(marker), "cudaFree(probe marker)");
        check(cudaStreamDestroy(stream), "cudaStreamDestroy(probe)");
        std::printf("PASS %u v2 event-only exchanges and teardown\n", count);
        return true;
    } catch (const std::exception& error) {
        // Keep a failed exporter alive until the driver reaps the pair if release is uncertain.
        bool released = false;
        try {
            events.drain();
            events.close_import();
            released = true;
        } catch (const std::exception& cleanup) {
            std::fprintf(stderr, "cleanup: %s\n", cleanup.what());
        }
        if (sender) {
            sender->abort(error.what(), released);
        }
        if (receiver) {
            receiver->abort(released, error.what());
        }
        std::fprintf(stderr, "%s\n", error.what());
        while ((sender && sender->export_pending()) || (receiver && receiver->export_pending())) {
            ::pause();
        }
        if (released) {
            events.close_export();
        }
        return false;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string_view(argv[1]) == "bench") {
            if (argc != 8) {
                throw std::invalid_argument("usage: cuda_event_probe bench host|events streaming|latency count warmup bytes device");
            }
            const std::string_view mode(argv[2]), policy(argv[3]);
            const auto count = std::stoi(argv[4]);
            const auto warmup = std::stoi(argv[5]);
            const auto bytes = std::stoi(argv[6]);
            if ((mode != "host" && mode != "events") || (policy != "streaming" && policy != "latency") ||
                count < 1 || count > 1000000 || warmup < 0 || warmup > 1000000 ||
                bytes < 1 || static_cast<std::size_t>(bytes) > capacity) {
                throw std::invalid_argument("invalid local benchmark workload or synchronization mode");
            }
            check(cudaSetDevice(std::stoi(argv[7])), "cudaSetDevice");
            local(count, bytes, warmup, mode == "events", policy == "latency");
            return EXIT_SUCCESS;
        }
        if (argc == 3 && std::string_view(argv[1]) == "local") {
            const auto count = std::stoi(argv[2]);
            if (count < 0 || count > 1000000) {
                throw std::invalid_argument("invalid local handoff count");
            }
            check(cudaSetDevice(0), "cudaSetDevice");
            local(count);
            return EXIT_SUCCESS;
        }
        if (argc == 5 || argc == 6) {
            const std::string_view role(argv[1]), mode(argv[2]);
            const int count = std::stoi(argv[3]);
            if ((role != "producer" && role != "consumer") ||
                count < 0 || count > 1000000) {
                throw std::invalid_argument("invalid IPC probe role, mode, or count");
            }
            if (mode == "protocol" || mode == "bad-ack") {
                const auto delay_ms = argc == 6 ? std::stoi(argv[5]) : 0;
                if (delay_ms < 0 || delay_ms >= 5000 || (mode == "bad-ack" && count == 0)) {
                    throw std::invalid_argument("invalid protocol fixture delay or handoff count");
                }
                return event_protocol(role == "producer", std::stoi(argv[4]), count, delay_ms,
                                      mode == "bad-ack") ? EXIT_SUCCESS : EXIT_FAILURE;
            }
            if (mode != "memory" && mode != "events" && mode != "combined") {
                throw std::invalid_argument("invalid IPC probe mode");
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
