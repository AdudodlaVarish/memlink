#pragma once

#include "cuda_check.hpp"
#include "gpulink.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cerrno>
#include <cstdint>
#include <iostream>
#include <string_view>

#include <sys/socket.h>
#include <sys/resource.h>
#include <unistd.h>

namespace demo {
using gpulink::detail::check_cuda;
using gpulink::detail::Clock;

struct Args {
    std::string socket;
    int device = 0;
    gpulink::Options options;
    std::size_t bytes = 4 * 1024 * 1024;
    std::size_t capacity = 0;
    unsigned count = 100;
    unsigned warmup = 0;
    int delay_ms = 0;
    int supervisor_fd = -1;
    bool timings = false;
    bool streaming = false;
    bool staged = false;
    bool events() const { return options.sync_mode == gpulink::SyncMode::IpcEvents; }
};

template<class Number>
Number number(std::string_view value, const char* flag) {
    Number result{};
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (value.empty() || parsed.ec != std::errc() || parsed.ptr != value.data() + value.size() ||
        result < 0) {
        throw std::invalid_argument(std::string("invalid value for ") + flag);
    }
    return result;
}

inline Args parse(int argc, char** argv, bool producer) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const char* flag = argv[i];
        const std::string_view name(flag);
        if (name == "--staged") {
            args.staged = true;
            continue;
        }
        if (name == "--events") {
            args.options.sync_mode = gpulink::SyncMode::IpcEvents;
            continue;
        }
        if (name == "--queue-depth") {
            if (++i == argc) throw std::invalid_argument("missing value for --queue-depth");
            args.options.queue_depth = number<std::size_t>(argv[i], "--queue-depth");
            continue;
        }
        if (name == "--timings") {
            args.timings = true;
            continue;
        }
        if (producer && name == "--streaming") {
            args.streaming = true;
            continue;
        }
        if (producer && name == "--allow-peer-ptrace") {
            args.options.allow_peer_ptrace = true;
            continue;
        }
        if (++i == argc) {
            throw std::invalid_argument(std::string("missing value for ") + flag);
        }
        const std::string_view value(argv[i]);
        if (name == "--socket") {
            args.socket = value;
        } else if (name == "--device") {
            args.device = number<int>(value, flag);
        } else if (name == "--timeout-ms") {
            args.options.timeout = std::chrono::milliseconds(number<int>(value, flag));
        } else if (producer && name == "--bytes") {
            args.bytes = number<std::size_t>(value, flag);
        } else if (producer && name == "--capacity") {
            args.capacity = number<std::size_t>(value, flag);
            if (args.capacity == 0) {
                throw std::invalid_argument("--capacity must be positive");
            }
        } else if (name == "--count") {
            args.count = number<unsigned>(value, flag);
        } else if (name == "--warmup") {
            args.warmup = number<unsigned>(value, flag);
        } else if (name == "--supervisor-fd") {
            args.supervisor_fd = number<int>(value, flag);
        } else if (!producer && name == "--delay-ms") {
            args.delay_ms = number<int>(value, flag);
        } else {
            throw std::invalid_argument(std::string("unknown flag ") + flag);
        }
    }
    if (args.socket.empty()) {
        throw std::invalid_argument("--socket is required");
    }
    if (args.staged && args.options.allow_peer_ptrace) {
        throw std::invalid_argument("--allow-peer-ptrace requires CUDA IPC");
    }
    if (args.options.queue_depth != 1 && args.options.queue_depth != 2) {
        throw std::invalid_argument("--queue-depth must be 1 or 2");
    }
    if (args.options.queue_depth == 2 && !args.events()) {
        throw std::invalid_argument("--queue-depth 2 requires --events");
    }
    if (args.staged && args.events()) {
        throw std::invalid_argument("--staged and --events are mutually exclusive");
    }
    if (args.capacity == 0) {
        args.capacity = args.bytes;
    }
    if (producer && (args.bytes == 0 || args.bytes > args.capacity || (!args.events() && args.count == 0) ||
                     args.count > 1000000 || args.warmup > 1000000)) {
        throw std::invalid_argument("require 1 <= bytes <= capacity and a count in 1..1000000 "
                                    "with at most 1000000 warm-up messages");
    }
    return args;
}

inline std::int64_t nanoseconds(Clock::duration duration) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
}

inline void report_usage(Clock::time_point start) {
    rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) == -1) {
        throw std::system_error(errno, std::generic_category(), "getrusage(RUSAGE_SELF)");
    }
    const auto ns = [](timeval time) -> std::int64_t {
        return std::int64_t(time.tv_sec) * 1000000000 + std::int64_t(time.tv_usec) * 1000;
    };
    std::cout << "user_cpu_ns " << ns(usage.ru_utime) << "\nsystem_cpu_ns " << ns(usage.ru_stime)
              << "\nwall_ns " << nanoseconds(Clock::now() - start) << '\n';
}

struct CpuSnapshot {
    rusage usage{};
    Clock::time_point wall;
};

inline CpuSnapshot cpu_snapshot() {
    CpuSnapshot snapshot;
    if (::getrusage(RUSAGE_SELF, &snapshot.usage) == -1) {
        throw std::system_error(errno, std::generic_category(), "getrusage(RUSAGE_SELF)");
    }
    snapshot.wall = Clock::now();
    return snapshot;
}

inline void report_cpu_window(const char* prefix, const CpuSnapshot& before) {
    const auto after = cpu_snapshot();
    const auto ns = [](timeval time) -> std::int64_t {
        return std::int64_t(time.tv_sec) * 1000000000 + std::int64_t(time.tv_usec) * 1000;
    };
    const auto user = ns(after.usage.ru_utime) - ns(before.usage.ru_utime);
    const auto system = ns(after.usage.ru_stime) - ns(before.usage.ru_stime);
    std::cout << prefix << "_user_cpu_ns " << user << '\n'
              << prefix << "_system_cpu_ns " << system << '\n'
              << prefix << "_wall_ns " << nanoseconds(after.wall - before.wall) << '\n';
}

inline void hold_export(int fd, const char* peer) {
    if (fd != -1) {
        char signal = '!';
        ssize_t n;
        do {
            n = ::send(fd, &signal, 1, MSG_NOSIGNAL);
        } while (n == -1 && errno == EINTR);
        if (n == 1) {
            do {
                n = ::recv(fd, &signal, 1, 0);
            } while (n == -1 && errno == EINTR);
            if (n == 1 && signal == 'R') {
                return;
            }
        }
    }
    std::cerr << "export release unconfirmed. Stop and reap the " << peer << " before exiting.\n";
    for (;;) {
        ::pause();
    }
}

class Stream {
public:
    explicit Stream(int device) {
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    operator cudaStream_t() const { return stream_; }

private:
    cudaStream_t stream_;
};

template<class Storage>
class Allocation {
public:
    explicit Allocation(std::size_t bytes) { Storage::allocate(&data, bytes); }
    ~Allocation() { Storage::release(data); }
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    void* data = nullptr;
};

struct Device {
    static void allocate(void** data, std::size_t bytes) {
        check_cuda(cudaMalloc(data, bytes), "cudaMalloc");
    }
    static void release(void* data) { cudaFree(data); }
};

struct Pinned {
    static void allocate(void** data, std::size_t bytes) {
        check_cuda(cudaMallocHost(data, bytes), "cudaMallocHost");
    }
    static void release(void* data) { cudaFreeHost(data); }
};

inline constexpr int threads = 256;

inline int blocks(std::size_t bytes) {
    return static_cast<int>(std::min<std::size_t>(1024, (bytes / 4 + threads - 1) / threads + 1));
}

__device__ inline std::uint32_t pattern(std::size_t index, std::uint64_t sequence) {
    const auto seed = sequence ^ (sequence >> 32);
    return static_cast<std::uint32_t>(index) * 0x9e3779b9u ^
           static_cast<std::uint32_t>(seed) * 0x85ebca6bu;
}

} // namespace demo
