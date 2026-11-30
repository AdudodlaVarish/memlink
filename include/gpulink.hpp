#pragma once

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace gpulink {

struct Options {
    std::size_t max_capacity_bytes = 256 * 1024 * 1024;
    std::chrono::milliseconds timeout{5000};
    // Producer only. Temporarily permit the trusted consumer to ptrace this process during IPC setup.
    bool allow_peer_ptrace = false;
};

struct Buffer {
    void* data;
    std::size_t capacity_bytes;
};

struct Message {
    const void* data;
    std::size_t bytes;
    std::uint64_t sequence;
};

// Calls on each endpoint are single-threaded. Use the selected CUDA device for buffer work.
class Producer {
public:
    Producer(const std::string& socket_path, std::size_t capacity_bytes, int device_id,
             Options options = {});
    ~Producer() noexcept;
    Producer(const Producer&) = delete;
    Producer& operator=(const Producer&) = delete;

    void accept();
    Buffer acquire();
    // All writes must precede this point in stream (or through stream dependencies).
    void publish(std::size_t bytes, cudaStream_t stream);
    void wait(); // Wait for ACK after publish, without borrowing the slot.
    void close();

    // On failure, keep the exporting process alive until its importer is stopped and reaped.
    bool export_pending() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Consumer {
public:
    Consumer(const std::string& socket_path, int device_id, Options options = {});
    ~Consumer() noexcept;
    Consumer(const Consumer&) = delete;
    Consumer& operator=(const Consumer&) = delete;

    // The view is borrowed, read-only, and valid until release. FIN returns std::nullopt.
    std::optional<Message> receive();
    // All reads must precede this point in stream (or through stream dependencies).
    void release(cudaStream_t stream);
    void close(); // Call after receive reports FIN.

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gpulink
