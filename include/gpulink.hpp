#pragma once

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace gpulink {

enum class SyncMode { Host, IpcEvents };

struct Options {
    std::size_t max_capacity_bytes = 256 * 1024 * 1024;
    std::chrono::milliseconds timeout{5000};
    // Producer only. Temporarily permit the trusted consumer to ptrace this process during IPC setup.
    bool allow_peer_ptrace = false;
    SyncMode sync_mode = SyncMode::Host;
    // Only 1 or 2. Depth two is experimental and requires IpcEvents.
    std::size_t queue_depth = 1;
    // Caps the rounded exported allocation, independently of per-slot capacity.
    std::size_t max_allocation_bytes = 256 * 1024 * 1024;
};

struct ProducerMetrics {
    std::uint64_t acquire_ack_waits = 0;
    std::uint64_t acquire_ack_wait_ns = 0;
    std::uint64_t acquire_ack_wait_max_ns = 0;
    std::uint64_t full_queue_acquires = 0;
    std::uint64_t max_unacknowledged = 0;
    std::size_t logical_capacity_bytes = 0;
    std::size_t slot_stride_bytes = 0;
    std::size_t allocation_bytes = 0;
    std::size_t queue_depth = 1;
    std::size_t event_count = 0;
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
    // Event-mode writes must follow the dependency inserted in this explicit stream.
    Buffer acquire(cudaStream_t stream);
    // All writes must precede this point in stream (or through stream dependencies).
    void publish(std::size_t bytes, cudaStream_t stream);
    void wait(); // Wait for the last published message's GPU completion.
    void close();
    ProducerMetrics metrics() const noexcept;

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
    // Event mode completes setup on first receive. Keep this explicit stream alive through close.
    std::optional<Message> receive(cudaStream_t stream);
    // All reads must precede this point in stream (or through stream dependencies).
    void release(cudaStream_t stream);
    void close(); // Call after receive reports FIN.
    // True while the producer may still import or use this consumer's done event.
    bool export_pending() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gpulink
