#pragma once

#include "socket.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace gpulink::detail {

constexpr std::size_t max_control = 256;
constexpr std::size_t max_queue_depth = 2;
constexpr std::size_t slot_alignment = 256;
constexpr std::size_t ipc_allocation_alignment = 2 * 1024 * 1024;
enum class Type : std::uint8_t { hello = 1, opened, ready, ack, fin, closed, error, established, released };

struct Frame {
    Type type;
    std::size_t size;
    std::array<std::uint8_t, max_control> data;
};

void put_u64(std::uint8_t* dst, std::uint64_t value);
std::uint64_t get_u64(const std::uint8_t* src);

class Wire {
public:
    Wire(Socket socket, Timeout timeout, bool events = false, bool depth_two = false);
    void send(Type type, const void* data = nullptr, std::size_t size = 0) const;
    Frame receive() const;
    void report(Type type, std::string_view message) const noexcept;
    void write_payload(const void* data, std::size_t bytes) const;
    void read_payload(void* data, std::size_t bytes) const;
    Frame receive_event(bool& export_pending) const;
    void abort_event(bool released, bool& export_pending, std::string_view reason) noexcept;
    void finish_output();
    void finish_input();
    bool events() const noexcept { return events_; }
    bool depth_two() const noexcept { return depth_two_; }
    std::uint8_t version() const noexcept { return depth_two_ ? 3 : events_ ? 2 : 1; }
    void reset() noexcept { socket_.reset(); }

private:
    void send_until(Type type, const void* data, std::size_t size, Deadline deadline) const;
    Frame receive_until(Deadline deadline) const;

    Socket socket_;
    Timeout timeout_;
    bool events_;
    bool depth_two_;
    mutable bool readable_ = true;
    mutable bool writable_ = true;
};

using Uuid = std::array<std::uint8_t, 16>;
using Handle = std::array<std::uint8_t, 64>;
using EventHandles = std::array<Handle, max_queue_depth>;
struct Offer {
    std::size_t capacity;
    Uuid uuid{};
    Handle handle{};
    Handle ready_event{};
    std::size_t stride = 0;
    std::uint8_t depth = 1;
    EventHandles ready_events{};
};
struct Ready {
    std::uint64_t sequence;
    std::size_t bytes;
    std::uint8_t slot = 0;
};

void check_capacity(std::size_t capacity, std::size_t maximum);
void check_timeout(Timeout timeout);
std::size_t aligned_slot_stride(std::size_t capacity);
std::size_t ipc_allocation_size(std::size_t capacity, std::size_t depth);
void check_event_layout(std::size_t capacity, std::size_t stride, std::size_t depth,
                        std::size_t max_capacity, std::size_t max_allocation);

struct SenderMetrics {
    std::uint64_t acquire_ack_waits = 0;
    std::uint64_t acquire_ack_wait_ns = 0;
    std::uint64_t acquire_ack_wait_max_ns = 0;
    std::uint64_t full_queue_acquires = 0;
    std::uint64_t max_unacknowledged = 0;
};

class Sender {
public:
    Sender(Socket socket, Timeout timeout, bool events = false, bool depth_two = false);
    Handle open(const Offer& offer, bool ipc);
    EventHandles open_slots(const Offer& offer, bool ipc);
    void established();
    std::size_t acquire();
    std::uint64_t acquired_sequence() const noexcept { return acquired_sequence_; }
    std::uint64_t last_published_sequence() const noexcept { return last_published_; }
    void check_publish(std::size_t bytes) const;
    void publish(std::size_t bytes, const void* staged = nullptr);
    void wait();
    void close();
    void abort(std::string_view reason, bool released = false) noexcept;
    bool export_pending() const noexcept { return export_pending_; }
    SenderMetrics metrics() const noexcept { return metrics_; }

private:
    Frame expect(Type type, std::size_t size);
    EventHandles open_impl(const Offer& offer, bool ipc);
    void receive_ack(bool backpressure);

    Wire wire_;
    enum class State { setup, opened, idle, acquired, published, failed, closed };
    State state_ = State::setup;
    std::size_t capacity_ = 0;
    std::uint64_t sequence_ = 1;
    std::uint64_t acquired_sequence_ = 0;
    std::uint64_t last_published_ = 0;
    std::uint64_t last_acknowledged_ = 0;
    std::array<std::uint64_t, max_queue_depth> slot_sequence_{};
    std::size_t acquired_slot_ = 0;
    bool sequence_exhausted_ = false;
    SenderMetrics metrics_{};
    bool export_pending_ = false;
};

class Receiver {
public:
    Receiver(Socket socket, Timeout timeout, bool events = false, bool depth_two = false);
    Offer offer(bool ipc, std::size_t maximum,
                std::size_t max_allocation = static_cast<std::size_t>(-1));
    void opened(const Handle& done_event = {});
    void opened_slots(const EventHandles& done_events);
    std::optional<Ready> receive(void* staged = nullptr);
    void check_release() const;
    void release();
    void check_close() const;
    void close();
    void abort(bool unmapped, std::string_view reason) noexcept;
    bool export_pending() const noexcept { return export_pending_; }

private:
    Wire wire_;
    enum class State { setup, offered, idle, borrowed, fin, failed, closed };
    State state_ = State::setup;
    std::size_t capacity_ = 0;
    std::uint64_t sequence_ = 1;
    std::uint8_t borrowed_slot_ = 0;
    bool sequence_exhausted_ = false;
    bool export_pending_ = false;
};

} // namespace gpulink::detail
