#pragma once

#include "socket.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace gpulink::detail {

constexpr std::size_t max_control = 256;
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
    Wire(Socket socket, Timeout timeout, bool events = false);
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
    void reset() noexcept { socket_.reset(); }

private:
    void send_until(Type type, const void* data, std::size_t size, Deadline deadline) const;
    Frame receive_until(Deadline deadline) const;

    Socket socket_;
    Timeout timeout_;
    bool events_;
    mutable bool readable_ = true;
    mutable bool writable_ = true;
};

using Uuid = std::array<std::uint8_t, 16>;
using Handle = std::array<std::uint8_t, 64>;
struct Offer {
    std::size_t capacity;
    Uuid uuid{};
    Handle handle{};
    Handle ready_event{};
};
struct Ready {
    std::uint64_t sequence;
    std::size_t bytes;
};

void check_capacity(std::size_t capacity, std::size_t maximum);
void check_timeout(Timeout timeout);

class Sender {
public:
    Sender(Socket socket, Timeout timeout, bool events = false);
    Handle open(const Offer& offer, bool ipc);
    void established();
    void acquire();
    void check_publish(std::size_t bytes) const;
    void publish(std::size_t bytes, const void* staged = nullptr);
    void wait();
    void close();
    void abort(std::string_view reason, bool released = false) noexcept;
    bool export_pending() const noexcept { return export_pending_; }

private:
    Frame expect(Type type, std::size_t size);

    Wire wire_;
    enum class State { setup, opened, idle, acquired, published, failed, closed };
    State state_ = State::setup;
    std::size_t capacity_ = 0;
    std::uint64_t sequence_ = 1;
    bool export_pending_ = false;
};

class Receiver {
public:
    Receiver(Socket socket, Timeout timeout, bool events = false);
    Offer offer(bool ipc, std::size_t maximum);
    void opened(const Handle& done_event = {});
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
    bool export_pending_ = false;
};

} // namespace gpulink::detail
