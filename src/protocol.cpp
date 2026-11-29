#include "protocol.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace gpulink::detail {
namespace {

constexpr std::uint8_t version = 1;
constexpr std::size_t hello_prefix = 8 + Uuid{}.size();
constexpr std::size_t hello_ipc = hello_prefix + Handle{}.size();

std::string_view type_name(Type type) {
    switch (type) {
    case Type::hello: return "HELLO";
    case Type::opened: return "OPENED";
    case Type::ready: return "READY";
    case Type::ack: return "ACK";
    case Type::fin: return "FIN";
    case Type::closed: return "CLOSED";
    case Type::error: return "ERROR";
    }
    return "unknown";
}

void expect_frame(const Frame& frame, Type type, std::size_t size) {
    if (frame.type != type || frame.size != size) {
        throw std::runtime_error("expected " + std::string(type_name(type)) +
                                 " with " + std::to_string(size) + " payload bytes, got " +
                                 std::string(type_name(frame.type)) + " with " +
                                 std::to_string(frame.size));
    }
}

[[noreturn]] void peer_error(const Frame& frame) {
    std::string message(reinterpret_cast<const char*>(frame.data.data()), frame.size);
    throw std::runtime_error("peer " + std::string(type_name(frame.type)) +
                             (message.empty() ? std::string() : ": " + message));
}

} // namespace

void put_u64(std::uint8_t* dst, std::uint64_t value) {
    for (int i = 7; i >= 0; --i) {
        dst[i] = static_cast<std::uint8_t>(value);
        value >>= 8;
    }
}

std::uint64_t get_u64(const std::uint8_t* src) {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value = (value << 8) | src[i];
    }
    return value;
}

Wire::Wire(Socket socket, Timeout timeout) : socket_(std::move(socket)), timeout_(timeout) {
    check_timeout(timeout_);
}

void Wire::send_until(Type type, const void* data, std::size_t size, Deadline deadline) const {
    if (size > max_control) {
        throw std::invalid_argument("control frame too large");
    }
    std::array<std::uint8_t, 4 + max_control> buf;
    buf[0] = version;
    buf[1] = static_cast<std::uint8_t>(type);
    buf[2] = static_cast<std::uint8_t>(size >> 8);
    buf[3] = static_cast<std::uint8_t>(size);
    if (size != 0) {
        std::memcpy(buf.data() + 4, data, size);
    }
    socket_.write(buf.data(), 4 + size, deadline);
}

void Wire::send(Type type, const void* data, std::size_t size) const {
    send_until(type, data, size, Clock::now() + timeout_);
}

Frame Wire::receive() const {
    const auto deadline = Clock::now() + timeout_;
    std::uint8_t header[4];
    socket_.read(header, sizeof(header), deadline);
    if (header[0] != version) {
        throw std::runtime_error("unsupported protocol version " + std::to_string(header[0]));
    }
    if (header[1] < static_cast<unsigned>(Type::hello) ||
        header[1] > static_cast<unsigned>(Type::error)) {
        throw std::runtime_error("unknown control message type");
    }
    const std::size_t size = (std::size_t(header[2]) << 8) | header[3];
    if (size > max_control) {
        throw std::runtime_error("control frame too large");
    }
    Frame frame{static_cast<Type>(header[1]), size, {}};
    socket_.read(frame.data.data(), size, deadline);
    return frame;
}

void Wire::report(Type type, std::string_view message) const noexcept {
    if (socket_.fd() == -1) {
        return;
    }
    try {
        const auto deadline = Clock::now() + std::min(timeout_, Timeout(100));
        send_until(type, message.data(), std::min(message.size(), max_control), deadline);
    } catch (...) {
    }
}

void Wire::write_payload(const void* data, std::size_t bytes) const {
    socket_.write(data, bytes, Clock::now() + timeout_);
}

void Wire::read_payload(void* data, std::size_t bytes) const {
    socket_.read(data, bytes, Clock::now() + timeout_);
}

void check_capacity(std::size_t capacity, std::size_t maximum) {
    if (capacity == 0 || capacity > maximum) {
        throw std::invalid_argument("logical capacity must be between 1 and " +
                                    std::to_string(maximum) + " bytes");
    }
}

void check_timeout(Timeout timeout) {
    if (timeout.count() <= 0 || timeout.count() > INT_MAX) {
        throw std::invalid_argument("control timeout must be between 1 and INT_MAX ms");
    }
}

Sender::Sender(Socket socket, Timeout timeout) : wire_(std::move(socket), timeout) {}

Frame Sender::expect(Type type, std::size_t size) {
    const auto frame = wire_.receive();
    if (frame.type == Type::closed && (type == Type::closed || frame.size != 0)) {
        export_pending_ = false;
        if (type != Type::closed || frame.size != 0) {
            peer_error(frame);
        }
    } else if (frame.type == Type::error) {
        peer_error(frame);
    }
    expect_frame(frame, type, size);
    return frame;
}

void Sender::open(const Offer& offer, bool ipc) {
    if (state_ != State::setup) {
        throw std::logic_error("channel setup has already been attempted");
    }
    state_ = State::failed;
    capacity_ = offer.capacity;
    std::array<std::uint8_t, hello_ipc> payload;
    put_u64(payload.data(), offer.capacity);
    std::copy(offer.uuid.begin(), offer.uuid.end(), payload.data() + 8);
    std::copy(offer.handle.begin(), offer.handle.end(), payload.data() + hello_prefix);
    export_pending_ = ipc;
    wire_.send(Type::hello, payload.data(), ipc ? hello_ipc : hello_prefix);
    expect(Type::opened, 0);
    state_ = State::idle;
}

void Sender::acquire() {
    wait();
    state_ = State::acquired;
}

void Sender::check_publish(std::size_t bytes) const {
    if (state_ != State::acquired) {
        throw std::logic_error("publish requires an acquired buffer");
    }
    if (bytes == 0 || bytes > capacity_) {
        throw std::invalid_argument("invalid payload length");
    }
    if (sequence_ == 0) {
        throw std::overflow_error("sequence space exhausted");
    }
}

void Sender::publish(std::size_t bytes, const void* staged) {
    check_publish(bytes);
    state_ = State::failed;
    std::uint8_t payload[16];
    put_u64(payload, sequence_);
    put_u64(payload + 8, bytes);
    wire_.send(Type::ready, payload, sizeof(payload));
    if (staged != nullptr) {
        wire_.write_payload(staged, bytes);
    }
    state_ = State::published;
}

void Sender::wait() {
    if (state_ == State::idle) {
        return;
    }
    if (state_ != State::published) {
        throw std::logic_error("wait requires an idle or published channel");
    }
    state_ = State::failed;
    const auto frame = expect(Type::ack, 8);
    if (get_u64(frame.data.data()) != sequence_) {
        throw std::runtime_error("invalid ACK sequence");
    }
    ++sequence_;
    state_ = State::idle;
}

void Sender::close() {
    if (state_ == State::closed) {
        return;
    }
    wait();
    state_ = State::failed;
    wire_.send(Type::fin);
    expect(Type::closed, 0);
    state_ = State::closed;
    wire_.reset();
}

void Sender::abort(std::string_view reason) noexcept {
    wire_.report(Type::error, reason);
    wire_.reset();
    state_ = State::failed;
}

Receiver::Receiver(Socket socket, Timeout timeout) : wire_(std::move(socket), timeout) {}

Offer Receiver::offer(bool ipc, std::size_t maximum) {
    if (state_ != State::setup) {
        throw std::logic_error("channel setup has already been attempted");
    }
    state_ = State::failed;
    const auto frame = wire_.receive();
    if (frame.type == Type::error) {
        peer_error(frame);
    }
    expect_frame(frame, Type::hello, ipc ? hello_ipc : hello_prefix);
    Offer offer{get_u64(frame.data.data())};
    check_capacity(offer.capacity, maximum);
    std::copy_n(frame.data.data() + 8, offer.uuid.size(), offer.uuid.data());
    if (ipc) {
        std::copy_n(frame.data.data() + hello_prefix, offer.handle.size(), offer.handle.data());
    }
    capacity_ = offer.capacity;
    state_ = State::offered;
    return offer;
}

void Receiver::opened() {
    if (state_ != State::offered) {
        throw std::logic_error("OPENED requires a valid HELLO");
    }
    state_ = State::failed;
    wire_.send(Type::opened);
    state_ = State::idle;
}

std::optional<Ready> Receiver::receive(void* staged) {
    if (state_ == State::fin) {
        return std::nullopt;
    }
    if (state_ != State::idle) {
        throw std::logic_error("receive requires an idle channel");
    }
    state_ = State::failed;
    const auto frame = wire_.receive();
    if (frame.type == Type::error) {
        peer_error(frame);
    }
    if (frame.type == Type::fin) {
        expect_frame(frame, Type::fin, 0);
        state_ = State::fin;
        return std::nullopt;
    }
    expect_frame(frame, Type::ready, 16);
    const Ready ready{get_u64(frame.data.data()), get_u64(frame.data.data() + 8)};
    if (ready.sequence != sequence_ || sequence_ == 0) {
        throw std::runtime_error("invalid READY sequence");
    }
    if (ready.bytes == 0 || ready.bytes > capacity_) {
        throw std::runtime_error("invalid READY payload length");
    }
    if (staged != nullptr) {
        wire_.read_payload(staged, ready.bytes);
    }
    state_ = State::borrowed;
    return ready;
}

void Receiver::check_release() const {
    if (state_ != State::borrowed) {
        throw std::logic_error("release requires a received buffer");
    }
}

void Receiver::release() {
    check_release();
    state_ = State::failed;
    std::uint8_t payload[8];
    put_u64(payload, sequence_);
    wire_.send(Type::ack, payload, sizeof(payload));
    ++sequence_;
    state_ = State::idle;
}

void Receiver::check_close() const {
    if (state_ != State::fin && state_ != State::closed) {
        throw std::logic_error("close requires FIN after the last release");
    }
}

void Receiver::close() {
    check_close();
    if (state_ == State::closed) {
        return;
    }
    state_ = State::failed;
    wire_.send(Type::closed);
    state_ = State::closed;
    wire_.reset();
}

void Receiver::abort(bool unmapped, std::string_view reason) noexcept {
    wire_.report(unmapped ? Type::closed : Type::error, reason);
    wire_.reset();
    state_ = State::failed;
}

} // namespace gpulink::detail
