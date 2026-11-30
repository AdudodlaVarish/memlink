#include "protocol.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace gpulink::detail {
namespace {

constexpr std::size_t hello_prefix = 8 + Uuid{}.size();
constexpr std::size_t hello_ipc = hello_prefix + Handle{}.size();
constexpr std::size_t hello_events = hello_ipc + Handle{}.size();
constexpr std::size_t hello_v3 = 8 + 8 + 1 + Uuid{}.size() + Handle{}.size() +
                                 max_queue_depth * Handle{}.size();
static_assert(hello_events <= max_control && hello_v3 <= max_control);

std::string_view type_name(Type type) {
    switch (type) {
    case Type::hello: return "HELLO";
    case Type::opened: return "OPENED";
    case Type::ready: return "READY";
    case Type::ack: return "ACK";
    case Type::fin: return "FIN";
    case Type::closed: return "CLOSED";
    case Type::error: return "ERROR";
    case Type::established: return "ESTABLISHED";
    case Type::released: return "RELEASED";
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

Wire::Wire(Socket socket, Timeout timeout, bool events, bool depth_two)
    : socket_(std::move(socket)), timeout_(timeout), events_(events || depth_two),
      depth_two_(depth_two) {
    check_timeout(timeout_);
}

void Wire::send_until(Type type, const void* data, std::size_t size, Deadline deadline) const {
    if (size > max_control) {
        throw std::invalid_argument("control frame too large");
    }
    std::array<std::uint8_t, 4 + max_control> buf;
    buf[0] = version();
    buf[1] = static_cast<std::uint8_t>(type);
    buf[2] = static_cast<std::uint8_t>(size >> 8);
    buf[3] = static_cast<std::uint8_t>(size);
    if (size != 0) {
        std::memcpy(buf.data() + 4, data, size);
    }
    if (events_ && !writable_) {
        throw std::runtime_error("incomplete control write");
    }
    writable_ = false;
    socket_.write(buf.data(), 4 + size, deadline);
    writable_ = true;
}

void Wire::send(Type type, const void* data, std::size_t size) const {
    send_until(type, data, size, Clock::now() + timeout_);
}

Frame Wire::receive() const {
    return receive_until(Clock::now() + timeout_);
}

Frame Wire::receive_until(Deadline deadline) const {
    if (events_ && !readable_) {
        throw std::runtime_error("incomplete control read");
    }
    readable_ = false;
    std::uint8_t header[4];
    socket_.read(header, sizeof(header), deadline);
    if (header[0] != version()) {
        throw std::runtime_error("unsupported protocol version " + std::to_string(header[0]));
    }
    if (header[1] < static_cast<unsigned>(Type::hello) ||
        header[1] > static_cast<unsigned>(events_ ? Type::released : Type::error)) {
        throw std::runtime_error("unknown control message type");
    }
    const std::size_t size = (std::size_t(header[2]) << 8) | header[3];
    if (size > max_control) {
        throw std::runtime_error("control frame too large");
    }
    Frame frame{static_cast<Type>(header[1]), size, {}};
    socket_.read(frame.data.data(), size, deadline);
    readable_ = true;
    return frame;
}

Frame Wire::receive_event(bool& export_pending) const {
    const auto frame = receive();
    if (frame.type == Type::released) {
        expect_frame(frame, Type::released, 0);
        export_pending = false;
        // ERROR carries the reason separately, after the release certificate.
        const auto error = receive();
        if (error.type == Type::error) {
            peer_error(error);
        }
        throw std::runtime_error("peer RELEASED without ERROR");
    }
    if (frame.type == Type::error) {
        peer_error(frame);
    }
    return frame;
}

void Wire::abort_event(bool released, bool& export_pending, std::string_view reason) noexcept {
    if (released) {
        report(Type::released, {});
    }
    report(Type::error, reason);
    const auto deadline = Clock::now() + std::min(timeout_, Timeout(150));
    try {
        while (export_pending && readable_ && socket_.fd() != -1) {
            const auto frame = receive_until(deadline);
            if (frame.type == Type::released && frame.size == 0) {
                export_pending = false;
            }
        }
    } catch (...) {
    }
    reset();
}

void Wire::finish_output() {
    writable_ = false;
    socket_.shutdown_write();
}

void Wire::finish_input() {
    readable_ = false;
    socket_.expect_eof(Clock::now() + timeout_);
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

std::size_t aligned_slot_stride(std::size_t capacity) {
    if (capacity == 0 || capacity > std::numeric_limits<std::size_t>::max() -
                                      (slot_alignment - 1)) {
        throw std::overflow_error("slot stride overflows alignment rounding");
    }
    return (capacity + slot_alignment - 1) / slot_alignment * slot_alignment;
}

std::size_t ipc_allocation_size(std::size_t capacity, std::size_t depth) {
    if (depth < 1 || depth > max_queue_depth) {
        throw std::invalid_argument("queue depth must be 1 or 2");
    }
    const auto stride = aligned_slot_stride(capacity);
    if (stride > std::numeric_limits<std::size_t>::max() / depth) {
        throw std::overflow_error("IPC allocation span overflows slot multiplication");
    }
    const auto span = stride * depth;
    if (span > std::numeric_limits<std::size_t>::max() - (ipc_allocation_alignment - 1)) {
        throw std::overflow_error("IPC allocation size overflows allocation rounding");
    }
    return (span + ipc_allocation_alignment - 1) / ipc_allocation_alignment *
           ipc_allocation_alignment;
}

void check_event_layout(std::size_t capacity, std::size_t stride, std::size_t depth,
                        std::size_t max_capacity, std::size_t max_allocation) {
    check_capacity(capacity, max_capacity);
    if (depth != 1 && depth != 2) {
        throw std::invalid_argument("event queue depth must be 1 or 2");
    }
    if (stride != aligned_slot_stride(capacity)) {
        throw std::invalid_argument("invalid event slot stride");
    }
    const auto allocation = ipc_allocation_size(capacity, depth);
    if (allocation > max_allocation) {
        throw std::invalid_argument("rounded IPC allocation exceeds configured limit");
    }
}

void check_timeout(Timeout timeout) {
    if (timeout.count() <= 0 || timeout.count() > INT_MAX) {
        throw std::invalid_argument("control timeout must be between 1 and INT_MAX ms");
    }
}

Sender::Sender(Socket socket, Timeout timeout, bool events, bool depth_two)
    : wire_(std::move(socket), timeout, events, depth_two) {}

Frame Sender::expect(Type type, std::size_t size) {
    if (wire_.events()) {
        const auto frame = wire_.receive_event(export_pending_);
        expect_frame(frame, type, size);
        return frame;
    }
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

Handle Sender::open(const Offer& offer, bool ipc) {
    const auto handles = open_impl(offer, ipc);
    return wire_.depth_two() ? handles[0] : (wire_.events() ? handles[0] : Handle{});
}

EventHandles Sender::open_slots(const Offer& offer, bool ipc) {
    if (!wire_.depth_two()) {
        throw std::logic_error("open_slots requires depth-two framing");
    }
    return open_impl(offer, ipc);
}

EventHandles Sender::open_impl(const Offer& offer, bool ipc) {
    if (state_ != State::setup) {
        throw std::logic_error("channel setup has already been attempted");
    }
    if (wire_.events() && !ipc) {
        throw std::logic_error("event mode requires IPC framing");
    }
    state_ = State::failed;
    capacity_ = offer.capacity;
    std::array<std::uint8_t, hello_v3> payload{};
    put_u64(payload.data(), offer.capacity);
    EventHandles done{};
    export_pending_ = ipc;
    if (wire_.depth_two()) {
        if (!ipc || offer.depth != 2 || offer.stride != aligned_slot_stride(offer.capacity)) {
            throw std::invalid_argument("invalid depth-two event offer");
        }
        put_u64(payload.data() + 8, offer.stride);
        payload[16] = offer.depth;
        std::copy(offer.uuid.begin(), offer.uuid.end(), payload.data() + 17);
        std::copy(offer.handle.begin(), offer.handle.end(), payload.data() + 33);
        for (std::size_t i = 0; i < max_queue_depth; ++i) {
            std::copy(offer.ready_events[i].begin(), offer.ready_events[i].end(),
                      payload.data() + 97 + i * Handle{}.size());
        }
        wire_.send(Type::hello, payload.data(), hello_v3);
        const auto frame = expect(Type::opened, max_queue_depth * Handle{}.size());
        for (std::size_t i = 0; i < max_queue_depth; ++i) {
            std::copy_n(frame.data.data() + i * Handle{}.size(), Handle{}.size(), done[i].data());
        }
        state_ = State::opened;
        return done;
    }
    if (wire_.events()) {
        std::copy(offer.uuid.begin(), offer.uuid.end(), payload.data() + 8);
        std::copy(offer.handle.begin(), offer.handle.end(), payload.data() + hello_prefix);
        std::copy(offer.ready_event.begin(), offer.ready_event.end(), payload.data() + hello_ipc);
        wire_.send(Type::hello, payload.data(), hello_events);
        const auto frame = expect(Type::opened, done[0].size());
        std::copy_n(frame.data.data(), done[0].size(), done[0].data());
        state_ = State::opened;
        return done;
    }
    std::copy(offer.uuid.begin(), offer.uuid.end(), payload.data() + 8);
    std::copy(offer.handle.begin(), offer.handle.end(), payload.data() + hello_prefix);
    wire_.send(Type::hello, payload.data(), ipc ? hello_ipc : hello_prefix);
    expect(Type::opened, 0);
    state_ = State::idle;
    return done;
}

void Sender::established() {
    if (state_ != State::opened) {
        throw std::logic_error("ESTABLISHED requires a valid OPENED");
    }
    state_ = State::failed;
    wire_.send(Type::established);
    state_ = State::idle;
}

std::size_t Sender::acquire() {
    if (!wire_.depth_two()) {
        const bool pending = state_ == State::published;
        if (pending && wire_.events()) {
            ++metrics_.full_queue_acquires;
            const auto start = Clock::now();
            wait();
            const auto elapsed = static_cast<std::uint64_t>(std::max<std::int64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count(), 0));
            ++metrics_.acquire_ack_waits;
            metrics_.acquire_ack_wait_ns += elapsed;
            metrics_.acquire_ack_wait_max_ns = std::max(metrics_.acquire_ack_wait_max_ns, elapsed);
        } else {
            wait();
        }
        acquired_sequence_ = sequence_;
        acquired_slot_ = 0;
        state_ = State::acquired;
        return 0;
    }
    if (state_ != State::idle && state_ != State::published) {
        throw std::logic_error("acquire requires an idle depth-two channel");
    }
    if (sequence_exhausted_) {
        throw std::overflow_error("sequence space exhausted");
    }
    const auto next_slot = static_cast<std::size_t>((sequence_ - 1) % max_queue_depth);
    if (state_ == State::published && last_acknowledged_ < last_published_ &&
        last_published_ - last_acknowledged_ >= max_queue_depth) {
        ++metrics_.full_queue_acquires;
    }
    // Consume FIFO ACKs until this slot's previous generation is released.
    while (slot_sequence_[next_slot] != 0 && last_acknowledged_ < slot_sequence_[next_slot]) {
        receive_ack(true);
    }
    acquired_sequence_ = sequence_;
    acquired_slot_ = next_slot;
    state_ = State::acquired;
    return next_slot;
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
    if (wire_.depth_two()) {
        std::uint8_t payload[17];
        put_u64(payload, sequence_);
        payload[8] = static_cast<std::uint8_t>(acquired_slot_);
        put_u64(payload + 9, bytes);
        wire_.send(Type::ready, payload, sizeof(payload));
        last_published_ = sequence_;
        slot_sequence_[acquired_slot_] = sequence_;
        const auto outstanding = last_published_ - last_acknowledged_;
        metrics_.max_unacknowledged = std::max(metrics_.max_unacknowledged, outstanding);
        sequence_exhausted_ = sequence_ == std::numeric_limits<std::uint64_t>::max();
        if (!sequence_exhausted_) ++sequence_;
    } else {
        std::uint8_t payload[16];
        put_u64(payload, sequence_);
        put_u64(payload + 8, bytes);
        wire_.send(Type::ready, payload, sizeof(payload));
        if (wire_.events()) {
            last_published_ = sequence_;
            metrics_.max_unacknowledged = std::max<std::uint64_t>(metrics_.max_unacknowledged, 1);
        }
    }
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
    if (wire_.depth_two()) {
        if (state_ == State::acquired) {
            throw std::logic_error("wait cannot run while holding a producer lease");
        }
        while (last_acknowledged_ < last_published_) receive_ack(false);
        state_ = State::idle;
        return;
    }
    state_ = State::failed;
    const auto frame = expect(Type::ack, 8);
    if (get_u64(frame.data.data()) != sequence_) throw std::runtime_error("invalid ACK sequence");
    if (wire_.events()) last_acknowledged_ = sequence_;
    ++sequence_;
    state_ = State::idle;
}

void Sender::receive_ack(bool backpressure) {
    const auto start = Clock::now();
    const auto frame = expect(Type::ack, wire_.depth_two() ? 9 : 8);
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    if (backpressure) {
        ++metrics_.acquire_ack_waits;
        metrics_.acquire_ack_wait_ns += static_cast<std::uint64_t>(std::max<std::int64_t>(elapsed, 0));
        metrics_.acquire_ack_wait_max_ns = std::max(metrics_.acquire_ack_wait_max_ns,
            static_cast<std::uint64_t>(std::max<std::int64_t>(elapsed, 0)));
    }
    const auto sequence = get_u64(frame.data.data());
    const auto slot = wire_.depth_two() ? frame.data[8] : std::size_t(0);
    if (sequence != last_acknowledged_ + 1 || sequence > last_published_ ||
        slot != ((sequence - 1) % max_queue_depth)) {
        throw std::runtime_error("invalid ACK sequence or slot");
    }
    ++last_acknowledged_;
    if (!wire_.depth_two()) {
        if (sequence != sequence_) throw std::runtime_error("invalid ACK sequence");
        ++sequence_;
    }
}

void Sender::close() {
    if (state_ == State::closed) {
        return;
    }
    wait();
    state_ = State::failed;
    wire_.send(Type::fin);
    if (wire_.events()) {
        wire_.finish_output();
    }
    expect(Type::closed, 0);
    export_pending_ = false;
    state_ = State::closed;
    wire_.reset();
}

void Sender::abort(std::string_view reason, bool released) noexcept {
    if (wire_.events()) {
        wire_.abort_event(released, export_pending_, reason);
    } else {
        wire_.report(Type::error, reason);
        wire_.reset();
    }
    state_ = State::failed;
}

Receiver::Receiver(Socket socket, Timeout timeout, bool events, bool depth_two)
    : wire_(std::move(socket), timeout, events, depth_two) {}

Offer Receiver::offer(bool ipc, std::size_t maximum, std::size_t max_allocation) {
    if (state_ != State::setup) {
        throw std::logic_error("channel setup has already been attempted");
    }
    state_ = State::failed;
    const auto frame = wire_.events() ? wire_.receive_event(export_pending_) : wire_.receive();
    if (frame.type == Type::error) {
        peer_error(frame);
    }
    if (wire_.events() && !ipc) {
        throw std::logic_error("event mode requires IPC framing");
    }
    expect_frame(frame, Type::hello, wire_.depth_two() ? hello_v3 : wire_.events() ? hello_events : ipc ? hello_ipc : hello_prefix);
    const auto wire_capacity = get_u64(frame.data.data());
    if (wire_capacity > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("offered capacity exceeds host size_t");
    }
    Offer offer{static_cast<std::size_t>(wire_capacity)};
    if (wire_.depth_two()) {
        const auto wire_stride = get_u64(frame.data.data() + 8);
        if (wire_stride > std::numeric_limits<std::size_t>::max()) {
            throw std::runtime_error("offered slot stride exceeds host size_t");
        }
        offer.stride = static_cast<std::size_t>(wire_stride);
        offer.depth = frame.data[16];
        std::copy_n(frame.data.data() + 17, offer.uuid.size(), offer.uuid.data());
        check_event_layout(offer.capacity, offer.stride, offer.depth, maximum, max_allocation);
        if (offer.depth != max_queue_depth) throw std::runtime_error("v3 requires depth two");
    } else {
        check_capacity(offer.capacity, maximum);
        std::copy_n(frame.data.data() + 8, offer.uuid.size(), offer.uuid.data());
    }
    if (ipc) {
        const auto offset = wire_.depth_two() ? 33 : hello_prefix;
        std::copy_n(frame.data.data() + offset, offer.handle.size(), offer.handle.data());
    }
    if (wire_.depth_two()) {
        for (std::size_t i = 0; i < max_queue_depth; ++i) {
            std::copy_n(frame.data.data() + 97 + i * Handle{}.size(), Handle{}.size(),
                        offer.ready_events[i].data());
        }
    } else if (wire_.events()) {
        std::copy_n(frame.data.data() + hello_ipc, offer.ready_event.size(), offer.ready_event.data());
    }
    capacity_ = offer.capacity;
    state_ = State::offered;
    return offer;
}

void Receiver::opened(const Handle& done_event) {
    if (state_ != State::offered) {
        throw std::logic_error("OPENED requires a valid HELLO");
    }
    state_ = State::failed;
    if (wire_.events()) {
        export_pending_ = true;
        wire_.send(Type::opened, done_event.data(), done_event.size());
        expect_frame(wire_.receive_event(export_pending_), Type::established, 0);
    } else {
        wire_.send(Type::opened);
    }
    state_ = State::idle;
}

void Receiver::opened_slots(const EventHandles& done_events) {
    if (!wire_.depth_two() || state_ != State::offered) {
        throw std::logic_error("opened_slots requires an offered depth-two channel");
    }
    state_ = State::failed;
    export_pending_ = true;
    std::array<std::uint8_t, max_queue_depth * Handle{}.size()> payload{};
    for (std::size_t i = 0; i < max_queue_depth; ++i) {
        std::copy(done_events[i].begin(), done_events[i].end(), payload.data() + i * Handle{}.size());
    }
    wire_.send(Type::opened, payload.data(), payload.size());
    expect_frame(wire_.receive_event(export_pending_), Type::established, 0);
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
    const auto frame = wire_.events() ? wire_.receive_event(export_pending_) : wire_.receive();
    if (frame.type == Type::error) {
        peer_error(frame);
    }
    if (frame.type == Type::fin) {
        expect_frame(frame, Type::fin, 0);
        if (wire_.events()) {
            wire_.finish_input();
        }
        export_pending_ = false;
        state_ = State::fin;
        return std::nullopt;
    }
    expect_frame(frame, Type::ready, wire_.depth_two() ? 17 : 16);
    const Ready ready = wire_.depth_two()
        ? Ready{get_u64(frame.data.data()), get_u64(frame.data.data() + 9), frame.data[8]}
        : Ready{get_u64(frame.data.data()), get_u64(frame.data.data() + 8), 0};
    if (sequence_exhausted_ || ready.sequence != sequence_ || sequence_ == 0 ||
        (wire_.depth_two() && ready.slot != ((sequence_ - 1) % max_queue_depth))) {
        throw std::runtime_error("invalid READY sequence");
    }
    if (ready.bytes == 0 || ready.bytes > capacity_) {
        throw std::runtime_error("invalid READY payload length");
    }
    if (staged != nullptr) {
        wire_.read_payload(staged, ready.bytes);
    }
    state_ = State::borrowed;
    borrowed_slot_ = ready.slot;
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
    std::uint8_t payload[9];
    put_u64(payload, sequence_);
    if (wire_.depth_two()) payload[8] = borrowed_slot_;
    wire_.send(Type::ack, payload, wire_.depth_two() ? 9 : 8);
    sequence_exhausted_ = sequence_ == std::numeric_limits<std::uint64_t>::max();
    if (!sequence_exhausted_) ++sequence_;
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
    if (wire_.events()) {
        wire_.abort_event(unmapped, export_pending_, reason);
    } else {
        wire_.report(unmapped ? Type::closed : Type::error, reason);
        wire_.reset();
    }
    state_ = State::failed;
}

} // namespace gpulink::detail
