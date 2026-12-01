#include "gpulink.hpp"

#include "cuda_check.hpp"
#include "interop_events.hpp"
#include "protocol.hpp"
#include "ptrace_peer.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gpulink {
using namespace detail;
namespace {

static_assert(sizeof(cudaIpcMemHandle_t) == Handle{}.size());

void validate_options(const Options& options) {
    check_timeout(options.timeout);
    if (options.queue_depth != 1 && options.queue_depth != 2) {
        throw std::invalid_argument("queue_depth must be 1 or 2");
    }
    if (options.queue_depth == 2 && options.sync_mode != SyncMode::IpcEvents) {
        throw std::invalid_argument("queue_depth 2 requires IpcEvents");
    }
    if (options.sync_mode != SyncMode::Host && options.sync_mode != SyncMode::IpcEvents) {
        throw std::invalid_argument("unsupported synchronization mode");
    }
    if (options.max_capacity_bytes == 0 || options.max_allocation_bytes == 0) {
        throw std::invalid_argument("capacity and allocation limits must be positive");
    }
}

} // namespace

struct Producer::Impl {
    Impl(int device, std::size_t capacity, Options options)
        : device(device), offer{capacity}, options(options) {}

    ~Impl() {
        if (event_mode()) {
            abort_events("producer left before orderly close");
            if (!cleanup_safe || (sender && sender->export_pending())) {
                return;
            }
            try {
                free_exports();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "producer cleanup: %s\n", e.what());
            }
            return;
        }
        const bool pending = sender && sender->export_pending();
        if (sender) {
            sender->abort("producer left before orderly close");
        }
        // A lost socket gives no information about the importer's mapping.
        if (data != nullptr && !pending && cudaSetDevice(device) == cudaSuccess) {
            cudaFree(data);
        }
    }

    bool event_mode() const { return options.sync_mode == SyncMode::IpcEvents; }

    void free_exports() {
        if (data == nullptr && events[0].owned == nullptr && events[1].owned == nullptr) {
            return;
        }
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        for (std::size_t i = 0; i < options.queue_depth; ++i) events[i].close_export();
        if (data != nullptr) {
            check_cuda(cudaFree(data), "cudaFree(export)");
            data = nullptr;
        }
    }

    void abort_events(const char* reason) noexcept {
        if (closed || std::exchange(aborted, true) || !sender) {
            return;
        }
        try {
            if (has_event_state()) {
                check_cuda(cudaSetDevice(device), "cudaSetDevice");
                drain_events();
                for (std::size_t i = 0; i < options.queue_depth; ++i) events[i].close_import();
            }
        } catch (const std::exception& error) {
            cleanup_safe = false;
            std::fprintf(stderr, "producer cleanup: %s\n", error.what());
        }
        sender->abort(reason, cleanup_safe);
    }

    bool has_event_state() const {
        for (const auto& event : events) {
            if (event.stream || event.imported || event.owned) return true;
        }
        return false;
    }

    void drain_events() {
        // Every slot is bound to this endpoint's one fixed stream.
        events[0].drain();
    }

    void complete_done() {
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        for (std::size_t i = 0; i < options.queue_depth; ++i) {
            if (slot_last_sequence[i] != 0 && completed_sequence[i] < slot_last_sequence[i]) {
                if (options.queue_depth == 2 &&
                    slot_last_sequence[i] > sender->last_published_sequence()) {
                    throw std::logic_error("completion requested for an unrecorded done generation");
                }
                complete_event(events[i].imported);
                completed_sequence[i] = slot_last_sequence[i];
            }
        }
    }

    Sender& channel() {
        if (!sender) {
            throw std::logic_error("accept must complete before using the producer");
        }
        return *sender;
    }

    template<class Operation>
    void run(Operation operation) {
        try {
            operation(channel());
        } catch (const std::exception& e) {
            if (event_mode()) {
                abort_events(e.what());
            } else if (sender) {
                sender->abort(e.what());
            }
            throw;
        }
    }

    int device;
    Offer offer;
    Options options;
    void* data = nullptr;
    std::unique_ptr<Listener> listener;
    std::optional<Sender> sender;
    std::array<IpcEvents, max_queue_depth> events{};
    std::array<std::uint64_t, max_queue_depth> slot_last_sequence{};
    std::array<std::uint64_t, max_queue_depth> done_waited_sequence{};
    std::array<std::uint64_t, max_queue_depth> completed_sequence{};
    std::size_t allocation_bytes = 0;
    bool cleanup_safe = true;
    bool aborted = false;
    bool closed = false;
};

Producer::Producer(const std::string& socket_path, std::size_t capacity_bytes, int device_id,
                   Options options)
    : impl_(nullptr) {
    validate_options(options);
    const auto stride = aligned_slot_stride(capacity_bytes);
    const auto bytes = ipc_allocation_size(capacity_bytes, options.queue_depth);
    check_event_layout(capacity_bytes, stride, options.queue_depth,
                       options.max_capacity_bytes, options.max_allocation_bytes);
    impl_ = std::make_unique<Impl>(device_id, capacity_bytes, options);
    impl_->allocation_bytes = bytes;
    impl_->offer.stride = stride;
    impl_->offer.depth = static_cast<std::uint8_t>(options.queue_depth);
    impl_->offer.uuid = device_uuid(device_id);
    check_cuda(cudaMalloc(&impl_->data, bytes), "cudaMalloc(export)");
    cudaIpcMemHandle_t handle{};
    check_cuda(cudaIpcGetMemHandle(&handle, impl_->data), "cudaIpcGetMemHandle");
    std::memcpy(impl_->offer.handle.data(), &handle, sizeof(handle));
    if (impl_->event_mode()) {
        for (std::size_t i = 0; i < options.queue_depth; ++i) {
            impl_->offer.ready_events[i] = impl_->events[i].create();
        }
        impl_->offer.ready_event = impl_->offer.ready_events[0];
    }
    impl_->listener = std::make_unique<Listener>(socket_path);
}

Producer::~Producer() noexcept = default;

void Producer::accept() {
    if (!impl_->listener || impl_->sender) {
        throw std::logic_error("accept can only be attempted once");
    }
    auto listener = std::move(impl_->listener);
    pid_t peer_pid{};
    const auto timeout = impl_->options.timeout;
    auto socket = listener->accept(Clock::now() + timeout, &peer_pid);
    impl_->listener = std::move(listener);
    impl_->sender.emplace(std::move(socket), timeout, impl_->event_mode(),
                          impl_->options.queue_depth == 2);
    impl_->run([&](auto& sender) {
        std::optional<PtracePeer> permission;
        if (impl_->options.allow_peer_ptrace) {
            permission.emplace(peer_pid);
        }
        EventHandles done{};
        if (impl_->options.queue_depth == 2) done = sender.open_slots(impl_->offer, true);
        else done[0] = sender.open(impl_->offer, true);
        if (permission) {
            permission->revoke();
        }
        if (impl_->event_mode()) {
            check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
            for (std::size_t i = 0; i < impl_->options.queue_depth; ++i) impl_->events[i].open(done[i]);
            sender.established();
        }
    });
}

Buffer Producer::acquire() {
    if (impl_->event_mode()) {
        throw std::logic_error("event IPC requires acquire(stream)");
    }
    return acquire(nullptr);
}

Buffer Producer::acquire(cudaStream_t stream) {
    if (impl_->event_mode()) for (std::size_t i = 0; i < impl_->options.queue_depth; ++i)
        impl_->events[i].check_stream(stream);
    std::size_t slot = 0;
    impl_->run([&](auto& sender) {
        slot = sender.acquire();
        if (impl_->event_mode()) {
            check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
            impl_->events[slot].bind(stream);
            const auto previous = impl_->slot_last_sequence[slot];
            if (previous != 0 && impl_->completed_sequence[slot] < previous &&
                impl_->done_waited_sequence[slot] < previous) {
                wait_event(stream, impl_->events[slot].imported);
                impl_->done_waited_sequence[slot] = previous;
            }
        }
    });
    auto* slot_data = static_cast<std::uint8_t*>(impl_->data) + slot * impl_->offer.stride;
    return {slot_data, impl_->offer.capacity};
}

void Producer::publish(std::size_t bytes, cudaStream_t stream) {
    impl_->channel().check_publish(bytes);
    if (impl_->event_mode()) for (std::size_t i = 0; i < impl_->options.queue_depth; ++i)
        impl_->events[i].check_stream(stream);
    impl_->run([&](auto& sender) {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        if (impl_->event_mode()) {
            const auto slot = static_cast<std::size_t>((sender.acquired_sequence() - 1) % impl_->options.queue_depth);
            impl_->events[slot].bind(stream);
            record_event(impl_->events[slot].owned, stream);
            impl_->slot_last_sequence[slot] = sender.acquired_sequence();
        } else {
            check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(publish)");
        }
        sender.publish(bytes);
    });
}

void Producer::wait() {
    impl_->run([&](auto& sender) {
        sender.wait();
        if (impl_->event_mode()) impl_->complete_done();
    });
}

ProducerMetrics Producer::metrics() const noexcept {
    if (!impl_->sender) return {};
    const auto value = impl_->sender->metrics();
    return {value.acquire_ack_waits, value.acquire_ack_wait_ns,
            value.acquire_ack_wait_max_ns, value.full_queue_acquires,
            value.max_unacknowledged, impl_->offer.capacity, impl_->offer.stride,
            impl_->allocation_bytes, impl_->options.queue_depth,
            impl_->event_mode() ? 2 * impl_->options.queue_depth : 0};
}

void Producer::close() {
    if (impl_->event_mode()) {
        if (!impl_->closed) {
            impl_->run([&](auto& sender) {
                sender.wait();
                impl_->complete_done();
                check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
                impl_->drain_events();
                for (std::size_t i = 0; i < impl_->options.queue_depth; ++i)
                    impl_->events[i].close_import();
                sender.close();
                impl_->closed = true;
                impl_->free_exports();
            });
            impl_->listener.reset();
        }
        return;
    }
    impl_->run([](auto& sender) { sender.close(); });
    if (impl_->data != nullptr) {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        check_cuda(cudaFree(std::exchange(impl_->data, nullptr)), "cudaFree(export)");
    }
    impl_->listener.reset();
}

bool Producer::export_pending() const noexcept {
    return impl_->sender && impl_->sender->export_pending();
}

struct Consumer::Impl {
    Impl(const std::string& path, int device, Options options)
        : device(device), options(options),
          receiver(connect(path, options.timeout), options.timeout, event_mode(),
                   options.queue_depth == 2) {}

    ~Impl() { abort("consumer left before orderly close"); }

    static Socket connect(const std::string& path, Timeout timeout) {
        check_timeout(timeout);
        return Socket::connect(path, Clock::now() + timeout);
    }

    bool event_mode() const { return options.sync_mode == SyncMode::IpcEvents; }

    void open() {
        if (options.queue_depth != 1 && options.queue_depth != 2)
            throw std::invalid_argument("queue_depth must be 1 or 2");
        if (options.queue_depth == 2 && options.sync_mode != SyncMode::IpcEvents)
            throw std::invalid_argument("queue_depth 2 requires IpcEvents");
        const auto offer = receiver.offer(true, options.max_capacity_bytes,
                                          options.max_allocation_bytes);
        if (offer.depth != options.queue_depth)
            throw std::runtime_error("producer and consumer queue depths differ");
        if (offer.uuid != device_uuid(device)) {
            throw std::runtime_error("consumer device UUID differs from producer device UUID");
        }
        slot_stride = offer.depth == 2 ? offer.stride : aligned_slot_stride(offer.capacity);
        cudaIpcMemHandle_t handle{};
        std::memcpy(&handle, offer.handle.data(), sizeof(handle));
        void* mapped = nullptr;
        check_cuda(cudaIpcOpenMemHandle(&mapped, handle, cudaIpcMemLazyEnablePeerAccess),
                   "cudaIpcOpenMemHandle");
        data = mapped;
        if (event_mode()) {
            EventHandles done{};
            for (std::size_t i = 0; i < options.queue_depth; ++i) {
                events[i].open(options.queue_depth == 2 ? offer.ready_events[i] : offer.ready_event);
                done[i] = events[i].create();
            }
            if (options.queue_depth == 2) receiver.opened_slots(done);
            else receiver.opened(done[0]);
        } else {
            receiver.opened();
        }
    }

    void unmap() {
        if (data != nullptr) {
            check_cuda(cudaSetDevice(device), "cudaSetDevice");
            check_cuda(cudaIpcCloseMemHandle(data), "cudaIpcCloseMemHandle");
            data = nullptr;
        }
    }

    void abort(const char* reason) noexcept {
        if (event_mode()) {
            if (closed || std::exchange(aborted, true)) {
                return;
            }
            bool drained = false;
            try {
                if (data || has_event_state()) {
                    check_cuda(cudaSetDevice(device), "cudaSetDevice");
                    drain_events();
                    for (std::size_t i = 0; i < options.queue_depth; ++i) events[i].close_import();
                    unmap();
                }
                drained = true;
            } catch (const std::exception& error) {
                std::fprintf(stderr, "consumer cleanup: %s\n", error.what());
            }
            receiver.abort(drained, reason);
            if (drained && !receiver.export_pending()) {
                try {
                    for (std::size_t i = 0; i < options.queue_depth; ++i) events[i].close_export();
                } catch (const std::exception& error) {
                    std::fprintf(stderr, "consumer cleanup: %s\n", error.what());
                }
            }
            return;
        }
        if (!borrowed) {
            try {
                unmap();
            } catch (...) {
            }
        }
        receiver.abort(data == nullptr, reason);
    }

    bool has_event_state() const {
        for (const auto& event : events) {
            if (event.stream || event.imported || event.owned) return true;
        }
        return false;
    }

    void drain_events() {
        // Both slot event pairs share the endpoint's one fixed stream.
        events[0].drain();
    }

    template<class Operation>
    auto run(Operation operation) {
        try {
            return operation();
        } catch (const std::exception& e) {
            abort(e.what());
            throw;
        }
    }

    int device;
    Options options;
    Receiver receiver;
    void* data = nullptr;
    bool borrowed = false;
    std::array<IpcEvents, max_queue_depth> events{};
    std::size_t slot_stride = 0;
    std::size_t borrowed_slot = 0;
    bool needs_setup = true;
    bool aborted = false;
    bool closed = false;
};

Consumer::Consumer(const std::string& socket_path, int device_id, Options options)
    : impl_(nullptr) {
    validate_options(options);
    impl_ = std::make_unique<Impl>(socket_path, device_id, options);
    if (!impl_->event_mode()) {
        impl_->run([&] { impl_->open(); });
    }
}

Consumer::~Consumer() noexcept = default;

std::optional<Message> Consumer::receive() {
    if (impl_->event_mode()) {
        throw std::logic_error("event IPC requires receive(stream)");
    }
    return receive(nullptr);
}

std::optional<Message> Consumer::receive(cudaStream_t stream) {
    if (impl_->borrowed) {
        throw std::logic_error("release the current message before receiving another");
    }
    if (impl_->event_mode()) for (std::size_t i = 0; i < impl_->options.queue_depth; ++i)
        impl_->events[i].check_stream(stream);
    return impl_->run([&]() -> std::optional<Message> {
        if (impl_->event_mode() && std::exchange(impl_->needs_setup, false)) {
            impl_->open();
        }
        const auto ready = impl_->receiver.receive();
        if (!ready) {
            return std::nullopt;
        }
        if (impl_->event_mode()) {
            check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
            const auto slot = static_cast<std::size_t>(ready->slot);
            impl_->events[slot].bind(stream);
            wait_event(stream, impl_->events[slot].imported);
            impl_->borrowed_slot = slot;
        }
        impl_->borrowed = true;
        auto* slot_data = static_cast<std::uint8_t*>(impl_->data) + ready->slot * impl_->slot_stride;
        return Message{slot_data, ready->bytes, ready->sequence};
    });
}

void Consumer::release(cudaStream_t stream) {
    impl_->receiver.check_release();
    if (impl_->event_mode()) for (std::size_t i = 0; i < impl_->options.queue_depth; ++i)
        impl_->events[i].check_stream(stream);
    impl_->run([&] {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        if (impl_->event_mode()) {
            impl_->events[impl_->borrowed_slot].bind(stream);
            record_event(impl_->events[impl_->borrowed_slot].owned, stream);
        } else {
            check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(release)");
        }
        impl_->borrowed = false;
        impl_->receiver.release();
    });
}

void Consumer::close() {
    impl_->receiver.check_close();
    impl_->run([&] {
        if (impl_->event_mode() && !impl_->closed) {
            check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
            impl_->drain_events();
            for (std::size_t i = 0; i < impl_->options.queue_depth; ++i)
                impl_->events[i].close_import();
            impl_->unmap();
            for (std::size_t i = 0; i < impl_->options.queue_depth; ++i)
                impl_->events[i].close_export();
            impl_->receiver.close();
            impl_->closed = true;
            return;
        }
        impl_->unmap();
        impl_->receiver.close();
    });
}

bool Consumer::export_pending() const noexcept {
    return impl_->receiver.export_pending();
}

} // namespace gpulink
