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

constexpr std::size_t alignment = 2 * 1024 * 1024;
static_assert(sizeof(cudaIpcMemHandle_t) == Handle{}.size());

std::size_t ipc_size(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::overflow_error("CUDA IPC allocation size overflows after rounding");
    }
    return (bytes + alignment - 1) / alignment * alignment;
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
        if (data == nullptr && events.owned == nullptr) {
            return;
        }
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        events.close_export();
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
            if (events.stream || events.imported) {
                check_cuda(cudaSetDevice(device), "cudaSetDevice");
                events.drain();
                events.close_import();
            }
        } catch (const std::exception& error) {
            cleanup_safe = false;
            std::fprintf(stderr, "producer cleanup: %s\n", error.what());
        }
        sender->abort(reason, cleanup_safe);
    }

    void complete_done() {
        if (done_pending) {
            check_cuda(cudaSetDevice(device), "cudaSetDevice");
            complete_event(events.imported);
            done_pending = false;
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
    IpcEvents events;
    bool done_pending = false;
    bool cleanup_safe = true;
    bool aborted = false;
    bool closed = false;
};

Producer::Producer(const std::string& socket_path, std::size_t capacity_bytes, int device_id,
                   Options options)
    : impl_(std::make_unique<Impl>(device_id, capacity_bytes, options)) {
    check_timeout(options.timeout);
    check_capacity(capacity_bytes, options.max_capacity_bytes);
    const auto bytes = ipc_size(capacity_bytes);
    impl_->offer.uuid = device_uuid(device_id);
    check_cuda(cudaMalloc(&impl_->data, bytes), "cudaMalloc(export)");
    cudaIpcMemHandle_t handle{};
    check_cuda(cudaIpcGetMemHandle(&handle, impl_->data), "cudaIpcGetMemHandle");
    std::memcpy(impl_->offer.handle.data(), &handle, sizeof(handle));
    if (impl_->event_mode()) {
        impl_->offer.ready_event = impl_->events.create();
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
    impl_->sender.emplace(std::move(socket), timeout, impl_->event_mode());
    impl_->run([&](auto& sender) {
        std::optional<PtracePeer> permission;
        if (impl_->options.allow_peer_ptrace) {
            permission.emplace(peer_pid);
        }
        const auto done = sender.open(impl_->offer, true);
        if (permission) {
            permission->revoke();
        }
        if (impl_->event_mode()) {
            check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
            impl_->events.open(done);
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
    if (impl_->event_mode()) {
        impl_->events.check_stream(stream);
    }
    impl_->run([&](auto& sender) {
        sender.acquire();
        if (impl_->event_mode()) {
            check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
            impl_->events.bind(stream);
            if (impl_->done_pending) {
                wait_event(stream, impl_->events.imported);
            }
        }
    });
    return {impl_->data, impl_->offer.capacity};
}

void Producer::publish(std::size_t bytes, cudaStream_t stream) {
    impl_->channel().check_publish(bytes);
    if (impl_->event_mode()) {
        impl_->events.check_stream(stream);
    }
    impl_->run([&](auto& sender) {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        if (impl_->event_mode()) {
            impl_->events.bind(stream);
            record_event(impl_->events.owned, stream);
            impl_->done_pending = true;
        } else {
            check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(publish)");
        }
        sender.publish(bytes);
    });
}

void Producer::wait() {
    impl_->run([&](auto& sender) {
        sender.wait();
        impl_->complete_done();
    });
}

void Producer::close() {
    if (impl_->event_mode()) {
        if (!impl_->closed) {
            impl_->run([&](auto& sender) {
                sender.wait();
                impl_->complete_done();
                check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
                impl_->events.drain();
                impl_->events.close_import();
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
          receiver(connect(path, options.timeout), options.timeout, event_mode()) {}

    ~Impl() { abort("consumer left before orderly close"); }

    static Socket connect(const std::string& path, Timeout timeout) {
        check_timeout(timeout);
        return Socket::connect(path, Clock::now() + timeout);
    }

    bool event_mode() const { return options.sync_mode == SyncMode::IpcEvents; }

    void open() {
        const auto offer = receiver.offer(true, options.max_capacity_bytes);
        if (offer.uuid != device_uuid(device)) {
            throw std::runtime_error("consumer device UUID differs from producer device UUID");
        }
        cudaIpcMemHandle_t handle{};
        std::memcpy(&handle, offer.handle.data(), sizeof(handle));
        void* mapped = nullptr;
        check_cuda(cudaIpcOpenMemHandle(&mapped, handle, cudaIpcMemLazyEnablePeerAccess),
                   "cudaIpcOpenMemHandle");
        data = mapped;
        if (event_mode()) {
            events.open(offer.ready_event);
            receiver.opened(events.create());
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
                if (data || events.owned || events.imported || events.stream) {
                    check_cuda(cudaSetDevice(device), "cudaSetDevice");
                    events.drain();
                    events.close_import();
                    unmap();
                }
                drained = true;
            } catch (const std::exception& error) {
                std::fprintf(stderr, "consumer cleanup: %s\n", error.what());
            }
            receiver.abort(drained, reason);
            if (drained && !receiver.export_pending()) {
                try {
                    events.close_export();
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
    IpcEvents events;
    bool needs_setup = true;
    bool aborted = false;
    bool closed = false;
};

Consumer::Consumer(const std::string& socket_path, int device_id, Options options)
    : impl_(std::make_unique<Impl>(socket_path, device_id, options)) {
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
    if (impl_->event_mode()) {
        impl_->events.check_stream(stream);
    }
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
            impl_->events.bind(stream);
            wait_event(stream, impl_->events.imported);
        }
        impl_->borrowed = true;
        return Message{impl_->data, ready->bytes, ready->sequence};
    });
}

void Consumer::release(cudaStream_t stream) {
    impl_->receiver.check_release();
    if (impl_->event_mode()) {
        impl_->events.check_stream(stream);
    }
    impl_->run([&] {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        if (impl_->event_mode()) {
            impl_->events.bind(stream);
            record_event(impl_->events.owned, stream);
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
            impl_->events.drain();
            impl_->events.close_import();
            impl_->unmap();
            impl_->events.close_export();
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
