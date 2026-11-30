#include "gpulink.hpp"

#include "cuda_check.hpp"
#include "protocol.hpp"
#include "ptrace_peer.hpp"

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
        const bool pending = sender && sender->export_pending();
        if (sender) {
            sender->abort("producer left before orderly close");
        }
        // A lost socket gives no information about the importer's mapping.
        if (data != nullptr && !pending && cudaSetDevice(device) == cudaSuccess) {
            cudaFree(data);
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
            if (sender) {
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
    impl_->sender.emplace(std::move(socket), timeout);
    impl_->run([&](auto& sender) {
        std::optional<PtracePeer> permission;
        if (impl_->options.allow_peer_ptrace) {
            permission.emplace(peer_pid);
        }
        sender.open(impl_->offer, true);
        if (permission) {
            permission->revoke();
        }
    });
}

Buffer Producer::acquire() {
    impl_->run([](auto& sender) { sender.acquire(); });
    return {impl_->data, impl_->offer.capacity};
}

void Producer::publish(std::size_t bytes, cudaStream_t stream) {
    impl_->channel().check_publish(bytes);
    impl_->run([&](auto& sender) {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(publish)");
        sender.publish(bytes);
    });
}

void Producer::wait() {
    impl_->run([](auto& sender) { sender.wait(); });
}

void Producer::close() {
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
        : device(device), receiver(connect(path, options.timeout), options.timeout) {}

    ~Impl() { abort("consumer left before orderly close"); }

    static Socket connect(const std::string& path, Timeout timeout) {
        check_timeout(timeout);
        return Socket::connect(path, Clock::now() + timeout);
    }

    void unmap() {
        if (data != nullptr) {
            check_cuda(cudaSetDevice(device), "cudaSetDevice");
            check_cuda(cudaIpcCloseMemHandle(data), "cudaIpcCloseMemHandle");
            data = nullptr;
        }
    }

    void abort(const char* reason) noexcept {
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
    Receiver receiver;
    void* data = nullptr;
    bool borrowed = false;
};

Consumer::Consumer(const std::string& socket_path, int device_id, Options options)
    : impl_(std::make_unique<Impl>(socket_path, device_id, options)) {
    impl_->run([&] {
        const auto offer = impl_->receiver.offer(true, options.max_capacity_bytes);
        if (offer.uuid != device_uuid(device_id)) {
            throw std::runtime_error("consumer device UUID differs from producer device UUID");
        }
        cudaIpcMemHandle_t handle{};
        std::memcpy(&handle, offer.handle.data(), sizeof(handle));
        void* mapped = nullptr;
        check_cuda(cudaIpcOpenMemHandle(&mapped, handle, cudaIpcMemLazyEnablePeerAccess),
                   "cudaIpcOpenMemHandle");
        impl_->data = mapped;
        impl_->receiver.opened();
    });
}

Consumer::~Consumer() noexcept = default;

std::optional<Message> Consumer::receive() {
    if (impl_->borrowed) {
        throw std::logic_error("release the current message before receiving another");
    }
    return impl_->run([&]() -> std::optional<Message> {
        const auto ready = impl_->receiver.receive();
        if (!ready) {
            return std::nullopt;
        }
        impl_->borrowed = true;
        return Message{impl_->data, ready->bytes, ready->sequence};
    });
}

void Consumer::release(cudaStream_t stream) {
    impl_->receiver.check_release();
    impl_->run([&] {
        check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(release)");
        impl_->borrowed = false;
        impl_->receiver.release();
    });
}

void Consumer::close() {
    impl_->receiver.check_close();
    impl_->run([&] {
        impl_->unmap();
        impl_->receiver.close();
    });
}

} // namespace gpulink
