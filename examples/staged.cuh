#pragma once

#include "common.cuh"
#include "protocol.hpp"

#include <utility>

namespace demo {
namespace wire = gpulink::detail;

inline wire::Offer staged_offer(const Args& args) {
    wire::check_timeout(args.options.timeout);
    wire::check_capacity(args.capacity, args.options.max_capacity_bytes);
    return {args.capacity, wire::device_uuid(args.device)};
}

class StagedProducer {
public:
    explicit StagedProducer(const Args& args)
        : offer_(staged_offer(args)), timeout_(args.options.timeout), device_(offer_.capacity),
          host_(offer_.capacity), listener_(args.socket) {}

    void accept() {
        sender_.emplace(listener_.accept(Clock::now() + timeout_), timeout_);
        sender_->open(offer_, false);
    }

    gpulink::Buffer acquire(cudaStream_t = nullptr) {
        sender_->acquire();
        return {device_.data, offer_.capacity};
    }

    void publish(std::size_t bytes, cudaStream_t stream) {
        sender_->check_publish(bytes);
        check_cuda(cudaMemcpyAsync(host_.data, device_.data, bytes, cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync(payload D2H)");
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(staged publish)");
        sender_->publish(bytes, host_.data);
    }

    void wait() { sender_->wait(); }

    void close() {
        sender_->close();
        listener_.reset();
    }

private:
    wire::Offer offer_;
    wire::Timeout timeout_;
    Allocation<Device> device_;
    Allocation<Pinned> host_;
    wire::Listener listener_;
    std::optional<wire::Sender> sender_;
};

class StagedConsumer {
public:
    StagedConsumer(const Args& args, cudaStream_t stream)
        : stream_(stream), receiver_(connect(args), args.options.timeout) {
        try {
            const auto offer = receiver_.offer(false, args.options.max_capacity_bytes);
            if (offer.uuid != wire::device_uuid(args.device)) {
                throw std::runtime_error("consumer device UUID differs from producer device UUID");
            }
            device_.emplace(offer.capacity);
            host_.emplace(offer.capacity);
            receiver_.opened();
        } catch (const std::exception& error) {
            receiver_.abort(true, error.what());
            throw;
        }
    }

    std::optional<gpulink::Message> receive(cudaStream_t = nullptr) {
        const auto message = receiver_.receive(host_->data);
        if (!message) {
            return std::nullopt;
        }
        check_cuda(cudaMemcpyAsync(device_->data, host_->data, message->bytes, cudaMemcpyHostToDevice,
                                   stream_), "cudaMemcpyAsync(payload H2D)");
        return gpulink::Message{device_->data, message->bytes, message->sequence};
    }

    void release(cudaStream_t stream) {
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(staged release)");
        receiver_.release();
    }

    void close() { receiver_.close(); }

private:
    static wire::Socket connect(const Args& args) {
        wire::check_timeout(args.options.timeout);
        return wire::Socket::connect(args.socket, Clock::now() + args.options.timeout);
    }

    cudaStream_t stream_;
    wire::Receiver receiver_;
    std::optional<Allocation<Device>> device_;
    std::optional<Allocation<Pinned>> host_;
};

} // namespace demo
