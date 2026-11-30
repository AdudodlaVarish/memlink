#include "staged.cuh"

#include <iostream>
#include <thread>

namespace {
using namespace demo;

__global__ void verify(const void* data, std::size_t bytes, std::uint64_t sequence,
                       unsigned* mismatch) {
    const std::size_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = gridDim.x * blockDim.x;
    const auto* words = static_cast<const std::uint32_t*>(data);
    bool bad = false;
    for (auto i = thread; i < bytes / 4; i += stride) {
        bad |= words[i] != pattern(i, sequence);
    }
    if (thread == 0) {
        const auto* actual = static_cast<const unsigned char*>(data);
        const auto tail = pattern(bytes / 4, sequence);
        for (std::size_t i = 0; i < bytes % 4; ++i) {
            bad |= actual[bytes / 4 * 4 + i] != static_cast<unsigned char>(tail >> (8 * i));
        }
    }
    if (bad) {
        atomicExch(mismatch, 1u);
    }
}

class Verifier {
public:
    void reset(cudaStream_t stream) {
        check_cuda(cudaMemsetAsync(device_.data, 0, sizeof(unsigned), stream), "cudaMemsetAsync(mismatch)");
    }

    void enqueue(const gpulink::Message& message, cudaStream_t stream) {
        verify<<<blocks(message.bytes), threads, 0, stream>>>(
            message.data, message.bytes, message.sequence, static_cast<unsigned*>(device_.data));
        check_cuda(cudaGetLastError(), "verify kernel launch");
    }

    void copy(cudaStream_t stream) {
        check_cuda(cudaMemcpyAsync(host_.data, device_.data, sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(mismatch)");
    }

    void check(std::uint64_t sequence) const {
        if (*static_cast<const unsigned*>(host_.data) != 0) {
            throw std::runtime_error(sequence == 0 ? "payload mismatch in event IPC run" :
                                     "payload mismatch at sequence " + std::to_string(sequence));
        }
    }

private:
    Allocation<Device> device_{sizeof(unsigned)};
    Allocation<Pinned> host_{sizeof(unsigned)};
};

template<class Channel>
void receive_messages(Channel& channel, const Args& args, cudaStream_t stream, Verifier& verifier) {
    std::uint64_t count = 0;
    if (args.events()) {
        verifier.reset(stream);
    }
    while (const auto message = channel.receive(stream)) {
        if (args.delay_ms != 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(args.delay_ms));
        }
        if (!args.events()) {
            verifier.reset(stream);
        }
        verifier.enqueue(*message, stream);
        if (!args.events()) {
            verifier.copy(stream);
        }
        channel.release(stream);
        if (!args.events()) {
            verifier.check(message->sequence);
        }
        ++count;
    }
    channel.close();
    if (args.events()) {
        verifier.copy(stream);
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(verification)");
        verifier.check(0);
    }
    std::cout << "verified " << count << " messages\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = demo::parse(argc, argv, false);
        demo::Stream stream(args.device);
        Verifier verifier;
        if (args.staged) {
            demo::StagedConsumer consumer(args, stream);
            receive_messages(consumer, args, stream, verifier);
            return 0;
        }
        std::optional<gpulink::Consumer> consumer(std::in_place, args.socket, args.device, args.options);
        try {
            receive_messages(*consumer, args, stream, verifier);
        } catch (const std::exception& error) {
            if (!consumer->export_pending()) {
                throw;
            }
            std::cerr << "consumer: " << error.what() << '\n';
            consumer.reset();
            hold_export(args.supervisor_fd, "producer");
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "consumer: " << error.what() << '\n';
        return 1;
    }
}
