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
    void enqueue(const gpulink::Message& message, cudaStream_t stream) {
        check_cuda(cudaMemsetAsync(device_.data, 0, sizeof(unsigned), stream), "cudaMemsetAsync");
        verify<<<blocks(message.bytes), threads, 0, stream>>>(
            message.data, message.bytes, message.sequence, static_cast<unsigned*>(device_.data));
        check_cuda(cudaGetLastError(), "verify kernel launch");
        check_cuda(cudaMemcpyAsync(host_.data, device_.data, sizeof(unsigned),
                                   cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(mismatch)");
    }

    void check(std::uint64_t sequence) const {
        if (*static_cast<const unsigned*>(host_.data) != 0) {
            throw std::runtime_error("payload mismatch at sequence " + std::to_string(sequence));
        }
    }

private:
    Allocation<Device> device_{sizeof(unsigned)};
    Allocation<Pinned> host_{sizeof(unsigned)};
};

template<class Channel>
void receive_messages(Channel& channel, const Args& args, cudaStream_t stream, Verifier& verifier) {
    std::uint64_t count = 0;
    while (const auto message = channel.receive()) {
        if (args.delay_ms != 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(args.delay_ms));
        }
        verifier.enqueue(*message, stream);
        channel.release(stream);
        verifier.check(message->sequence);
        ++count;
    }
    channel.close();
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
        gpulink::Consumer consumer(args.socket, args.device, args.options);
        receive_messages(consumer, args, stream, verifier);
    } catch (const std::exception& error) {
        std::cerr << "consumer: " << error.what() << '\n';
        return 1;
    }
}
