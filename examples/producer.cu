#include "staged.cuh"

#include <iostream>
#include <vector>

namespace {
using namespace demo;

__global__ void fill(void* data, std::size_t bytes, std::uint64_t sequence) {
    const std::size_t thread = blockIdx.x * blockDim.x + threadIdx.x;
    const std::size_t stride = gridDim.x * blockDim.x;
    auto* words = static_cast<std::uint32_t*>(data);
    for (auto i = thread; i < bytes / 4; i += stride) {
        words[i] = pattern(i, sequence);
    }
    if (thread == 0) {
        auto* actual = static_cast<unsigned char*>(data);
        const auto tail = pattern(bytes / 4, sequence);
        for (std::size_t i = 0; i < bytes % 4; ++i) {
            actual[bytes / 4 * 4 + i] = static_cast<unsigned char>(tail >> (8 * i));
        }
    }
}

std::int64_t nanoseconds(Clock::duration duration) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
}

template<class Channel>
void send_messages(Channel& channel, const Args& args, cudaStream_t stream, Clock::time_point setup) {
    std::vector<std::int64_t> samples;
    if (args.timings) {
        samples.reserve(args.count);
    }
    channel.accept();
    const auto setup_cost = nanoseconds(Clock::now() - setup);
    auto measured_start = Clock::now();
    auto completed = measured_start;
    for (unsigned i = 0; i < args.count + args.warmup; ++i) {
        auto buffer = channel.acquire(stream);
        const auto start = Clock::now();
        if (i == args.warmup) {
            measured_start = start;
        }
        fill<<<blocks(args.bytes), threads, 0, stream>>>(buffer.data, args.bytes, i + 1);
        check_cuda(cudaGetLastError(), "fill kernel launch");
        channel.publish(args.bytes, stream);
        if (!args.events() || args.timings || i + 1 == args.warmup) {
            channel.wait();
        }
        completed = Clock::now();
        if (args.timings && i >= args.warmup) {
            samples.push_back(nanoseconds(completed - start));
        }
    }
    channel.close();
    if (args.timings) {
        std::cout << "setup_ns " << setup_cost << "\nelapsed_ns "
                  << nanoseconds(completed - measured_start) << '\n';
        for (const auto sample : samples) {
            std::cout << "sample_ns " << sample << '\n';
        }
    }
    std::cout << "sent " << args.count + args.warmup << " messages\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = demo::parse(argc, argv, true);
        const auto start = demo::Clock::now();
        demo::Stream stream(args.device);
        if (args.staged) {
            demo::StagedProducer producer(args);
            send_messages(producer, args, stream, start);
            return 0;
        }
        std::optional<gpulink::Producer> producer(std::in_place, args.socket, args.capacity,
                                                  args.device, args.options);
        try {
            send_messages(*producer, args, stream, start);
        } catch (const std::exception& error) {
            if (!producer->export_pending()) {
                throw;
            }
            std::cerr << "producer: " << error.what() << '\n';
            if (args.events()) {
                producer.reset();
            }
            hold_export(args.supervisor_fd, "consumer");
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "producer: " << error.what() << '\n';
        return 1;
    }
}
