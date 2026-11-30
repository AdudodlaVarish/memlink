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

template<class Channel>
void send_messages(Channel& channel, const Args& args, cudaStream_t stream, Clock::time_point setup,
                   std::int64_t stream_init_ns, std::int64_t resource_setup_ns) {
    const bool samples_needed = args.timings && !args.streaming;
    const bool wait_each = args.timings ? !args.streaming : !args.events();
    std::vector<std::int64_t> samples;
    if (samples_needed) {
        samples.reserve(args.count);
    }
    const auto accept_start = Clock::now();
    channel.accept();
    const auto handshake_ns = nanoseconds(Clock::now() - accept_start);
    const auto setup_cost = nanoseconds(Clock::now() - setup);
    const auto submit = [&](unsigned sequence) {
        auto buffer = channel.acquire(stream);
        fill<<<blocks(args.bytes), threads, 0, stream>>>(buffer.data, args.bytes, sequence);
        check_cuda(cudaGetLastError(), "fill kernel launch");
        channel.publish(args.bytes, stream);
        if (wait_each) {
            channel.wait();
        }
    };
    for (unsigned i = 1; i <= args.warmup; ++i) {
        submit(i);
    }
    if (args.warmup != 0) {
        channel.wait();
    }
    const auto measured_cpu = args.timings ? cpu_snapshot() : CpuSnapshot{};
    const auto measured_start = Clock::now();
    for (unsigned i = 1; i <= args.count; ++i) {
        if (samples_needed) {
            const auto start = Clock::now();
            submit(args.warmup + i);
            samples.push_back(nanoseconds(Clock::now() - start));
        } else {
            submit(args.warmup + i);
        }
    }
    const auto submitted = Clock::now();
    const auto completion_cpu = args.timings ? cpu_snapshot() : CpuSnapshot{};
    if (args.timings) report_cpu_window("producer_submission", measured_cpu);
    channel.wait();
    const auto completed = Clock::now();
    if (args.timings) report_cpu_window("producer_completion_drain", completion_cpu);
    channel.close();
    if (args.timings) {
        std::cout << "setup_ns " << setup_cost << "\nproducer_stream_init_ns " << stream_init_ns
                  << "\nproducer_resource_setup_ns " << resource_setup_ns
                  << "\nhandshake_ns " << handshake_ns << "\ncompletion_ns "
                  << nanoseconds(completed - measured_start) << "\nsubmission_ns "
                  << nanoseconds(submitted - measured_start) << "\nshutdown_ns "
                  << nanoseconds(Clock::now() - completed) << '\n';
        for (const auto sample : samples) {
            std::cout << "sample_ns " << sample << '\n';
        }
    }
    std::cout << "sent " << args.count + args.warmup << " messages\n";
}

void report_pipeline(const gpulink::Producer& producer) {
    const auto metrics = producer.metrics();
    std::cout << "queue_depth " << metrics.queue_depth
              << "\nlogical_capacity_bytes " << metrics.logical_capacity_bytes
              << "\nslot_stride_bytes " << metrics.slot_stride_bytes
              << "\nallocation_bytes " << metrics.allocation_bytes
              << "\nevent_count " << metrics.event_count
              << "\nacquire_ack_waits " << metrics.acquire_ack_waits
              << "\nacquire_ack_wait_ns " << metrics.acquire_ack_wait_ns
              << "\nacquire_ack_wait_max_ns " << metrics.acquire_ack_wait_max_ns
              << "\nfull_queue_acquires " << metrics.full_queue_acquires
              << "\nmax_unacknowledged " << metrics.max_unacknowledged << '\n';
}

bool produce(const Args& args, Clock::time_point start) {
    const auto stream_start = Clock::now();
    Stream stream(args.device);
    const auto stream_init_ns = nanoseconds(Clock::now() - stream_start);
    const auto resource_start = Clock::now();
    if (args.staged) {
        StagedProducer producer(args);
        send_messages(producer, args, stream, start, stream_init_ns,
                      nanoseconds(Clock::now() - resource_start));
        return true;
    }
    std::optional<gpulink::Producer> producer(std::in_place, args.socket, args.capacity,
                                              args.device, args.options);
    try {
        send_messages(*producer, args, stream, start, stream_init_ns,
                      nanoseconds(Clock::now() - resource_start));
        if (args.timings && args.events()) report_pipeline(*producer);
        return true;
    } catch (const std::exception& error) {
        if (!producer->export_pending()) {
            throw;
        }
        std::cerr << "producer: " << error.what() << '\n';
        if (args.events()) {
            producer.reset();
        }
        hold_export(args.supervisor_fd, "consumer");
        return false;
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto start = demo::Clock::now();
        const auto args = demo::parse(argc, argv, true);
        if (!produce(args, start)) {
            return 1;
        }
        if (args.timings) {
            demo::report_usage(start);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "producer: " << error.what() << '\n';
        return 1;
    }
}
