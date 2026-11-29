#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

void check(cudaError_t status, const char* api) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(api) + ": " + cudaGetErrorName(status) +
                                 " (" + cudaGetErrorString(status) + ")");
    }
}

constexpr std::size_t sizes[] = {1, 3, 4096, 4099, 64 << 10, 1 << 20, (16 << 20) + 1};
constexpr std::size_t capacity = sizes[6];
constexpr unsigned iterations = 10000;
constexpr unsigned threads = 256;

__device__ unsigned char pattern(std::size_t offset, unsigned sequence) {
    return static_cast<unsigned char>((offset ^ (offset >> 8) ^ (offset >> 16)) +
                                      sequence * 29 + (sequence >> 8));
}

__global__ void write(unsigned char* data, std::size_t bytes, unsigned sequence) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes;
         i += gridDim.x * blockDim.x) {
        data[i] = pattern(i, sequence);
    }
}

__global__ void verify(const unsigned char* data, std::size_t bytes, unsigned sequence,
                       unsigned* mismatch) {
    bool bad = false;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes;
         i += gridDim.x * blockDim.x) {
        bad |= data[i] != pattern(i, sequence);
    }
    if (bad) {
        atomicCAS(mismatch, 0u, sequence);
    }
}

unsigned blocks(std::size_t bytes) {
    return std::min<std::size_t>(1024, (bytes + threads - 1) / threads);
}

std::size_t payload(unsigned sequence) {
    return sizes[(sequence - 1) % (sizeof(sizes) / sizeof(sizes[0]))];
}

unsigned mismatch_at(const unsigned* mismatch) {
    unsigned result = 0;
    check(cudaMemcpy(&result, mismatch, sizeof(result), cudaMemcpyDeviceToHost), "cudaMemcpy(mismatch)");
    return result;
}

void local() {
    unsigned char* data = nullptr;
    unsigned* mismatch = nullptr;
    cudaStream_t writer, reader;
    cudaEvent_t ready, done;
    check(cudaMalloc(&data, capacity), "cudaMalloc(payload)");
    check(cudaMalloc(&mismatch, sizeof(*mismatch)), "cudaMalloc(mismatch)");
    check(cudaStreamCreateWithFlags(&writer, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(writer)");
    check(cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(reader)");
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "cudaEventCreateWithFlags(ready)");
    check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "cudaEventCreateWithFlags(done)");

    check(cudaMemsetAsync(mismatch, 0, sizeof(*mismatch), reader), "cudaMemsetAsync(mismatch)");
    for (unsigned sequence = 1; sequence <= iterations; ++sequence) {
        const auto bytes = payload(sequence);
        write<<<blocks(bytes), threads, 0, writer>>>(data, bytes, sequence);
        check(cudaGetLastError(), "write kernel launch");
        check(cudaEventRecord(ready, writer), "cudaEventRecord(ready)");
        check(cudaStreamWaitEvent(reader, ready, 0), "cudaStreamWaitEvent(ready)");
        verify<<<blocks(bytes), threads, 0, reader>>>(data, bytes, sequence, mismatch);
        check(cudaGetLastError(), "verify kernel launch");
        check(cudaEventRecord(done, reader), "cudaEventRecord(done)");
        check(cudaStreamWaitEvent(writer, done, 0), "cudaStreamWaitEvent(done)");
    }
    check(cudaStreamSynchronize(writer), "cudaStreamSynchronize(final done wait)");
    const auto first = mismatch_at(mismatch);
    if (first != 0) {
        throw std::runtime_error("payload mismatch at sequence " + std::to_string(first));
    }
    std::printf("PASS %u two-stream handoffs, %zu to %zu bytes\n", iterations, sizes[0], capacity);

    // Hold the write back so reading without a ready wait deterministically sees the sentinel.
    check(cudaMemsetAsync(data, 0, 1, reader), "cudaMemsetAsync(sentinel)");
    verify<<<1, 1, 0, reader>>>(data, 1, 1, mismatch);
    check(cudaGetLastError(), "verify kernel launch (negative control)");
    check(cudaStreamSynchronize(reader), "cudaStreamSynchronize(early read)");
    write<<<1, 1, 0, writer>>>(data, 1, 1);
    check(cudaGetLastError(), "write kernel launch (negative control)");
    check(cudaStreamSynchronize(writer), "cudaStreamSynchronize(late write)");
    if (mismatch_at(mismatch) != 1) {
        throw std::runtime_error("missing wait did not trigger the negative control");
    }
    std::puts("PASS negative control caught a read before the write");

    check(cudaEventDestroy(done), "cudaEventDestroy(done)");
    check(cudaEventDestroy(ready), "cudaEventDestroy(ready)");
    check(cudaStreamDestroy(reader), "cudaStreamDestroy(reader)");
    check(cudaStreamDestroy(writer), "cudaStreamDestroy(writer)");
    check(cudaFree(mismatch), "cudaFree(mismatch)");
    check(cudaFree(data), "cudaFree(payload)");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2) {
            throw std::invalid_argument("usage: cuda_event_probe [device]");
        }
        check(cudaSetDevice(argc == 2 ? std::stoi(argv[1]) : 0), "cudaSetDevice");
        local();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
