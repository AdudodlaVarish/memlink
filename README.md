# GpuLink

A single-buffer CUDA IPC channel for two trusted, same-user processes on one Linux host and GPU. The producer writes into a reusable allocation, and the consumer reads it directly in a CUDA kernel. The Unix socket carries control messages and the allocation handle.

## Quick start

Target 64-bit native Linux with matching CUDA environments and legacy IPC support. Build with CMake 3.18+ and a CUDA-compatible C++17 compiler. The launcher and benchmark use Python 3.10+.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
python3 bench/run_pair.py
```

The launcher starts both workers and cleans up their private socket directory. The build targets the RTX 4060. Pass `--staged` to the launcher to run the pinned host-memory baseline.

## API

Include [gpulink.hpp](include/gpulink.hpp) and link `gpulink`. See the [producer](examples/producer.cu) and [consumer](examples/consumer.cu) for working examples.

- The producer calls `acquire()`, writes into the buffer, then calls `publish(bytes, stream)`. The slot becomes available again after the consumer releases it.
- The consumer calls `receive()`, reads the borrowed view, then calls `release(stream)`. The supplied streams must cover all accesses to the buffer.
- Both endpoints call `close()` explicitly. The consumer closes its mapping before the producer frees its allocation. On failure, if `export_pending()` is true, keep the exporter alive until the importer has stopped and been reaped.

The default capacity limit is 256 MiB. Each endpoint is single-threaded, and a failed session requires a fresh pair.

## Tests and benchmark

```sh
# CPU-only tests
cmake -S . -B build-cpu -DGPULINK_WITH_CUDA=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure

# CUDA tests and benchmark
python3 tests/gpu_integration.py
python3 tests/gpu_integration.py --staged
python3 bench/benchmark.py --output build/benchmark.json
```

The RTX 4060 under WSL2 passed the staged tests. CUDA rejected IPC imports on that setup, so native Linux IPC validation and the performance comparison remain open. [Results and raw measurements](bench/results/README.md)
