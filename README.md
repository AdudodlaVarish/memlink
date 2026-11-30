# Memlink

A single-buffer CUDA IPC channel for two trusted, same-user processes on one Linux host and GPU. The producer writes into a reusable allocation, and the consumer reads it directly in a CUDA kernel. The Unix socket carries control messages and the allocation handle.

## Quick start

Target 64-bit native Linux with matching CUDA environments and legacy IPC support. Build with CMake 3.18+ and a CUDA-compatible C++17 compiler. The launcher and benchmark use Python 3.10+.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
python3 bench/run_pair.py
```

The launcher starts both workers and cleans up their private socket directory. The build targets the RTX 4060. Pass `--staged` to the launcher to run the pinned host-memory baseline.

On the tested WSL2 setup, the CUDA driver uses `pidfd_getfd` during memory import. Linux Yama can deny that call for separately launched processes, and CUDA reports `cudaErrorInvalidResourceHandle`. For a trusted pair, opt in to a temporary permission during setup.

```sh
python3 bench/run_pair.py --allow-peer-ptrace
```

The producer grants the connected consumer and its descendants ptrace access to the producer process until the import handshake completes or fails. This is a process-wide permission to inspect or modify producer memory while setup runs. Use it only with a trusted consumer, one opt-in handshake at a time, and without another existing `PR_SET_PTRACER` exception. The option defaults to off and requires no system-wide policy change. [Run results and diagnosis](bench/results/cuda-ipc-events.md)

## API

Include [gpulink.hpp](include/gpulink.hpp) and link `gpulink`. See the [producer](examples/producer.cu) and [consumer](examples/consumer.cu) for working examples.

- The producer calls `acquire()`, writes into the buffer, then calls `publish(bytes, stream)`. The slot becomes available again after the consumer releases it.
- The consumer calls `receive()`, reads the borrowed view, then calls `release(stream)`. The supplied streams must cover all accesses to the buffer.
- Both endpoints call `close()` explicitly. The consumer closes its mapping before the producer frees its allocation. On failure, if `export_pending()` is true, keep the exporter alive until the importer has stopped and been reaped.
- To enable the WSL2 workaround for a trusted consumer, set `Options::allow_peer_ptrace` on the producer.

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

The RTX 4060 under WSL2 passed the staged tests and passed synchronous IPC with `--allow-peer-ptrace`. The GPU integration suite and benchmark accept the same option. Native Linux IPC validation and the asynchronous performance comparison remain open. [Results and raw measurements](bench/results/README.md)

### CUDA IPC event experiment

The standalone probe exercises repeated event reuse before the event protocol is added to `gpulink`. Use a build with `BUILD_TESTING=ON`. Run the same-process test first, then the two-process test on a native Linux GPU allocation. Set `CMAKE_CUDA_ARCHITECTURES=80` for an A100 build.

```sh
cmake --build build --target cuda_event_probe
timeout 30s build/cuda_event_probe
python3 tests/cuda_ipc_probe.py --mode combined --count 0
python3 tests/cuda_ipc_probe.py
```

The Python driver reports memory-only, events-only and combined IPC results separately, with both workers' diagnostics and a wall-clock deadline for each pair. The combined run checks every payload and is the prerequisite for integrating asynchronous synchronization. [Experiment notes and results](bench/results/cuda-ipc-events.md)

On WSL2, the standalone combined probe also passed with `python3 tests/cuda_ipc_probe.py --mode combined --allow-peer-ptrace`.
