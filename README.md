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

On WSL2, use the opt-in below if the CUDA memory import fails with `cudaErrorInvalidResourceHandle` and the consumer is trusted.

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

## Experimental CUDA IPC events

Select `gpulink::SyncMode::IpcEvents` in `Options::sync_mode` at both endpoints, or run `python3 bench/run_pair.py --events`. The tested WSL2 configuration requires `--events --allow-peer-ptrace` for a trusted pair. The default remains `SyncMode::Host`.

- Use `acquire(stream)` and `receive(stream)` with one explicit, non-default CUDA stream per endpoint. Pass the same handle to `publish()` or `release()` and keep the stream and its CUDA context alive through `close()`. CUDA Graph capture is unsupported.
- Submit buffer accesses in the bound stream and stop using the views at `publish()` or `release()`. The CUDA pointers are for GPU work. A returned lease permits ordered submission while earlier GPU work may still be running.
- READY and ACK signal that event records have been submitted. The peer inserts a stream dependency before touching the allocation. `Producer::wait()` still waits for GPU completion. Socket I/O, setup, and final cleanup can block. In event mode the consumer completes its setup on the first `receive(stream)`.
- On failure, `export_pending()` on either endpoint means the peer may still hold an import. Keep the exporter alive while the peer cleans up, or abandon and reap the pair with an external supervisor deadline. A timeout on the control socket cannot interrupt a CUDA drain.

The experimental path passed local tests, including shared-payload transfer on the tested WSL2 setup with the opt-in. Native Linux combined validation and equivalent IPC performance comparisons remain the release gate. [Protocol and local results](bench/results/cuda-ipc-events.md)

## Tests and benchmark

```sh
# CPU-only tests
cmake -S . -B build-cpu -DGPULINK_WITH_CUDA=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure

# CUDA tests and benchmark
python3 tests/gpu_integration.py --allow-peer-ptrace
python3 tests/gpu_integration.py --staged
python3 tests/gpu_integration.py --events --allow-peer-ptrace
python3 bench/benchmark.py --modes staged host events --allow-peer-ptrace \
  --output build/end-to-end.json
python3 bench/event_sync.py --output build/event-sync.json
```

The end-to-end benchmark defaults to 4 KiB through 64 MiB, 20 warm-up and 200 measured messages, five repeats, and both explicit-completion latency and streaming workloads. It reports setup, producer submission, final GPU completion, shutdown, per-message latency percentiles, and producer/consumer CPU use. Its cumulative GPU verifier is the same for all three modes. `--allow-peer-ptrace` applies to both IPC modes and remains off for staging.

The [local end-to-end report](bench/results/end-to-end.md) and [raw run data](bench/results/rtx4060-wsl2-end-to-end.json) contain the measured results. The current WSL2 run shows lower event-mode host submission time, while end-to-end gains vary with payload size. These measurements are specific to the RTX 4060 Laptop GPU under WSL2. Native Linux IPC validation remains a release gate. [Detailed design and investigation](docs/building-zero-copy-gpu-communication.md), [event protocol tests](bench/results/cuda-ipc-events.md)
