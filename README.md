# GpuLink

GpuLink hands a reusable CUDA allocation from one independent Linux process to another on the same physical GPU. The producer writes directly into the allocation and the consumer reads its own mapping in a CUDA kernel. A Unix-domain socket carries the handle, lengths, and acknowledgments. GPU payload bytes stay off the host on the IPC path.

The target is 64-bit native Linux with two trusted same-user processes, a GPU and driver that support legacy CUDA IPC, and matching CUDA environments. On the available RTX 4060 under WSL2, CUDA kernels and the host-staged path passed, while the CUDA runtime rejected the cross-process import. The [measured runs](bench/results/README.md) record the platform failure and the staged timings. A native Linux IPC run is still required to validate the zero-host-copy path.

## Build and run

Use CMake 3.18 or newer, a C++17 compiler supported by your CUDA toolkit, and Python 3.10 or newer for the launcher and benchmark. Build for compute capability 8.9 on the RTX 4060.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
python3 bench/run_pair.py --bytes 4194304 --count 100
```

The launcher starts the two executables as separate processes. It creates a mode-0700 temporary directory under `/tmp` and removes it when the pair finishes. Each successful run prints the number of messages sent and verified. The consumer checks every logical byte against the expected sequence-dependent pattern.

You can also launch the workers independently. Create the directory and copy the printed path into the second terminal.

```sh
# Terminal 1
gpulink_dir=$(mktemp -d /tmp/gpulink.XXXXXX)
printf '%s\n' "$gpulink_dir"
./build/producer --socket "$gpulink_dir/channel.sock" --bytes 4194304 --count 100
```

```sh
# Terminal 2
./build/consumer --socket /tmp/gpulink.REPLACE/channel.sock
```

After both workers exit, run `rmdir "$gpulink_dir"` in the first terminal. The producer removes its socket pathname on orderly close. Either worker accepts `--device` with its process-local CUDA ordinal. The default is 0. GpuLink checks the device UUID in both processes, so ordinals can differ when the selected physical GPU is the same. The examples accept `--timeout-ms` to change the per-phase socket deadline from its five-second default.

## Use the library

Include `gpulink.hpp` and link the CMake target `gpulink`. The endpoints are single-threaded. Use the selected CUDA device and supply a stream that covers all buffer accesses, either directly or through dependencies you establish.

```cpp
// Producer process. Error handling omitted.
gpulink::Producer producer(socket_path, capacity_bytes, device_id);
producer.accept();
for (std::uint64_t sequence = 1; sequence <= count; ++sequence) {
    const auto buffer = producer.acquire();
    produce<<<grid, block, 0, stream>>>(buffer.data, bytes, sequence);
    producer.publish(bytes, stream);
}
producer.close();
```

```cpp
// Consumer process. Error handling omitted.
gpulink::Consumer consumer(socket_path, device_id);
while (const auto message = consumer.receive()) {
    consume<<<grid, block, 0, stream>>>(message->data, message->bytes);
    consumer.release(stream);
}
consumer.close();
```

`acquire()` waits for the preceding ACK and returns a writable view. It expires at `publish()`. `publish()` accepts between one byte and the negotiated capacity, synchronizes the supplied stream, and sends READY. `wait()` lets the producer await the ACK without acquiring the next view. The consumer treats the imported view as read-only and stops using it at `release()`. Only GpuLink closes the mapping. A consumer receives `std::nullopt` at FIN and then explicitly calls `close()`. The producer's `close()` waits for any final published message to be released.

GpuLink uses a dedicated `cudaMalloc` allocation, rounded up to a 2 MiB multiple, and tracks the logical capacity separately. Both endpoints default to a 256 MiB logical limit, configurable via `gpulink::Options::max_capacity_bytes`. Legacy IPC may expose the underlying allocation block. Use peers you trust with that access. The reference guide also documents matching runtime and driver environments. [CUDA IPC programming guide](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/inter-process-communication.html#ipc-using-the-legacy-interprocess-communication-api)

### Ownership and shutdown

An IPC handle makes the allocation addressable. Stream completion establishes when its contents are ready, and the ACK establishes when the producer may overwrite them. FIN and CLOSED establish a separate lifetime boundary. The importer calls `cudaIpcCloseMemHandle` before the exporter calls `cudaFree`. [CUDA Runtime device management reference](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/group__CUDART__DEVICE.html)

| Message | Flow | Purpose |
| --- | --- | --- |
| HELLO | Producer to consumer | Send logical capacity, device UUID, and opaque memory handle |
| OPENED | Consumer to producer | Confirm that the mapping is ready |
| READY | Producer to consumer | Publish the next sequence and its logical byte count |
| ACK | Consumer to producer | Confirm completed reads for that sequence |
| FIN | Producer to consumer | End the stream after all ACKs |
| CLOSED | Consumer to producer | Confirm there is no imported mapping. A diagnostic payload indicates failure |
| ERROR | Either direction | Report a failure without certifying import closure |

The four-byte control header contains a version byte, a type byte, and a big-endian 16-bit body length capped at 256 bytes. Capacity, sequence, and logical length are big-endian 64-bit values. Sequence numbers start at 1. The protocol allows one outstanding message. The listener requires a private, same-user parent directory and both endpoints check `SO_PEERCRED`.

A socket timeout, an EOF, and a CUDA error can leave GPU work or an imported mapping outstanding. Stop submitting work for the session. If a failed producer reports `export_pending()`, keep the exporting process alive until the importer has stopped and been reaped. The producer intentionally retains the allocation when closure is uncertain. The launcher implements this ordering for its own workers. For a manually launched pair, stop and reap the consumer before terminating a producer that is waiting with an unconfirmed export. Socket deadlines bound control I/O. An already submitted GPU operation can outlast those deadlines.

Normal operation requires explicit close. Destructors make a best-effort cleanup where stream completion and ownership permit it. An exporter crash ends the session, and crash recovery is outside the API contract. The protocol is scoped to one pair, one host, and one physical GPU.

## Tests

The protocol and supervisor tests can run on a Linux machine with no CUDA toolkit or GPU.

```sh
cmake -S . -B build-cpu -DGPULINK_WITH_CUDA=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

Run the dedicated integration script with a CUDA build for exact pattern verification, sizes from 1 byte to the configured 256 MiB example limit, a delayed reader, repeat launches, and invalid setup cases.

```sh
python3 tests/gpu_integration.py
python3 tests/gpu_integration.py --staged
```

An import failure exits nonzero in the IPC run. `--failure-only` runs the invalid input, device, and UUID checks separately on a CUDA machine. The CPU tests use fake peers to exercise malformed frames, lengths, sequences, deadlines, and confirmation ordering.

## Benchmark

```sh
python3 bench/benchmark.py --output build/benchmark.json
```

By default the benchmark tries 4 KiB, 64 KiB, 1 MiB, 16 MiB, and 64 MiB. Each mode and size gets three fresh sessions with 10 warm-up messages and 100 measured messages each. Both modes use the same fill kernel, full-buffer read and validation kernel, four-byte validation copy, and ACK boundary. The producer generates data directly in the device allocation used by the selected mode. The staged mode adds a D2H copy into a reusable pinned buffer, a Unix socket payload transfer between reusable pinned buffers, and an H2D copy into the consumer's device allocation. Run only the staged demo with `python3 bench/run_pair.py --staged`.

Latency uses a monotonic host clock from just before the fill through receipt of ACK. Throughput counts verified logical bytes over the continuous measured intervals. The table reports nearest-rank p50 and p95 latency, throughput in GiB/s, sample counts, and median setup time through OPENED separately. This measures whole handoffs under serial backpressure. To compare the two modes, use sessions that passed validation on the same environment. [CUDA Best Practices Guide on pinned memory and transfers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#pinned-memory)

The benchmark saves per-message samples, setup and elapsed times by repeat, GPU and build information, and failure diagnostics. It exits nonzero if any session fails.

## Related implementations

- NVIDIA's CUDA samples include an independent legacy IPC reference. [simpleIPC](https://github.com/NVIDIA/cuda-samples/blob/master/cpp/0_Introduction/simpleIPC/README.md)
- Framework users can share CUDA tensors through PyTorch's multiprocessing integration. [PyTorch multiprocessing](https://docs.pytorch.org/docs/stable/multiprocessing.html)
- GpuLink is a working name for this point-to-point experiment. PyTorch TensorPipe addresses a broader set of communication and transport needs. [TensorPipe](https://github.com/pytorch/tensorpipe)
