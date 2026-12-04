# MemLink

MemLink is an experimental C++/CUDA library for zero-copy GPU communication between two trusted processes on the same host and physical GPU. It combines CUDA IPC memory sharing, asynchronous event synchronization, bounded buffering, and reproducible comparisons.

## Architecture

```mermaid
flowchart LR
  P["Producer process<br/>CUDA context<br/>write + ready event<br/>wait on done event"]
  G["Shared CUDA allocation<br/>slot 0 · slot 1 optional"]
  C["Consumer process<br/>CUDA context<br/>wait on ready event<br/>read + done event"]
  P -->|GPU writes| G
  G -->|GPU reads| C
  P -.->|ready event dependency| C
  C -.->|done event dependency| P
  P <-->|Unix socket: setup · READY/ACK · shutdown| C
```

Sockets carry control messages; CUDA IPC memory carries GPU payloads. The two-slot mode uses one ready/done event pair per slot. It allows more independent scheduling, but does not guarantee overlapping kernels. ACKs return logical buffer credits; they do not mean GPU work is complete.

Implemented modes are host-staged, synchronous CUDA IPC, and event-based CUDA IPC at depth one or two. 

## Results

Streaming throughput on an RTX 4060 Laptop GPU under WSL2, in logical GiB/s (payload bytes divided by completed run time):

| Payload | Staged | Host IPC | Event IPC d1 | Event IPC d2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 MiB | 1.232 | 4.191 | 6.332 | 11.510 |
| 16 MiB | 2.678 | 62.891 | 80.014 | 89.566 |
| 64 MiB | 2.784 | 66.932 | 81.659 | 79.064 |

Depth two was about 33.4× staged at 16 MiB and 82% above Event depth one at 1 MiB; at 64 MiB it was about 3% below Event depth one. These are workload- and machine-specific results, not PCIe or DRAM bandwidth.

![Streaming logical throughput by mode and depth](bench/results/pipeline-throughput.svg)

The [benchmark report](bench/results/pipeline.md) includes the 370 verified sessions, repeat spread, latency, startup, CPU accounting, backpressure, and profiler summary. Raw measurements remain in [JSON](bench/results/rtx4060-wsl2-pipeline.json) and [the size sweep](bench/results/rtx4060-wsl2-pipeline-size-sweep.json).

## Quick start

You can run the protocol and supervisor tests on 64-bit Linux without a GPU or CUDA toolkit. See [Tests and benchmark](#tests-and-benchmark) for the CPU-only commands.

Requirements: 64-bit Linux, CMake 3.18+, a C++17 compiler, CUDA toolkit/runtime, and an NVIDIA GPU. Python 3 is used by tests and benchmark tools. The measurements below used Ubuntu 26.04.1 under WSL2, CUDA 13.4.92, driver 616.92, GCC 15.2.0, and an RTX 4060 Laptop GPU. Set `CMAKE_CUDA_ARCHITECTURES` for the target GPU: `89` is used for this RTX 4060; other GPUs need their matching architecture.

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --parallel
python3 bench/run_pair.py --events --queue-depth 2 --bytes 4096 --count 3 --allow-peer-ptrace
~~~

**WSL2 permission note:** `--allow-peer-ptrace` is an opt-in workaround for the tested WSL2 memory-import restriction. During setup it temporarily grants process-wide ptrace permission to the verified trusted consumer and its descendants, subject to other OS checks. Use only with a trusted same-user process. It does not disable Yama globally. Native Linux users should omit this option unless their setup specifically needs the workaround.

For host-staged or synchronous IPC runs, use `--staged` or omit `--events`. For a complete compiling example, see [producer](examples/producer.cu) and [consumer](examples/consumer.cu).

## Tests and benchmark

CPU CI runs the CUDA-free protocol and supervisor tests; GPU integration remains a local check:

~~~sh
cmake -S . -B build-cpu -DGPULINK_WITH_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
~~~

Local GPU integration configurations:

On this WSL2 setup, the IPC runs use the opt-in ptrace exception described above. Omit that flag on native Linux unless the environment specifically needs it.

~~~sh
python3 tests/gpu_integration.py --staged
python3 tests/gpu_integration.py --allow-peer-ptrace
python3 tests/gpu_integration.py --events --allow-peer-ptrace
python3 tests/gpu_integration.py --events --queue-depth 2 --allow-peer-ptrace
~~~

Small four-configuration benchmark smoke run. On the tested WSL2 setup this opts into the trusted-peer ptrace exception described above:

~~~sh
python3 bench/benchmark.py --modes staged host events --queue-depths 1 2 \
  --sizes 4096 1048576 --count 20 --warmup 3 --repeats 1 \
  --allow-peer-ptrace --output build/demo.json
~~~

## API and limits

See the [public API reference](docs/api.md) and [design notes](docs/building-zero-copy-gpu-communication.md). The API is single-threaded per endpoint. Event IPC requires one fixed explicit non-default CUDA stream per endpoint; borrowed views expire at `publish()` or `release()`. Socket I/O, setup, backpressure, explicit waits, and close may block. The library does not recover an interrupted session.

MemLink targets trusted same-user processes on one host and one GPU. WSL2 combined IPC tests passed with the opt-in workaround; native Linux correctness and performance remain unvalidated. See the [full results and limitations](bench/results/pipeline.md).

MemLink is released under the [MIT License](LICENSE).
