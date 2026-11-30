# Experimental CUDA IPC events

The default MemLink path waits for CUDA stream completion before sending READY or ACK. Event mode sends each notification after recording an IPC event. The peer waits in its GPU stream, so the calling thread can submit work ahead of completion. The single allocation still requires write, read, and reuse in that order.

```mermaid
sequenceDiagram
    participant P as Producer
    participant C as Consumer
    Note over P: Write N, record ready
    P->>C: READY(N, bytes)
    Note over C: Wait ready, read N, record done
    C->>P: ACK(N)
    Note over P: Wait done, then write N+1
```

The consumer submits its ready wait before ACK, which the producer needs before recording the next ready generation. The producer submits its done wait before publishing the next READY, which the consumer needs before recording the next done generation. An explicit producer `wait()` can finish the same done generation on the host instead. Event mode uses one fixed explicit stream per endpoint and enforces one logical message outstanding. [CUDA 13.4 event semantics](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html), [CUDA 13.4 stream waits](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html)

## Setup, shutdown and failure

Event-mode v2 preserves the v1 Host and staged framing. HELLO carries the memory and ready handles, OPENED carries the done handle, and ESTABLISHED confirms the producer opened it. The consumer sends its done handle during its first receive, after construction has returned and failure handling can retain the exporter.

The producer drains its bound stream and destroys the imported done reference before FIN. FIN ends the producer's write side of the socket, so the consumer can reject a trailing frame such as a duplicate FIN. The consumer drains, destroys the imported ready reference, and closes its memory mapping before CLOSED. The producer can then destroy ready and free its allocation. Zero-message teardown has no stream or event generation to wait on. [CUDA 13.4 IPC lifetime](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__DEVICE.html)

Either endpoint can send RELEASED after it has actually released peer imports on failure. ERROR carries the diagnostic. A bare ERROR, EOF, or incomplete frame leaves an export uncertain. The launcher allows bounded cooperative cleanup, then terminates and reaps both workers if needed. A forced stop abandons the session.

The example's synchronous verifier reads a host flag after release. Event release can return while the GPU still runs, so the event example leaves one sticky mismatch flag on the device for the entire run. It reads the flag after the final drain. The same-process probe detected both a deliberately early read and a deliberately early overwrite.

## Local validation

RTX 4060 Laptop GPU, WSL2, CUDA 13.4.92, Windows driver 616.92, release build targeting `sm_89`. The existing WSL workaround is required on this configuration. Without it, Linux Yama denied the driver's `pidfd_getfd` at memory import. With the trusted-peer opt-in, the producer temporarily authorizes the consumer for setup. The earlier trace confirmed that the exception was cleared on success and failure. [Yama](https://docs.kernel.org/admin-guide/LSM/Yama.html), [`pidfd_getfd` permissions](https://man7.org/linux/man-pages/man2/pidfd_getfd.2.html)

| Path | Local result |
| --- | --- |
| CPU protocol and supervisor | Passed v1 and v2 framing, setup and teardown, bad sequence and certificate handling, partial setup, and worker reaping on failure and timeout. |
| Same process, shared payload | Verified 0, 1, and 10,000 handoffs, including byte tails, both ordering controls, and fixed-stream checks. Uses the library's CUDA record and wait helpers. |
| Two processes, events only | Original probe and v2 fixture passed 10,000 exchanges. The v2 fixture passed zero-message teardown and a delayed ACK. Its malformed ACK failed with both workers reporting the error. It uses real IPC events and local device markers with a test-only offer. |
| Public setup failure | The default WSL2 import error was reproduced and both workers were reaped. An invalid done handle was rejected after exposure with a release certificate. |
| Public shared payload on WSL2 | Event IPC passed with `--allow-peer-ptrace`, including 0, 1, and 10,000 messages, byte tails, an 80 ms consumer delay, and 256 MiB payloads. Host IPC with the opt-in and staged regression suites passed. |
| Native Linux shared payload | Deferred release gate. |

Compute Sanitizer memcheck reported zero errors across the first 40 kernel launches of a 20-message same-process run. That scope covers the positive data loop.

```sh
cmake -S . -B build-cpu -DGPULINK_WITH_CUDA=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
cmake --build build -j
timeout 30s build/cuda_event_probe
python3 tests/cuda_ipc_probe.py --mode protocol --delay-ms 40 --deadline 30
python3 tests/gpu_integration.py --events --allow-peer-ptrace
python3 tests/gpu_integration.py --events --expect-memory-import-failure
python3 tests/gpu_integration.py --staged
```

Use the final two-process native gate to run the existing combined probe for zero and 10,000 messages, followed by the integrated Host and event suites on the same GPU. A native RTX 4060 is sufficient. Use `CMAKE_CUDA_ARCHITECTURES=80` if testing on an A100. The mode remains experimental until native combined correctness and cleanup are validated and equivalent IPC measurements are available.

## Same-process synchronization benchmark

`python3 bench/event_sync.py --count 200 --output build/event-sync.json` compared two nonblocking streams and one allocation on the same RTX 4060. Both modes used the same deterministic GPU write and verification work and one cumulative error flag. Each run drained 20 warm-up messages before timing 200 messages. Three repeats per mode and payload alternated mode order. The submission columns stop at the end of the host loop. Completion includes the final CUDA drain. The benchmark reports only verified runs. [Raw measurements and toolchain](rtx4060-wsl2-event-sync.json)

| Payload | Submit ms, Host / Events | Complete ms, Host / Events | Logical GiB/s, Host / Events |
| --- | ---: | ---: | ---: |
| 4 KiB | 13.625 / 2.768 | 13.625 / 15.267 | 0.056 / 0.050 |
| 64 KiB | 18.040 / 2.367 | 18.041 / 14.323 | 0.677 / 0.852 |
| 1 MiB | 17.715 / 6.461 | 17.715 / 18.613 | 11.025 / 10.493 |
| 16 MiB | 52.938 / 4.165 | 52.939 / 45.810 | 59.030 / 68.216 |

Streaming values are medians across repeats. The explicit-completion runs below wait after every message in both modes and report pooled percentiles from 600 samples per cell.

| Payload | Host p50 / p95 µs | Events p50 / p95 µs |
| --- | ---: | ---: |
| 4 KiB | 79.47 / 136.87 | 68.72 / 101.92 |
| 64 KiB | 63.66 / 120.79 | 69.08 / 121.58 |
| 1 MiB | 55.65 / 112.65 | 88.61 / 163.10 |
| 16 MiB | 203.93 / 529.21 | 199.35 / 586.76 |

All 48 runs passed. Event submission took less time at each size, while final completion improved at two of the four sizes. At 4 KiB, the host loop returned about 11 ms sooner with events, yet the completed run took about 1.6 ms longer. These are local synchronization measurements without socket or cross-process costs. The native IPC performance comparison remains unmeasured.

A separate Nsight Systems CUDA trace used 5 warm-up and 50 measured messages of 64 KiB. Both variants launched 110 kernels. Host mode issued 113 stream synchronizations. Event mode issued 3 stream synchronizations at warm-up and final drain, plus 110 records and 110 stream waits. The trace confirms which waits left the hot loop. The tables use the independent unprofiled runs.

The later [end-to-end report](end-to-end.md) compares all three modes across seven payload sizes using the same cumulative verifier and confirmed completion. Its process-tree Nsight counts are in [raw profiler summaries](rtx4060-wsl2-nsys-api-counts.json). These cross-process results apply to this WSL2 setup. Native Linux validation and native performance measurements remain open.
