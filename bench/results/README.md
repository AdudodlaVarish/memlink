# RTX 4060 Laptop GPU under WSL2

Measured on November 29, 2026 with CUDA 13.4.92, Windows NVIDIA driver 616.92, and an x86-64 Ubuntu WSL2 guest. The release build targeted `sm_89`. The [raw runs](rtx4060-wsl2.json) include the source revision, toolchain and OS, worker statuses, and per-repeat and per-message timings.

## Host-staged results

| Logical size | Samples | p50 (µs) | p95 (µs) | GiB/s | Median setup (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 300 | 279.73 | 404.62 | 0.01 | 237.75 |
| 64 KiB | 300 | 339.80 | 446.15 | 0.17 | 267.11 |
| 1 MiB | 300 | 804.61 | 1100.47 | 1.13 | 251.22 |
| 16 MiB | 300 | 5731.18 | 6745.85 | 2.66 | 304.83 |
| 64 MiB | 300 | 21768.91 | 24355.09 | 2.83 | 293.05 |

All 15 staged sessions passed validation. Each session used 10 warm-up messages followed by 100 timed messages. The staged integration suite also passed with 1-byte and 256 MiB payloads, a delayed consumer, and repeated launcher runs.

## CUDA IPC status

All three IPC attempts at each of the five sizes stopped during setup. `cudaIpcGetMemHandle` succeeded and the consumer returned `cudaErrorInvalidResourceHandle` from `cudaIpcOpenMemHandle`. The producer reported the peer diagnostic, and both workers exited with status 1. The failed sessions yielded zero latency or throughput samples.

A standalone two-process probe reproduced the import failure with both CUDA 13.4 and CUDA 12.1 runtimes. NVIDIA's unmodified CUDA 13.4 `simpleIPC` sample reproduced it at the same API call. These observations are specific to the tested configuration. [NVIDIA simpleIPC sample at v13.4](https://github.com/NVIDIA/cuda-samples/tree/v13.4/cpp/0_Introduction/simpleIPC)

These runs predate the WSL2 workaround. A follow-up identified the denied `pidfd_getfd` call and passed both synchronous IPC and the combined memory-and-events probe using `--allow-peer-ptrace`. Native Linux correctness and the asynchronous performance comparison remain open. [CUDA IPC event experiment](cuda-ipc-events.md)
