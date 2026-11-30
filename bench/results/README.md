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

## Synchronous IPC

The original 15 IPC sessions failed at `cudaIpcOpenMemHandle` and yielded zero timing samples. After the setup fix, a 4 KiB smoke test with `--allow-peer-ptrace` completed 40 measured messages per mode across two runs each of synchronous IPC and staging. [Raw smoke test runs](rtx4060-wsl2-ptrace-smoke.json)

The [end-to-end comparison](end-to-end.md) now measures staged, synchronous IPC, and event IPC on this WSL2 RTX 4060 setup. Native Linux validation and performance comparison remain open. [CUDA IPC event experiment](cuda-ipc-events.md)
