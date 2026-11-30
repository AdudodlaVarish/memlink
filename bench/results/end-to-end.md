# End-to-end benchmark on the RTX 4060 under WSL2

The full local matrix completed on November 30, 2026. It used the RTX 4060 Laptop GPU, Ubuntu 26.04.1 under WSL2, CUDA 13.4.92, Windows driver 616.92, and a Release build for `sm_89`. The benchmark source revision was `0a9d6ae7438c916dad4fe41f8d6e65175b112ab6`, with a clean tracked and untracked working tree. The trusted-peer option was enabled for Host and Event IPC. It was not used for staging.

The [raw JSON](rtx4060-wsl2-end-to-end.json) has environment details, GPU condition snapshots, every run's worker logs and exit status, all latency samples, and summaries. All 210 sessions passed verification. There were no failed or timed-out runs.

## Method

The matrix covered 4 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB, 16 MiB, and 64 MiB; Host-staged, synchronous IPC, and Event IPC; latency and streaming policies; 20 warm-up and 200 measured messages; and five repeats per cell. Mode order rotated between repeats, and the two policy orders alternated.

Every mode used the same sequence-derived GPU fill kernel and verifier. A cumulative device mismatch flag was initialized before the session, updated for every message, and copied to the host once after the final GPU verification work. The verifier checks full words and trailing bytes. The staged mode adds its D2H and H2D payload copies. The IPC modes write and verify in the shared GPU allocation.

Latency samples start before producer acquire and end after publish plus `Producer::wait()`. That wait confirms consumer GPU verification completion, including the event-mode done event. Percentiles pool 1,000 samples per cell from five 200-message runs. The JSON records minimum, p50, p95, p99, and maximum.

Streaming submission time starts after warm-up has been drained and stops after the last publish returns. Completion adds the final explicit producer wait, which confirms the consumer's verification kernel has finished. Shutdown is timed separately and includes close handshakes, final sticky-flag readback/check, and resource cleanup. Setup starts at producer `main()` entry and stops after the full connection and resource handshake. It includes CUDA device/stream initialization and producer allocation, so it is not a warm-context-only connection measurement. Worker CPU time and wall time cover each process's full lifetime, including setup and shutdown. They are not isolated to the measured loop.

Effective throughput counts each logical payload once and divides by completion time. These are application-level results for this GPU fill/verify workload, not PCIe or GPU-memory bandwidth.

## Streaming throughput

Median effective logical GiB/s across five completed runs:

| Payload | Staged | Host IPC | Event IPC |
| ---: | ---: | ---: | ---: |
| 4 KiB | 0.014 | 0.016 | 0.026 |
| 64 KiB | 0.194 | 0.258 | 0.408 |
| 256 KiB | 0.536 | 0.999 | 1.623 |
| 1 MiB | 1.289 | 3.979 | 6.330 |
| 4 MiB | 2.328 | 16.998 | 27.499 |
| 16 MiB | 2.771 | 62.306 | 99.981 |
| 64 MiB | 2.873 | 66.744 | 80.768 |

## Producer submission and GPU completion

Median milliseconds for the streaming policy. Each cell is `submission / completion`:

| Payload | Staged | Host IPC | Event IPC |
| ---: | ---: | ---: | ---: |
| 4 KiB | 53.25 / 53.42 | 47.25 / 47.37 | 16.97 / 29.80 |
| 64 KiB | 62.78 / 62.93 | 47.17 / 47.30 | 16.37 / 29.93 |
| 256 KiB | 90.97 / 91.17 | 48.75 / 48.87 | 16.31 / 30.09 |
| 1 MiB | 151.21 / 151.48 | 48.96 / 49.08 | 17.94 / 30.85 |
| 4 MiB | 335.02 / 335.60 | 45.85 / 45.96 | 15.85 / 28.41 |
| 16 MiB | 1125.86 / 1127.57 | 50.04 / 50.16 | 17.88 / 31.26 |
| 64 MiB | 4345.60 / 4351.54 | 186.72 / 187.28 | 14.67 / 154.76 |

Event mode reduced producer submission time at every size. Its completion time was also lower than Host IPC in these runs, by about 17% to 38%. The difference between submit and completion shows why publish-return time alone is not a valid throughput or latency measure. The 64 MiB event cell still takes about 155 ms to complete, despite a 15 ms submission phase.

## Explicit-completion latency

Median microseconds per message across the five repeated runs. The raw JSON also records minimum and maximum for every cell.

| Payload | Staged p50 / p95 / p99 | Host IPC p50 / p95 / p99 | Event IPC p50 / p95 / p99 |
| ---: | ---: | ---: | ---: |
| 4 KiB | 259.9 / 312.8 / 342.7 | 232.1 / 295.0 / 346.7 | 172.6 / 200.9 / 227.3 |
| 64 KiB | 302.6 / 380.6 / 405.2 | 237.4 / 281.6 / 321.1 | 174.0 / 192.6 / 208.9 |
| 256 KiB | 454.3 / 531.4 / 572.8 | 235.4 / 288.5 / 334.4 | 177.5 / 201.8 / 228.0 |
| 1 MiB | 717.5 / 1021.1 / 1111.5 | 233.5 / 284.1 / 314.2 | 177.9 / 197.4 / 220.0 |
| 4 MiB | 1621.1 / 1940.6 / 2166.8 | 226.2 / 283.4 / 332.5 | 182.5 / 200.0 / 215.6 |
| 16 MiB | 5712.3 / 6845.4 / 7955.4 | 247.8 / 295.6 / 330.9 | 183.2 / 217.5 / 245.0 |
| 64 MiB | 21960.3 / 24680.1 / 26406.5 | 915.3 / 987.8 / 1030.2 | 821.3 / 872.6 / 908.1 |

Event IPC had a lower median than synchronous IPC at each size in this run. At 64 MiB, one event sample reached 5.37 ms while p99 was 0.91 ms. The outlier is retained in the raw data and is a reminder that the maximum can differ sharply from the central latency.

## Setup and CPU use

Median setup time in milliseconds across both policies and ten sessions per size/mode:

| Payload | Staged | Host IPC | Event IPC |
| ---: | ---: | ---: | ---: |
| 4 KiB | 573.0 | 820.1 | 657.3 |
| 64 KiB | 577.4 | 823.2 | 490.3 |
| 256 KiB | 872.4 | 813.7 | 634.3 |
| 1 MiB | 813.7 | 835.8 | 821.5 |
| 4 MiB | 877.6 | 869.6 | 666.1 |
| 16 MiB | 575.7 | 333.6 | 347.0 |
| 64 MiB | 868.7 | 354.6 | 880.5 |

Per-session setup ranged from 0.29 to 1.00 seconds. The cell medians vary substantially and do not show a consistent mode advantage. They include device/context and stream initialization. Keep them separate from steady-state work.

For 64 MiB streaming sessions, median total process CPU time and approximate CPU use over each process lifetime were:

| Mode | Producer CPU | Consumer CPU | Producer CPU / wall | Consumer CPU / wall |
| --- | ---: | ---: | ---: | ---: |
| Staged | 3.408 s | 2.987 s | 60.2% | 52.8% |
| Host IPC | 146.6 ms | 178.2 ms | 26.1% | 31.7% |
| Event IPC | 214.1 ms | 66.2 ms | 22.1% | 6.8% |

CPU time includes setup, warm-up, measured work, and shutdown. In this workload, staging consumed much more CPU. Event mode used less consumer CPU and more producer CPU than Host IPC; it did not simply remove all waiting or reduce every process's CPU use.

## Nsight Systems

Nsight Systems 2026.3.2 captured both workers with process-tree CUDA tracing. Each short trace used 10 measured messages and 3 warm-up messages at 4 KiB, 1 MiB, or 16 MiB. CUDA API counts were the same at all three sizes. All modes launched 26 kernels: 13 fills and 13 verifications.

| Mode | `cudaStreamSynchronize` | `cudaEventSynchronize` | `cudaEventRecord` | `cudaStreamWaitEvent` | `cudaMemcpyAsync` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Staged | 28 | 0 | 0 | 0 | 27 |
| Host IPC | 28 | 0 | 0 | 0 | 1 |
| Event IPC | 4 | 2 | 26 | 24 | 1 |

The 28 stream synchronizations in Host and staged include 26 per-message waits from the producer and consumer plus the verifier's initial reset and final readback. In staging, 26 async copies move each payload D2H and H2D; the additional copy reads the final mismatch flag. Event IPC records both event generations for all 13 messages. Its stream synchronizations are setup/final drains, and its two event synchronizations are the warm-up drain and final explicit completion wait. These counts confirm the per-message host stream waits leave the event path. The traces were collected separately from the timing matrix. Compact API and kernel summaries are in [raw profiler statistics](rtx4060-wsl2-nsys-api-counts.json); bulky trace captures remain outside Git.

Reproduce a short profile with:

```sh
nsys profile --trace=cuda,osrt --cuda-trace-scope=process-tree --sample=none \
  --output=/tmp/memlink-profile \
  python3 bench/benchmark.py --sizes 4096 1048576 16777216 --count 10 \
    --warmup 3 --repeats 1 --modes staged host events --benchmarks streaming \
    --allow-peer-ptrace --output /tmp/memlink-profile.json
```

## Reading the results

The data supports the hypothesis that event synchronization reduces host blocking and submission time on this single-buffer workload. It also shows lower completion times in these local runs. Staging becomes much slower as payloads grow because it moves every payload through pinned host memory. The event benefit is workload- and environment-specific: at 64 MiB, event completion is still constrained by the serial write/read/use chain, and its improvement over Host IPC is smaller than the submission-time change.

These figures establish no native Linux performance claim and no universal speedup. The one-buffer GPU dependency remains serialized, and host sockets, driver scheduling, and event operations still contribute overhead. Native Linux combined IPC correctness, cleanup, and same-environment synchronous-versus-event IPC benchmarking remain a separate release gate.
