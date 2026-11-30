# End-to-end benchmark

RTX 4060 Laptop GPU, Ubuntu 26.04.1 under WSL2, CUDA 13.4.92, driver 616.92, Release sm_89. Source revision 0a9d6ae7438c916dad4fe41f8d6e65175b112ab6. All 210 sessions passed. See [raw runs and environment](rtx4060-wsl2-end-to-end.json) and [Nsight summaries](rtx4060-wsl2-nsys-api-counts.json).

## Method

Seven sizes from 4 KiB to 64 MiB; staged, Host IPC, and Event IPC; explicit-completion latency and streaming; 20 warm-up, 200 measured messages, five repeats. Mode order rotated. All modes used the same sequence-based fill kernel and cumulative GPU verifier, including byte tails. Staging retains D2H/H2D payload copies.

Latency samples span acquire through confirmed consumer GPU completion. Streaming submission ends at the last publish; completion adds the final Producer::wait(). Shutdown separately covers final result readback and resource cleanup. Setup is timed from producer main() entry through handshake; it includes CUDA stream/context initialization and allocation, but excludes process launch. CPU time covers each worker's full lifetime. Throughput counts each logical payload once.

## Streaming throughput

Median logical GiB/s. These are application results, not bus bandwidth.

| Payload | Staged | Host IPC | Event IPC |
| ---: | ---: | ---: | ---: |
| 4 KiB | 0.014 | 0.016 | 0.026 |
| 64 KiB | 0.194 | 0.258 | 0.408 |
| 256 KiB | 0.536 | 0.999 | 1.623 |
| 1 MiB | 1.289 | 3.979 | 6.330 |
| 4 MiB | 2.328 | 16.998 | 27.499 |
| 16 MiB | 2.771 | 62.306 | 99.981 |
| 64 MiB | 2.873 | 66.744 | 80.768 |

Event submission was faster at every size. For 200 messages at 64 MiB, Host IPC submitted/completed in 186.7/187.3 ms; Event IPC took 14.7/154.8 ms. Event completion gains were smaller than submission gains.

With explicit completion per message, Event IPC p50/p95/p99 was 173/201/227 µs at 4 KiB and 821/873/908 µs at 64 MiB. Host IPC was 232/295/347 µs and 915/988/1030 µs. An event sample reached 5.37 ms; it remains in the raw data. Setup ranged 0.29–1.00 s per session and showed no stable mode advantage.

At 64 MiB, whole-process CPU time was 3.41/2.99 s for staged producer/consumer, 147/178 ms for Host IPC, and 214/66 ms for Event IPC. These totals include setup and shutdown.

## Nsight Systems

Process-tree traces at 4 KiB, 1 MiB, and 16 MiB used 10 messages plus 3 warm-up messages. Each mode launched the same 26 kernels. Host/staged had 28 stream synchronizations; Event IPC had 4 stream synchronizations, 2 event synchronizations, 26 records, and 24 stream waits. Staging made 26 payload copies plus the final verifier copy. Profiling was separate from timed runs.

The results support lower host blocking on this workload. Single-buffer GPU work remains ordered, and event mode does not guarantee overlap or universal speedup. Native Linux combined validation and performance remain open.
