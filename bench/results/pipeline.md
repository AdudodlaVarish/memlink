# Two-slot Event IPC

RTX 4060 Laptop GPU, WSL2, CUDA 13.4.92, driver 616.92, Release sm_89. The full matrix ran 280/280 verified sessions (7 sizes, 4 valid configurations, 2 policies, 5 repeats). The extra Event IPC size sweep ran 90/90 verified sessions. Both used `--allow-peer-ptrace`; native Linux remains a release gate.

Raw runs: [four-configuration matrix](rtx4060-wsl2-pipeline.json) and [Event size sweep](rtx4060-wsl2-pipeline-size-sweep.json). The matrix source was `48b9750`; the focused sweep source was `b6c4d64`. [Nsight summary](rtx4060-wsl2-pipeline-nsys.json) was collected separately; profile files remain in the ignored build directory. These results are from this checkout and are not comparable to the older revision without rerunning it.

## Results

Median streaming logical throughput in GiB/s. Payload bytes are counted once; these are not PCIe or DRAM bandwidth.

| Payload | Staged | Host IPC | Event IPC d1 | Event IPC d2 |
| ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 0.014 | 0.016 | 0.026 | 0.048 |
| 64 KiB | 0.193 | 0.261 | 0.408 | 0.762 |
| 256 KiB | 0.536 | 1.032 | 1.622 | 3.009 |
| 1 MiB | 1.232 | 4.191 | 6.332 | 11.510 |
| 4 MiB | 2.254 | 16.727 | 24.130 | 42.134 |
| 16 MiB | 2.678 | 62.891 | 80.014 | 89.566 |
| 64 MiB | 2.784 | 66.932 | 81.659 | 79.064 |

![Streaming throughput by mode and depth](pipeline-throughput.svg)

At 64 MiB, depth two submitted 200 messages in 7.09 ms versus 16.11 ms at depth one. Completion was 158.10 ms versus 153.07 ms, so the faster submission did not improve total throughput at that size. The event depth-two allocation was 128 MiB (two 64 MiB slots); depth one used 64 MiB. At the measured 64 MiB configuration, maximum unacknowledged messages were 2; the producer encountered 216 ACK backpressure waits, totaling a median 4.08 ms. These are logical credit and socket wait measurements, not a count of physically outstanding GPU kernels.

The explicit-completion latency policy waited for each message with `Producer::wait()`. For 1,000 pooled samples, p50/p95/p99 were 178/206/268 µs at 1 MiB for depth one and 178/202/238 µs for depth two. At 16 MiB they were 214/232/250 µs and 245/268/303 µs. Depth two is not consistently lower latency.

![Event IPC size sweep](pipeline-size-sweep.svg)

The focused sweep found no stable 16 MiB peak. Depth one peaked at 24 MiB (114.4 GiB/s median, 107.7–122.9 across repeats); depth two peaked at 12 MiB (101.9 GiB/s, 101.8–102.0). Depth two fell to 73.4 GiB/s at 24 MiB and 77.4 at 64 MiB. The 64 MiB result agreed with the full matrix within a few percent. This shows a size-dependent trade-off, but does not identify a cache boundary or explain the variation. The run did not collect GPU memory counters.

## Submission, startup, and CPU

The producer submission window ends after final publish; completion includes `wait()` and its completion proof. At 64 MiB, submission/completion medians were 186.15/186.76 ms for Host IPC, 16.11/153.07 ms for Event d1, and 7.09/158.10 ms for Event d2. The final completion drain accounts for most of Event IPC's remaining time.

Measured-window CPU time in milliseconds (producer / consumer):

| Mode | Submission window CPU |
| --- | ---: |
| Staged | 3059 / 2683 |
| Host IPC | 73.7 / 109.4 |
| Event IPC d1 | 7.5 / 7.1 |
| Event IPC d2 | 4.6 / 4.3 |

The producer window spans measured acquire through final publish. The consumer window spans the first measured receive through final release; it submits verification without a per-message GPU wait. These are CPU time deltas, not blocked wall time. Full-lifetime CPU includes startup and cleanup and differs from these windows.

At 64 MiB, producer setup medians were 0.88 s staged, 0.92 s Host, 0.83 s Event d1, and 0.84 s Event d2. Across the five repeats, these varied from 0.36–1.51 s. Stream/context initialization alone was about 0.81–0.91 s at the medians; resource setup was 5.9 ms Host, 6.4 ms Event d1, and 10.1 ms Event d2. The measurements do not isolate driver initialization from process scheduling, and show no repeatable Event setup penalty of the size seen in the earlier five-run sample.

![Submission and completion at 64 MiB](pipeline-submit-complete.svg)

## GPU timeline and engineering findings

Nsight Systems captured process-tree CUDA/OSRT traces at 4 KiB, 1 MiB, 16 MiB, and 64 MiB, with 10 measured plus 3 warm-up messages. Depth one showed 26 launches, 24 stream waits, 26 event records, 4 stream synchronizations, and 2 event synchronizations. Depth two showed 26 launches, 22 stream waits, 26 records, 4 stream synchronizations, and 4 event synchronizations. Both traces had 13 fill and 13 verification kernels.

The small and medium traces showed no simultaneous producer-fill/consumer-verify kernels. At 64 MiB, one depth-two trace showed 8 cross-process overlap intervals, with a maximum of 592 µs. The timeline also showed paired producer fills and consumer verifies. This confirms that independent slots can permit overlap for large kernels, but the short trace is not evidence that overlap is common or that it improved the timed 64 MiB result.

The trace review found a cleanup inefficiency: depth two synchronized the same fixed stream once per slot. The close path now drains that stream once. The post-fix depth-two traces show 4 total `cudaStreamSynchronize` calls, matching depth one; the per-slot event completion checks remain separate.

The single-buffer dependency is unchanged within each slot. Sequence N uses `(N-1) % 2`; its ready wait is submitted before ACK, and its done wait is queued before that slot is reused. ACK means the consumer recorded its done event, not that GPU work completed. Depth two bounds protocol credits, not the number of GPU commands the producer can enqueue. The 256 MiB default total-allocation limit permits at most 128 MiB per slot at depth two; callers can raise `Options::max_allocation_bytes` on both peers when their GPU budget allows.

## Validation and limits

The original pipeline run passed CPU CTest 2/2 and staged/Event d1/Event d2 GPU integration. Follow-up hardening moved public option checks before socket/GPU setup and added direct C++ validation tests. All four GPU modes passed again; depth two included zero/one/two/three/10,000 messages, odd lengths, delayed consumer, and repeated slot reuse. CUDA fault fixtures imported a real first event and mapping before rejecting the second ready event, and imported a valid first done event before rejecting the second. Cooperative cleanup certificates arrived only after those imports were closed. A further 200 zero-message depth-two sessions completed successfully.

CPU protocol/supervisor tests passed under AddressSanitizer and UndefinedBehaviorSanitizer (2/2). Compute Sanitizer memcheck reported zero errors for a same-process event workload with one warm-up and three verified 4,099-byte payloads; this is not cross-process memory-IPC sanitizer coverage. The deterministic supervisor stall test passed and reaped both workers. A real CUDA drain hang was not induced. The WSL2 trusted-peer exception remained opt-in. Native Linux correctness, cleanup, and performance are not validated.

Depth two remains experimental: same-user trusted peers, one host/GPU, one producer/consumer, two fixed slots, fixed non-default stream per endpoint, no graph capture. Results show faster submission and higher small/medium streaming throughput here, but no universal completion speedup. No binary profiler traces or GPU counter claims are included.
