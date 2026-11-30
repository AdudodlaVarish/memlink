# Building a zero-copy GPU communication library

MemLink connects two independently launched processes that share one GPU allocation. CUDA contexts have separate address spaces, so the consumer cannot use the producer's device pointer directly. The producer exports an opaque CUDA IPC handle, and the consumer imports that allocation into its own context before a GPU kernel reads it. The consumer's mapped pointer is a local reference to the producer-owned allocation, not a separately owned buffer. A Unix domain socket carries the setup handles, message lengths, sequence numbers, acknowledgments, and shutdown messages. In IPC modes the payload itself stays in GPU memory. A separate staged mode uses pinned host memory and socket payload transfer as a comparison baseline.

The project is intentionally narrow: one producer, one consumer, one reusable allocation, one message in flight, and one physical GPU. This keeps the ownership proof visible in the protocol and avoids suggesting that an asynchronous API creates parallel buffer capacity.

## From host synchronization to GPU dependencies

The original Host mode synchronizes the producer's CUDA stream before sending READY and the consumer's stream before sending ACK. Those calls make the notifications safe: when the peer receives them, the preceding GPU work is already complete. The cost is that each calling CPU thread waits for that completion.

Event mode creates two reusable interprocess events. The producer records `ready` after writing and sends READY. The consumer receives READY, queues a wait on `ready` in its fixed stream, verifies or consumes the payload, records its own `done` event, and sends ACK. The producer validates ACK and queues a wait on `done` before its next write. The GPU dependency is:

```text
write(N) -> ready(N) -> read/verify(N) -> done(N) -> write(N+1)
```

READY and ACK in the versioned event protocol certify that the corresponding record has been submitted. They do not certify GPU completion. A stream wait captures the event recording visible when the wait is submitted. It does not wait for a future recording, and an unrecorded event may behave as already complete.

The sequence number is the event generation. Reuse is safe because the consumer queues its wait for `ready(N)` before ACK permits the producer to record `ready(N+1)`. The producer queues its wait for `done(N)` during the next acquire before READY permits the consumer to record `done(N+1)`. `Producer::wait()` is the explicit host completion path and can replace the producer-side stream wait once it has synchronized the matching done event. The protocol allows only one logical message outstanding; extending it to multiple slots would need a new generation argument.

The event API binds an endpoint to one explicit, non-default stream for the session. Buffer accesses must be submitted to that stream. Views expire on publish/release, even if queued GPU work is still running. Socket work and setup may block, and `wait()` and `close()` can block. Event mode removes mandatory per-message host stream completion waits from publish/release; it does not make the whole API nonblocking or guarantee concurrent execution in separate CUDA contexts.

## Versioning and resource lifetime

Host and staged sessions retain the original framing. Event IPC uses an explicit v2 handshake so the endpoints reject a mode mismatch before interpreting handles with different semantics. HELLO carries the producer's allocation and ready-event handles. OPENED carries the consumer's done-event handle. ESTABLISHED confirms that the producer imported it.

Both endpoints export resources. The producer owns the allocation and ready event. The consumer owns the done event. A normal close drains the producer's final done generation and stream, destroys its imported done reference, then sends FIN. After FIN the consumer drains its stream, closes its imported ready event and memory mapping, destroys its done event, and sends CLOSED. Only then can the producer destroy ready and free the allocation. Zero-message shutdown skips generation waits because no event was recorded.

The code distinguishes an ACK from GPU completion and a generic ERROR/EOF from a resource-release certificate. A resource becomes potentially exposed before its handle is sent. If cleanup cannot be proven, the exporter stays alive for bounded cooperative cleanup. The launcher supervises both processes, then terminates and reaps them on deadline. Forced termination abandons the session; it is not proof that GPU work or resource handoff completed safely. A socket deadline cannot cancel a stuck CUDA synchronization.

The path is for cooperative, trusted same-user processes, not a security boundary. It does not support multiple slots, multiple peers, cross-GPU access, CUDA Graph capture, or default-stream use.

## The WSL2 memory-import investigation

On the tested RTX 4060 WSL2 setup, legacy memory import first failed with `cudaErrorInvalidResourceHandle`. The same failure occurred in NVIDIA's unmodified `simpleIPC` example. IPC event exchange did work, but event IPC and memory IPC are separate driver capabilities, so that result did not validate shared payload access.

Tracing the Linux side showed the CUDA driver attempting `pidfd_getfd()` on an exporter file descriptor. Linux Yama returned `EPERM` under the guest's ptrace policy. A targeted test showed that `PR_SET_PTRACER` naming the verified consumer PID let the import proceed. The producer now offers this as `Options::allow_peer_ptrace`, off by default. It verifies the connected peer identity and keeps the exception around the import handshake, then revokes it on success or failure. A failed revocation is reported during explicit cleanup and retried by the scope guard.

This is a process-wide ptrace permission, not a CUDA permission. The named consumer and its descendants may inspect or modify producer memory while the exception is active, subject to other operating-system checks. It is limited to the setup interval and a specific peer, but callers should use it only for a trusted process. MemLink does not change Yama system-wide, use `PR_SET_PTRACER_ANY`, or request root access. The tested WSL2 result does not establish native Linux behavior.

## Benchmark design and findings

The end-to-end benchmark compares staging, Host IPC, and Event IPC in the same build and on the same GPU. It uses identical sequence-dependent fill and verification kernels. A sticky device mismatch flag accumulates errors in all three timed modes and is copied once for the final check, so the synchronous benchmark no longer does a per-message host result transfer that the asynchronous benchmark omits.

The benchmark has two policies. Latency waits for confirmed GPU completion after each message and records acquire-through-completion samples. Streaming submits messages as buffer ownership allows, measures the producer's submission interval, then explicitly waits for final completion. It reports setup and shutdown separately, and records producer and consumer user/system CPU time and wall time for each worker process. Completion includes the final GPU wait; shutdown includes final result readback/check and orderly teardown. Effective GiB/s counts each logical payload once.

The local 210-session matrix passed all checks. Event mode consistently cut producer submission time and had lower measured completion time than Host IPC in this WSL2 run. At 4 KiB streaming completion, Event IPC took 29.8 ms for 200 messages versus 47.4 ms for Host IPC. At 64 MiB, it took 154.8 ms versus 187.3 ms. The event-mode submission interval at 64 MiB was 14.7 ms, which makes clear that host submission time is not total application time. At this size, p99 explicit completion latency was 0.91 ms for events and 1.03 ms for Host IPC, with a 5.37 ms event maximum retained as an outlier.

Staging reached 2.87 logical GiB/s at 64 MiB, compared with 66.74 for Host IPC and 80.77 for Event IPC. These numbers describe this deterministic fill/verify workload on the WSL2 RTX 4060. They are not physical GPU or PCIe bandwidth, and they should not be generalized to another driver, GPU, or operating system. Setup medians ranged from about 0.33 to 0.88 seconds, while individual sessions ranged from 0.29 to 1.00 seconds. Setup includes CUDA stream/context initialization; no stable setup advantage appeared.

Nsight Systems process-tree traces at 4 KiB, 1 MiB, and 16 MiB confirmed 26 stream synchronizations for 13 messages in both Host IPC and staging. Event IPC had four stream synchronizations for setup/final drains, two explicit event synchronizations for warm-up/final completion, 26 event records, and 24 stream waits. All three modes launched the same 13 fill and 13 verification kernels. Staging made 26 payload copies plus the final mismatch copy. These traces explain the API behavior; benchmark timings were collected without profiling. Compact profiler output is in [the raw API-count summary](../bench/results/rtx4060-wsl2-nsys-api-counts.json), and the full workload data is in [the end-to-end report](../bench/results/end-to-end.md) and [raw JSON](../bench/results/rtx4060-wsl2-end-to-end.json).

The result supports the host-progress hypothesis for this setup. It does not prove event mode will always improve completion or that producer and consumer kernels overlap. The one-slot dependency chain is still serial. Staging gets slower with larger payloads because it moves the bytes through host memory; event mode reduces host waiting but still pays socket, driver, kernel, and GPU scheduling costs.

## Validation and remaining gate

Local validation includes CPU protocol and supervisor tests, staged and Host IPC integration, Event IPC integration with zero, one, 10,000, odd-length, delayed-consumer, and large payload cases, repeated sessions, invalid metadata/handle checks, and controlled failure cleanup. Same-process event probes exercise both dependency directions and keep negative controls separate from normal sessions. Real two-process event-only probes test IPC events without claiming payload transport. The public WSL2 path has also passed combined memory-and-event payload tests with the trusted-peer opt-in.

The CPU tests establish wire-state behavior, and same-process tests establish the tested stream ordering. Neither substitutes for cross-process CUDA memory validation. That combined payload path was exercised on the current WSL2 configuration, but broader Linux compatibility remains open. A native Linux RTX 4060 is sufficient for the deferred release gate; A100 access is not required for local development.

Build and run the matrix with:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
ctest --test-dir build --output-on-failure
python3 tests/gpu_integration.py --staged
python3 tests/gpu_integration.py --allow-peer-ptrace
python3 tests/gpu_integration.py --events --allow-peer-ptrace
python3 bench/benchmark.py --allow-peer-ptrace --output build/end-to-end.json
```

The event mode remains experimental until the native Linux combined correctness, cleanup, and same-environment IPC performance gate is completed.
