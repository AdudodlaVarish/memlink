# MemLink design notes

MemLink shares one producer-owned GPU allocation with one consumer process. CUDA contexts have separate address spaces, so the consumer imports an opaque CUDA IPC handle and uses its own mapped pointer. A Unix socket carries setup, lengths, sequence numbers, acknowledgments, and shutdown. The staged baseline sends payloads through pinned host memory. Event IPC defaults to one slot; opt-in depth two partitions the allocation into two 256-byte-aligned slots and uses one ready/done event pair per slot.

## Synchronization and ownership

Host mode synchronizes each stream before READY/ACK. Event mode uses a producer-owned ready event and consumer-owned done event:

~~~text
write(N) → ready(N) → read(N) → done(N) → write(N+1)
~~~

READY/ACK confirm event record submission, not completion. Each wait captures the current recording. For sequence N and slot s, ordering is write(N,s) → ready[s] → read(N,s) → done[s] → reuse(s). V3 maps sequence N to `(N-1) % 2`; the consumer submits its ready wait before ACK, and the producer submits its done wait before sending READY for that slot's next generation. This prevents either reusable event from being overwritten before the peer captures the intended recording.

Depth one has one published logical message at a time. Depth two permits two FIFO messages without consumed ACKs, but that is a protocol-credit bound, not a bound on GPU work already submitted. One application lease per endpoint is allowed. Each endpoint uses one fixed explicit non-default stream; default streams, stream changes, and graph capture are unsupported. Socket calls, backpressure, setup, `wait()`, and close() can block. `wait()` consumes outstanding ACKs and synchronizes the latest recorded done generation in every used slot, covering earlier work because the consumer stream is FIFO.

The producer owns memory and ready events; the consumer owns done events. V3 carries capacity, stride, depth, UUID, and opaque handles in fixed-width fields. Total allocation uses checked arithmetic and a configurable cap (256 MiB by default). On close, the producer drains and closes both done imports before FIN. The consumer drains, closes both ready imports and the memory mapping, destroys both done events, then sends CLOSED. ERROR, EOF, and timeout do not prove release. The supervisor bounds cleanup and reaps both workers; forced termination abandons the session.

## WSL2 memory import

Memory IPC initially failed with cudaErrorInvalidResourceHandle, including in NVIDIA's simpleIPC sample. Tracing showed pidfd_getfd() on the exporter's dxgresource descriptor failing with EPERM under guest Yama policy. A targeted PR_SET_PTRACER for the verified consumer PID allowed import.

The opt-in Options::allow_peer_ptrace is off by default and scoped to setup. It is a process-wide permission that can let the consumer and descendants inspect or modify producer memory, subject to other OS checks. It is not CUDA-specific. MemLink does not disable Yama, use PR_SET_PTRACER_ANY, or require root. Revocation errors are reported. Additional local notes are kept in the gitignored file bench/results/debugging.local.md.

## Evidence and limits

The RTX 4060 WSL2 path passed real Host and depth-one/depth-two Event IPC payload tests with the opt-in. The 280-session [pipeline report](../bench/results/pipeline.md) found higher depth-two submission throughput for small/medium payloads, but slightly lower 64 MiB completion throughput than depth one. A focused size sweep did not identify a stable 16 MiB peak. Nsight showed fill/verify overlap in one large-payload depth-two trace, not in the smaller traces. The result is workload-dependent; logical throughput is not PCIe bandwidth, and two slots do not guarantee overlap.

CPU protocol tests, same-process ordering tests, event-only cross-process tests, and combined WSL2 payload tests cover different parts of the system. Native Linux combined correctness, cleanup, and same-environment IPC performance remain the release gate. A native RTX 4060 is sufficient; A100 is optional.

## Final local checks

Public options are checked before producer allocation or consumer connect; direct C++ tests cover invalid depths, mode combinations, timeouts, limits, and allocation rounding. Depth-two fault fixtures verified cleanup after first- and second-event import failures, including a real mapped allocation and valid first ready event. Two hundred zero-message depth-two sessions and all four GPU modes passed on WSL2. CPU protocol/supervisor tests passed ASan/UBSan; Compute Sanitizer memcheck passed one small same-process event workload. These checks do not replace native Linux validation.

The control plane remains Unix sockets. Shared-memory queues and futex strategies were not added: they would add another cross-process state machine, and there is not yet a focused measurement showing socket control is the limiting cost. Reconsider only after measuring that cost independently. Nsight API summaries are included with the pipeline results; raw traces remain in the ignored local build tree, and no UI screenshot is included.
