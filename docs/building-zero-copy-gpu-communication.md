# MemLink design notes

MemLink shares one producer-owned GPU allocation with one consumer process. CUDA contexts have separate address spaces, so the consumer imports an opaque CUDA IPC handle and uses its own mapped pointer. A Unix socket carries setup, lengths, sequence numbers, acknowledgments, and shutdown. The staged baseline sends payloads through pinned host memory.

## Synchronization and ownership

Host mode synchronizes each stream before READY/ACK. Event mode uses a producer-owned ready event and consumer-owned done event:

~~~text
write(N) → ready(N) → read(N) → done(N) → write(N+1)
~~~

READY/ACK confirm event record submission, not completion. Each wait captures the current recording. The consumer queues its ready wait before ACK permits the next ready record. The producer queues its done wait before READY permits the next done record. Sequence numbers identify generations. One message may be outstanding; event mode requires one fixed explicit non-default stream per endpoint. Default streams and graph capture are unsupported. Socket calls, setup, wait(), and close() can block.

The producer owns memory and ready; the consumer owns done. On close, the producer drains and closes its done import before FIN. The consumer drains, closes its ready and memory imports, destroys done, then sends CLOSED. ERROR, EOF, and timeout do not prove release. The supervisor bounds cleanup and reaps both workers; forced termination abandons the session.

## WSL2 memory import

Memory IPC initially failed with cudaErrorInvalidResourceHandle, including in NVIDIA's simpleIPC sample. Tracing showed pidfd_getfd() on the exporter's dxgresource descriptor failing with EPERM under guest Yama policy. A targeted PR_SET_PTRACER for the verified consumer PID allowed import.

The opt-in Options::allow_peer_ptrace is off by default and scoped to setup. It is a process-wide permission that can let the consumer and descendants inspect or modify producer memory, subject to other OS checks. It is not CUDA-specific. MemLink does not disable Yama, use PR_SET_PTRACER_ANY, or require root. Revocation errors are reported. Additional local notes are kept in the gitignored file bench/results/debugging.local.md.

## Evidence and limits

The RTX 4060 WSL2 path passed real Host and Event IPC payload tests with the opt-in. In the 210-run [benchmark](../bench/results/end-to-end.md), events reduced submission time; completion gains varied. At 64 MiB, submission/completion was 14.7/154.8 ms for events and 186.7/187.3 ms for Host IPC. These workload-specific logical-throughput results are not PCIe bandwidth claims.

CPU protocol tests, same-process ordering tests, event-only cross-process tests, and combined WSL2 payload tests cover different parts of the system. Native Linux combined correctness, cleanup, and same-environment IPC performance remain the release gate. A native RTX 4060 is sufficient; A100 is optional.
