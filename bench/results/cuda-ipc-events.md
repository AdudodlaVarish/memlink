# Event IPC validation

Event mode records producer-ready and consumer-done events. READY/ACK confirm record submission, not GPU completion. Sequence numbers protect event reuse. The fixed-stream, one-message contract preserves write → read → reuse ordering. See the [protocol and lifetime notes](../../docs/building-zero-copy-gpu-communication.md).

## Local checks

RTX 4060 Laptop GPU, WSL2, CUDA 13.4.92, driver 616.92, Release sm_89.

- CPU protocol/supervisor tests passed, including malformed frames and bounded worker cleanup.
- Same-process CUDA tests verified 10,000 payloads and detected early-read and early-overwrite controls.
- Two-process event-only tests passed 10,000 exchanges and zero-message close.
- Host and event IPC shared-payload tests passed with --allow-peer-ptrace, including 10,000 odd-sized messages and 256 MiB payloads. Staged tests passed.
- Compute Sanitizer reported no memcheck errors in a limited 20-message same-process run.
- Native Linux shared-payload correctness and IPC performance remain release gates.

An earlier same-process benchmark found lower event submission time at all four sizes, but slower completion at 4 KiB and 1 MiB. Its 48 runs and raw samples are in [the event-sync data](rtx4060-wsl2-event-sync.json). Current cross-process results are in the [end-to-end report](end-to-end.md).
