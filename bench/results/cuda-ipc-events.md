# CUDA IPC event experiment

`Producer::publish()` and `Consumer::release()` currently call `cudaStreamSynchronize()` before sending READY and ACK. The calling threads wait for the GPU even though the next GPU operation could depend directly on an event. The experiment tests whether two reusable events can remove those host waits while preserving the lifetime of one shared buffer.

## RTX 4060 Laptop GPU under WSL2

The release build targeted `sm_89` with CUDA 13.4.92 and driver 616.92. Both CPU tests and the staged GPU integration suite passed. The synchronous IPC suite passed its malformed-input checks and failed on the first valid handoff when `cudaIpcOpenMemHandle` returned `cudaErrorInvalidResourceHandle`. [Commands, worker statuses and diagnostics](rtx4060-wsl2-ipc-probes.json)

| Probe | Result |
| --- | --- |
| One process, two CUDA streams | All 10,000 payloads matched, including byte tails. The negative control detected a deliberately early read. |
| Two processes, events only | Both processes imported the peer event, reused both events for 10,000 record/wait exchanges, and shut down cleanly. Zero-message shutdown also passed. |
| Two processes, memory only | `cudaIpcOpenMemHandle` returned `cudaErrorInvalidResourceHandle`. |
| Two processes, memory and events | The same memory import failed before any payload was sent. |

The events-only run exposed a distinction that the combined test could not show. This WSL2 configuration can exchange CUDA IPC event handles and use them in both directions even though it rejects the shared allocation. The same-process test covers payload ordering. A combined run on native Linux is still required to exercise payload ordering across contexts.

Compute Sanitizer reported zero memcheck errors across the first 100 kernel launches in the same-process probe. The IPC probe driver reaped both workers and returned failure when its deadline expired. During a detected worker failure, it gives workers a short grace period to drain and close their imports. When export release remains uncertain, it stops the pair and abandons the session.

## Integration gate and invariants

Integration is gated on the combined probe passing on a supported native Linux GPU. Run zero-message teardown and then the full 10,000-payload probe on the same GPU UUID. The probe still uses its own test protocol. The library and benchmark entry points currently use the existing host-synchronous behavior.

The proposed library protocol requires the producer to record ready before sending READY. The consumer submits its ready wait before recording done and sending ACK. The producer receives ACK and inserts the done wait before enqueuing the next write. Each endpoint therefore submits the wait on the current event recording before the owner can replace that recording. A session uses one live explicit stream per endpoint and one outstanding logical payload.

For orderly shutdown the producer drains and releases its import of the done event before FIN. The consumer drains, destroys its imported ready event and closes the memory mapping before CLOSED. The producer can then free its exports. A disconnect alone gives neither side a release certificate. Socket deadlines bound control I/O. A separate wall-clock deadline is needed to detect a worker stuck in a CUDA drain. [CUDA event recording](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html), [CUDA IPC resource lifetime](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__DEVICE.html)

## Performance

There are no confirmed IPC latency or throughput samples from this machine. The existing WSL2 staged benchmark ranged from 0.01 to 2.83 logical GiB/s across 4 KiB to 64 MiB payloads. It provides a staged baseline only. Once combined IPC works, compare both IPC modes on the same GPU with equal verification work. Measure completion latency with a per-message producer wait, and streaming throughput with a final drain. The single allocation still serializes each GPU write, read and subsequent write. [Existing staged measurements](README.md)
