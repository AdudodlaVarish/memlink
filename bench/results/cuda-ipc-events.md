# CUDA IPC event experiment

`Producer::publish()` and `Consumer::release()` call `cudaStreamSynchronize()` before sending READY and ACK. The standalone experiment tests whether two reusable CUDA events can replace those host waits while preserving the lifetime of one shared buffer.

## WSL2 memory import

On the RTX 4060 with CUDA 13.4.92 and Windows driver 616.92, the memory import failed with `cudaErrorInvalidResourceHandle`. The syscall trace showed Linux Yama denying CUDA's `pidfd_getfd` call with `EPERM`. With `--allow-peer-ptrace`, the producer temporarily authorizes the connected consumer and clears the permission when setup finishes or fails. The trace confirmed that the file descriptor import then succeeded and that the producer cleared the permission after both successful setup and a scripted refusal. [Yama](https://docs.kernel.org/admin-guide/LSM/Yama.html), [`pidfd_getfd` permissions](https://man7.org/linux/man-pages/man2/pidfd_getfd.2.html)

The synchronous MemLink suite passed with the opt-in, including a 256 MiB transfer. CPU and staged tests passed. The standalone two-stream test verified 10,000 payloads and detected a deliberately early read. The combined two-process probe with the opt-in verified all 10,000 payloads and passed zero-message teardown. [Synchronous and staged measurements](README.md)

## Reproduce the probe

Build with `BUILD_TESTING=ON`. Use `CMAKE_CUDA_ARCHITECTURES=80` for an A100. Run the native Linux probe with the same physical GPU visible to both workers.

```sh
cmake --build build --target cuda_event_probe
timeout 30s build/cuda_event_probe
python3 tests/cuda_ipc_probe.py --mode combined --count 0
python3 tests/cuda_ipc_probe.py --mode combined
```

On the tested WSL2 setup, add `--allow-peer-ptrace` to both Python commands for a trusted pair. The combined probe uses a wall-clock deadline and verifies every payload.

## Proposed library protocol

The producer records ready before READY. The consumer waits on that recording before reading, then records done before ACK. After ACK, the producer submits its done wait before reusing the slot. Each wait is submitted before the peer can record the next generation of the same event. The design uses one explicit stream per endpoint and one outstanding logical payload.

At shutdown the producer drains and destroys its imported done event before FIN. The consumer drains and closes its imported ready event and memory mapping before CLOSED. A disconnect alone provides no release certificate. Socket deadlines bound control I/O, and an external deadline detects a worker stuck in a CUDA drain. [CUDA event semantics](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html), [CUDA IPC lifetime](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__DEVICE.html)

Native Linux validation remains the gate for library integration. The asynchronous library path has no benchmark results yet. The eventual comparison needs per-message completion waits for latency and a final drain for streaming throughput. The single allocation still serializes each write, read and subsequent write.
