# Public API

This is a concise reference to [`include/gpulink.hpp`](../include/gpulink.hpp). The runnable CUDA example kernels and stream setup are in [producer.cu](../examples/producer.cu) and [consumer.cu](../examples/consumer.cu).

## Options

| Field | Default | Meaning |
| --- | --- | --- |
| `sync_mode` | `SyncMode::Host` | `Host` waits for stream completion before protocol handoff. `IpcEvents` records reusable interprocess events and submits GPU stream dependencies. |
| `queue_depth` | `1` | One or two logical slots. Depth two requires `IpcEvents`; producer and consumer options must match. |
| `timeout` | 5000 ms | Deadline for socket/control operations. It cannot cancel a blocked CUDA call. |
| `max_capacity_bytes` | 256 MiB | Maximum logical payload capacity per slot. |
| `max_allocation_bytes` | 256 MiB | Maximum rounded exported allocation. Depth two consumes space for both aligned slots. |
| `allow_peer_ptrace` | `false` | Producer-only opt-in to the scoped trusted-peer setup workaround. It is process-wide OS permission, not CUDA permission. |

Options and capacity are validated before producer GPU allocation or consumer socket connection. Event mode is experimental and has no silent fallback.

## Producer

Construct with a private socket path, per-slot capacity, CUDA device ID, and options. `accept()` blocks for a peer and completes resource setup. Host mode uses `acquire()`; event mode requires `acquire(stream)`. The returned `Buffer` is a GPU pointer for ordered GPU work, never CPU dereference. `publish(bytes, stream)` ends that write lease. `wait()` establishes completion of all published work so far. `close()` performs the orderly drain and resource-release handshake.

```cpp
gpulink::Options options;
options.sync_mode = gpulink::SyncMode::IpcEvents;
options.queue_depth = 2;
gpulink::Producer producer(socket_path, capacity, device, options);
producer.accept();

for (unsigned seq = 1; seq <= count; ++seq) {
    auto buffer = producer.acquire(stream);
    fill<<<grid, block, 0, stream>>>(buffer.data, bytes, seq); // example kernel
    producer.publish(bytes, stream);
}
producer.wait();
producer.close();
```

In Host mode, use `acquire()`; `publish(bytes, stream)` keeps its existing signature. Stream creation and kernel error checks are shown in the linked runnable example.

## Consumer

Construct with the same socket path, CUDA device ID, and matching options. Host mode uses `receive()`; Event IPC requires `receive(stream)`. `receive()` returns a borrowed `Message` or an empty optional after FIN. Enqueue reads before `release(stream)`. Call `close()` after FIN to finish cleanup.

```cpp
gpulink::Consumer consumer(socket_path, device, options);
while (auto message = consumer.receive(stream)) {
    verify<<<grid, block, 0, stream>>>(message->data, message->bytes,
                                      message->sequence, mismatch); // example kernel
    consumer.release(stream);
}
consumer.close();
```

## Types, ordering, and failures

- `Buffer { data, capacity_bytes }` is a producer write view. It expires at `publish()`.
- `Message { data, bytes, sequence }` is a consumer read-only view. It expires at `release()`; its pointer is GPU memory.
- `ProducerMetrics` reports acquire-side ACK wait count, total and longest wait duration, full-credit acquire count, maximum unacknowledged logical messages, per-slot capacity/stride, rounded allocation size, queue depth, and local CUDA event-object count. ACK wait time measures control-plane waiting, not GPU completion.
- Each endpoint is single-threaded. Event IPC binds to one fixed explicit non-default stream on the selected device; keep that stream and its CUDA context alive through close. Default streams, stream changes, and graph capture are unsupported.
- CUDA event record submission is not event completion. Event waits order later work in the bound stream. Queue depth bounds logical credits, not every GPU operation already submitted.
- Host publish/release synchronize the stream. Event publish/release enqueue event records without a host stream synchronization, but socket operations, setup, backpressure in acquire/receive, `wait()`, and cleanup can block.
- On protocol, socket, or CUDA errors the session is failed; it is not resumed. `export_pending()` means a peer may still hold an imported reference to a resource owned by this endpoint. Do not destroy an exposed export while it is pending. The launcher/supervisor must stop and reap the peer on uncertain cleanup. EOF, ERROR, and timeout alone do not prove release; arbitrary driver failures are not recoverable by this API.

The [design notes](building-zero-copy-gpu-communication.md) explain event generations, ownership proofs, and WSL2 compatibility in more detail.
