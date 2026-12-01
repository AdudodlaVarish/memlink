# MemLink

A bounded CUDA channel for two trusted processes on one host and GPU. Unix sockets carry control messages; IPC modes share GPU memory. Host-staged mode is the comparison baseline.

~~~mermaid
flowchart LR
  P[Producer] -->|fill + ready event| G[Shared GPU slots]
  G -->|ready wait + verify| C[Consumer]
  P <-->|setup, READY, ACK, shutdown| S[Unix socket]
  C <-->|setup, READY, ACK, shutdown| S
~~~

## Build and run

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
python3 bench/run_pair.py --allow-peer-ptrace
~~~

Use `--staged` for host staging and `--events` for Event IPC. Event IPC defaults to one slot; opt into two slots with `--events --queue-depth 2`.

## API and limits

The default is synchronous Host mode. Event mode requires `acquire(stream)` and `receive(stream)` on one fixed, explicit non-default stream per endpoint. Depth two is Event IPC only and allocates two aligned slots with two ready/done event pairs. It allows GPU work on different slots to be scheduled independently; it does not guarantee kernel overlap. ACKs release logical credits, not GPU completion. Views expire at publish/release. Socket I/O, backpressure, `wait()`, setup, and close() may block.

The channel supports one producer, one consumer, one allocation (one or two slots), and one physical GPU. Processes must be trusted and same-user. On this WSL2 setup, `--allow-peer-ptrace` is required for IPC. It is off by default and temporarily grants the named consumer process and descendants process-wide ptrace access to producer memory. Use only with a trusted peer. No system-wide policy changes are made.

Depth-one and depth-two Event IPC passed combined payload tests on this WSL2 RTX 4060 using the opt-in workaround. Native Linux correctness and performance remain release gates. See the [technical notes](docs/building-zero-copy-gpu-communication.md) and [pipeline results](bench/results/pipeline.md).

## Validation and benchmark

~~~sh
cmake -S . -B build-cpu -DGPULINK_WITH_CUDA=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
ctest --test-dir build --output-on-failure
python3 tests/gpu_integration.py --staged
python3 tests/gpu_integration.py --allow-peer-ptrace
python3 tests/gpu_integration.py --events --allow-peer-ptrace
python3 tests/gpu_integration.py --events --queue-depth 2 --allow-peer-ptrace
python3 bench/benchmark.py --queue-depths 1 2 --allow-peer-ptrace --output build/pipeline.json
~~~

The benchmark compares staged, Host IPC, Event IPC depth one, and Event IPC depth two with the same fill and cumulative verification work. Defaults are 20 warm-up, 200 measured messages, five repeats, and both completion-latency and streaming runs. See the [historical depth-one results](bench/results/end-to-end.md) and [pipeline results](bench/results/pipeline.md).

In the local streaming matrix, Event depth two reached 11.51 GiB/s at 1 MiB and 89.57 GiB/s at 16 MiB, versus 6.33 and 80.01 for depth one. At 64 MiB it measured 79.06 versus 81.66 GiB/s.

![Measured logical throughput by mode and depth](bench/results/pipeline-throughput.svg)

Quick demo: run a small verified comparison and save the raw output.

~~~sh
python3 bench/benchmark.py --modes staged host events --queue-depths 1 2 \
  --sizes 4096 1048576 --count 20 --warmup 3 --repeats 1 \
  --allow-peer-ptrace --output build/demo.json
~~~

The control plane is still Unix sockets; shared-memory queues are not implemented. Native Linux validation is deferred.
