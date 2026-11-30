# MemLink

A single-buffer CUDA IPC channel for two trusted processes on one host and GPU. Unix sockets carry control messages; IPC modes keep payloads in GPU memory. Host-staged mode is the comparison baseline.

## Build and run

~~~sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
python3 bench/run_pair.py --allow-peer-ptrace
~~~

Use --staged for host staging and --events for experimental event IPC.

## API and limits

The default is synchronous Host mode. Event mode uses Options::sync_mode = SyncMode::IpcEvents and requires acquire(stream) and receive(stream) on one fixed, explicit non-default stream per endpoint. Submit all buffer work to that stream. Views expire at publish/release. Socket I/O, wait(), setup, and close() may block.

The channel supports one producer, one consumer, one allocation, one logical message in flight, and one physical GPU. Processes must be trusted and same-user. On this WSL2 setup, --allow-peer-ptrace is required for IPC. It is off by default and temporarily grants the named consumer process and descendants process-wide ptrace access to producer memory. Use only with a trusted peer. No system-wide policy changes are made.

Event IPC passed combined payload tests on this WSL2 RTX 4060. Native Linux correctness and performance remain release gates. See the [technical notes](docs/building-zero-copy-gpu-communication.md).

## Validation and benchmark

~~~sh
cmake -S . -B build-cpu -DGPULINK_WITH_CUDA=OFF
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
ctest --test-dir build --output-on-failure
python3 tests/gpu_integration.py --staged
python3 tests/gpu_integration.py --allow-peer-ptrace
python3 tests/gpu_integration.py --events --allow-peer-ptrace
python3 bench/benchmark.py --allow-peer-ptrace --output build/end-to-end.json
~~~

The benchmark compares all three modes with the same fill and cumulative verification work. Defaults are 20 warm-up, 200 measured messages, five repeats, and both completion-latency and streaming runs. See the [results](bench/results/end-to-end.md) and [raw data](bench/results/rtx4060-wsl2-end-to-end.json).
