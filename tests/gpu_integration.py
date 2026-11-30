#!/usr/bin/env python3
"""Exercise the real CUDA workers. IPC import failure fails the IPC run."""

import argparse
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from benchmark import measurements
from run_pair import interrupt_on_term, run_pair, show


def expect_failure(result, role, message):
    if result.ok or getattr(result, role + "_status") == 0 or message not in getattr(result, role + "_log"):
        show(result)
        raise RuntimeError(f"{role} did not report {message!r}")


def recv_exact(peer, size):
    data = bytearray()
    while len(data) < size:
        chunk = peer.recv(size - len(data))
        if not chunk:
            raise RuntimeError("fake peer received a truncated control frame")
        data.extend(chunk)
    return data


def wrong_uuid(build_dir, device, staged):
    with tempfile.TemporaryDirectory(prefix="gpulink-test-", dir="/tmp") as directory:
        path = str(Path(directory) / "channel.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(path)
            server.listen(1)
            server.settimeout(5)
            cmd = [str(build_dir / "consumer"), "--socket", path, "--device", str(device)]
            if staged:
                cmd.append("--staged")
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as worker:
                try:
                    peer, _ = server.accept()
                    with peer:
                        peer.settimeout(5)
                        hello = struct.pack("!Q", 4096) + bytes(16 if staged else 80)
                        peer.sendall(struct.pack("!BBH", 1, 1, len(hello)) + hello)
                        version, kind, size = struct.unpack("!BBH", recv_exact(peer, 4))
                        if (version, kind) != (1, 6) or size > 256:
                            raise RuntimeError("expected CLOSED after refusing mismatched UUID")
                        message = recv_exact(peer, size)
                        if b"device UUID differs" not in message:
                            raise RuntimeError(f"unexpected failure reply {message!r}")
                    log, _ = worker.communicate(timeout=5)
                    if worker.returncode == 0 or b"device UUID differs" not in log:
                        raise RuntimeError(f"worker did not report the device mismatch: {log!r}")
                finally:
                    if worker.poll() is None:
                        worker.kill()
                        worker.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--device", type=int, default=0)
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--staged", action="store_true")
    transport.add_argument("--allow-peer-ptrace", action="store_true")
    parser.add_argument("--failure-only", action="store_true")
    args = parser.parse_args()
    interrupt_on_term()
    build_dir = args.build_dir.resolve()

    def run(**options):
        return run_pair(build_dir, device=args.device, staged=args.staged,
                        allow_peer_ptrace=args.allow_peer_ptrace, **options)

    expect_failure(run(size=17, capacity=16, count=1), "producer", "bytes <= capacity")
    expect_failure(run(size=1, capacity=0, count=1), "producer", "--capacity must be positive")
    expect_failure(run(size=1, capacity=(256 << 20) + 1, count=1), "producer", "logical capacity")
    expect_failure(run(size=1, count=1, consumer_device=2**31 - 1),
                   "consumer", "cudaErrorInvalidDevice")
    wrong_uuid(build_dir, args.device, args.staged)
    print("PASS invalid payload, capacity, CUDA device and physical device identity")

    if args.failure_only:
        return 0

    for size, capacity, count, delay in ((1, 4096, 2, 0), (4099, 4099, 100, 0),
                                         (4099, 4099, 4, 80), (256 << 20, 256 << 20, 2, 0),
                                         (4099, 4099, 10, 0)):
        result = run(size=size, capacity=capacity, count=count, delay_ms=delay,
                     timings=True, timeout_ms=10000, limit=30)
        timed = measurements(result, count, 0)
        if not timed:
            show(result)
            raise RuntimeError(f"GPU handoff failed for {size} bytes")
        if delay and min(timed["sample_ns"]) < delay * 1_000_000:
            raise RuntimeError("producer reported completion before the delayed consumer released")
        print(f"PASS {count} handoffs of {size} bytes with capacity {capacity}, delay {delay} ms")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
