#!/usr/bin/env python3
"""Exercise the real CUDA workers. IPC import failure fails the IPC run."""

import argparse
import ctypes
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time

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


def wrong_uuid(build_dir, device, staged, events=False, queue_depth=1):
    with tempfile.TemporaryDirectory(prefix="gpulink-test-", dir="/tmp") as directory:
        path = str(Path(directory) / "channel.sock")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(path)
            server.listen(1)
            server.settimeout(5)
            cmd = [str(build_dir / "consumer"), "--socket", path, "--device", str(device)]
            if staged:
                cmd.append("--staged")
            if events:
                cmd.append("--events")
                if queue_depth == 2:
                    cmd += ["--queue-depth", "2"]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as worker:
                try:
                    peer, _ = server.accept()
                    with peer:
                        peer.settimeout(5)
                        if events and queue_depth == 2:
                            hello = (struct.pack("!QQB", 4096, 4096, 2) + bytes(16 + 64 + 128))
                        else:
                            hello = struct.pack("!Q", 4096) + bytes(16 if staged else 144 if events else 80)
                        version_num = 3 if events and queue_depth == 2 else 2 if events else 1
                        peer.sendall(struct.pack("!BBH", version_num, 1, len(hello)) + hello)
                        version, kind, size = struct.unpack("!BBH", recv_exact(peer, 4))
                        if events:
                            if (version, kind, size) != (version_num, 9, 0):
                                raise RuntimeError("expected RELEASED after refusing mismatched UUID")
                            version, kind, size = struct.unpack("!BBH", recv_exact(peer, 4))
                        if (version, kind) != ((version_num, 7) if events else (1, 6)) or size > 256:
                            raise RuntimeError("missing diagnostic after refusing mismatched UUID")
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


def rejected_done_handle(build_dir, device, queue_depth=1):
    with tempfile.TemporaryDirectory(prefix="gpulink-test-", dir="/tmp") as directory:
        path = Path(directory) / "channel.sock"
        cmd = [str(build_dir / "producer"), "--socket", str(path), "--device", str(device), "--events"]
        if queue_depth == 2:
            cmd += ["--queue-depth", "2"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as worker:
            try:
                deadline = time.monotonic() + 5
                while not path.is_socket():
                    if worker.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("producer did not start for the invalid done handle test")
                    time.sleep(0.01)
                with socket.socket(socket.AF_UNIX) as peer:
                    peer.settimeout(5)
                    peer.connect(str(path))
                    version_num = 3 if queue_depth == 2 else 2
                    hello_size = 225 if queue_depth == 2 else 152
                    opened_size = 128 if queue_depth == 2 else 64
                    if struct.unpack("!BBH", recv_exact(peer, 4)) != (version_num, 1, hello_size):
                        raise RuntimeError("invalid event HELLO")
                    recv_exact(peer, hello_size)
                    peer.sendall(struct.pack("!BBH", version_num, 2, opened_size) + bytes(opened_size))
                    if struct.unpack("!BBH", recv_exact(peer, 4)) != (version_num, 9, 0):
                        raise RuntimeError("producer did not certify that no done import remains")
                    version, kind, size = struct.unpack("!BBH", recv_exact(peer, 4))
                    if (version, kind) != (version_num, 7) or b"cudaIpcOpenEventHandle" not in recv_exact(peer, size):
                        raise RuntimeError("producer did not report the event import failure")
                    peer.sendall(struct.pack("!BBH", version_num, 9, 0))
                log, _ = worker.communicate(timeout=5)
                if worker.returncode != 1 or b"cudaIpcOpenEventHandle" not in log:
                    raise RuntimeError(f"producer failed to exit after bad done handle: {log!r}")
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait(timeout=5)


def rejected_second_done_handle(build_dir, device):
    """Import a real first done event, then reject the second and certify cleanup."""
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaSetDevice.argtypes = [ctypes.c_int]
    cudart.cudaEventCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cudart.cudaIpcGetEventHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cudart.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    event = ctypes.c_void_p()
    status = cudart.cudaSetDevice(device)
    if status == 0:
        status = cudart.cudaEventCreateWithFlags(ctypes.byref(event), 6)  # IPC | no timing
    if status != 0:
        raise RuntimeError(f"CUDA event fixture setup failed: CUDA status {status}")
    try:
        handle = ctypes.create_string_buffer(64)
        if cudart.cudaIpcGetEventHandle(handle, event) != 0:
            raise RuntimeError("cudaIpcGetEventHandle failed in partial-import fixture")
        with tempfile.TemporaryDirectory(prefix="gpulink-test-", dir="/tmp") as directory:
            path = Path(directory) / "channel.sock"
            cmd = [str(build_dir / "producer"), "--socket", str(path), "--device", str(device),
                   "--events", "--queue-depth", "2"]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as worker:
                try:
                    deadline = time.monotonic() + 5
                    while not path.is_socket():
                        if worker.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError("producer did not start for partial event import")
                        time.sleep(0.01)
                    with socket.socket(socket.AF_UNIX) as peer:
                        peer.settimeout(5)
                        peer.connect(str(path))
                        if struct.unpack("!BBH", recv_exact(peer, 4)) != (3, 1, 225):
                            raise RuntimeError("invalid depth-two HELLO")
                        recv_exact(peer, 225)
                        peer.sendall(struct.pack("!BBH", 3, 2, 128) + handle.raw + bytes(64))
                        if struct.unpack("!BBH", recv_exact(peer, 4)) != (3, 9, 0):
                            raise RuntimeError("first valid event import was not safely released")
                        version, kind, size = struct.unpack("!BBH", recv_exact(peer, 4))
                        diagnostic = recv_exact(peer, size)
                        if (version, kind) != (3, 7) or b"cudaIpcOpenEventHandle" not in diagnostic:
                            raise RuntimeError(f"unexpected second import failure: {diagnostic!r}")
                        peer.sendall(struct.pack("!BBH", 3, 9, 0))
                    log, _ = worker.communicate(timeout=5)
                    if worker.returncode != 1 or b"cudaIpcOpenEventHandle" not in log:
                        raise RuntimeError(f"producer did not exit after partial import: {log!r}")
                finally:
                    if worker.poll() is None:
                        worker.kill()
                        worker.wait(timeout=5)
    finally:
        cudart.cudaEventDestroy(event)


def rejected_ready_handle(build_dir, device, bad_slot):
    """Import a real mapping and, for slot one, ready zero before failing."""
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaSetDevice.argtypes = [ctypes.c_int]
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaEventCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    cudart.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaIpcGetEventHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cudart.cudaIpcGetMemHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    if cudart.cudaSetDevice(device) != 0:
        raise RuntimeError("cudaSetDevice failed in partial ready-import fixture")
    allocation = ctypes.c_void_p()
    event = ctypes.c_void_p()
    if cudart.cudaMalloc(ctypes.byref(allocation), 2 << 20) != 0:
        raise RuntimeError("cudaMalloc failed in partial ready-import fixture")
    authorized_pid = None
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        if cudart.cudaEventCreateWithFlags(ctypes.byref(event), 6) != 0:
            raise RuntimeError("cudaEventCreateWithFlags failed in partial ready-import fixture")
        memory_handle = ctypes.create_string_buffer(64)
        ready_handle = ctypes.create_string_buffer(64)
        if (cudart.cudaIpcGetMemHandle(memory_handle, allocation) != 0 or
                cudart.cudaIpcGetEventHandle(ready_handle, event) != 0):
            raise RuntimeError("CUDA IPC handle export failed in partial ready-import fixture")
        uuid_text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(device)],
            text=True, timeout=5).strip().removeprefix("GPU-")
        uuid = bytes.fromhex(uuid_text.replace("-", ""))
        with tempfile.TemporaryDirectory(prefix="gpulink-test-", dir="/tmp") as directory:
            path = str(Path(directory) / "channel.sock")
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(path)
                server.listen(1)
                server.settimeout(5)
                cmd = [str(build_dir / "consumer"), "--socket", path,
                       "--device", str(device), "--events", "--queue-depth", "2"]
                with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as worker:
                    try:
                        peer, _ = server.accept()
                        with peer:
                            peer.settimeout(5)
                            authorized_pid = struct.unpack("3i", peer.getsockopt(
                                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))[0]
                            if libc.prctl(0x59616d61, authorized_pid, 0, 0, 0) != 0:
                                raise OSError(ctypes.get_errno(), "PR_SET_PTRACER failed in fixture")
                            ready_handles = [bytes(64), bytes(64)]
                            ready_handles[1 - bad_slot] = ready_handle.raw
                            hello = (struct.pack("!QQB", 4096, 4096, 2) + uuid +
                                     memory_handle.raw + b"".join(ready_handles))
                            peer.sendall(struct.pack("!BBH", 3, 1, len(hello)) + hello)
                            if struct.unpack("!BBH", recv_exact(peer, 4)) != (3, 9, 0):
                                raise RuntimeError("consumer did not certify partial-import cleanup")
                            version, kind, size = struct.unpack("!BBH", recv_exact(peer, 4))
                            diagnostic = recv_exact(peer, size)
                            if (version, kind) != (3, 7) or b"cudaIpcOpenEventHandle" not in diagnostic:
                                raise RuntimeError(f"unexpected ready import failure: {diagnostic!r}")
                        log, _ = worker.communicate(timeout=5)
                        if worker.returncode == 0 or b"cudaIpcOpenEventHandle" not in log:
                            raise RuntimeError(f"consumer did not report partial import failure: {log!r}")
                    finally:
                        if worker.poll() is None:
                            worker.kill()
                            worker.wait(timeout=5)
    finally:
        if authorized_pid is not None and libc.prctl(0x59616d61, 0, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_PTRACER revoke failed in fixture")
        if event.value:
            cudart.cudaEventDestroy(event)
        cudart.cudaFree(allocation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--queue-depth", type=int, choices=(1, 2), default=1)
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--staged", action="store_true")
    transport.add_argument("--events", action="store_true")
    parser.add_argument("--allow-peer-ptrace", action="store_true")
    parser.add_argument("--expect-memory-import-failure", action="store_true")
    parser.add_argument("--failure-only", action="store_true")
    args = parser.parse_args()
    if args.staged and args.allow_peer_ptrace:
        parser.error("--allow-peer-ptrace requires CUDA IPC")
    if args.expect_memory_import_failure and (not args.events or args.allow_peer_ptrace):
        parser.error("expected memory import failure requires --events without --allow-peer-ptrace")
    if args.queue_depth == 2 and not args.events:
        parser.error("--queue-depth 2 requires --events")
    interrupt_on_term()
    build_dir = args.build_dir.resolve()

    def run(**options):
        return run_pair(build_dir, device=args.device, staged=args.staged,
                        allow_peer_ptrace=args.allow_peer_ptrace, events=args.events,
                        queue_depth=args.queue_depth, **options)

    if args.expect_memory_import_failure:
        result = run(size=1, count=1, limit=10)
        for role in ("producer", "consumer"):
            expect_failure(result, role, "cudaIpcOpenMemHandle: cudaErrorInvalidResourceHandle")
        if result.problem or (result.producer_status, result.consumer_status) != (1, 1):
            raise RuntimeError(f"unexpected termination after memory import rejection: {result}")
        print("PASS rejected memory import with both workers reaped")
        return 0

    expect_failure(run(size=17, capacity=16, count=1), "producer", "bytes <= capacity")
    expect_failure(run(size=1, capacity=0, count=1), "producer", "--capacity must be positive")
    expect_failure(run(size=1, capacity=(256 << 20) + 1, count=1), "producer", "logical capacity")
    expect_failure(run(size=1, count=1, consumer_device=2**31 - 1),
                   "consumer", "cudaErrorInvalidDevice")
    wrong_uuid(build_dir, args.device, args.staged, args.events, args.queue_depth)
    print("PASS invalid payload, capacity, CUDA device and physical device identity")
    if args.events:
        rejected_done_handle(build_dir, args.device)
        if args.queue_depth == 2:
            rejected_done_handle(build_dir, args.device, 2)
            rejected_second_done_handle(build_dir, args.device)
            rejected_ready_handle(build_dir, args.device, 0)
            rejected_ready_handle(build_dir, args.device, 1)
        print("PASS first/second event import failures and partial-resource cleanup")

    if args.failure_only:
        return 0

    if args.events:
        for size, count in ((1, 0), (1, 1), (4099, 2), (4099, 3),
                            (4099, 10000), (64 << 10, 32), (1 << 20, 16)):
            result = run(size=size, count=count, limit=30)
            if not result.ok or f"verified {count} messages" not in result.consumer_log.splitlines():
                show(result)
                raise RuntimeError(f"event IPC failed for {count} messages of {size} bytes")
            print(f"PASS streaming event IPC with {count} messages of {size} bytes")

    for size, capacity, count, delay in ((1, 4096, 2, 0), (4099, 4099, 100, 0),
                                         (4099, 4099, 4, 80), (256 << 20, 256 << 20, 2, 0),
                                         (4099, 4099, 10, 0)):
        if args.queue_depth == 2 and capacity == (256 << 20):
            continue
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
