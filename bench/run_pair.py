#!/usr/bin/env python3
"""Launch independent workers in a private socket directory."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time


@dataclass
class Run:
    producer_status: int
    consumer_status: int
    producer_log: str
    consumer_log: str
    problem: str

    @property
    def ok(self):
        return self.producer_status == self.consumer_status == 0 and not self.problem


def stop(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=2)


def read_log(log):
    log.seek(0)
    return log.read().decode(errors="replace")


def run_workers(producer_cmd, consumer_cmd, limit, *, bidirectional=False):
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("worker deadline must be finite and positive")
    producer = consumer = None
    problem = ""
    cutoff = time.monotonic() + limit
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryFile() as producer_log, tempfile.TemporaryFile() as consumer_log:
        parent.setblocking(False)
        try:
            producer = subprocess.Popen(
                [*producer_cmd, "--supervisor-fd", str(child.fileno())],
                pass_fds=(child.fileno(),), start_new_session=True,
                stdout=producer_log, stderr=subprocess.STDOUT,
            )
            consumer_fds = (child.fileno(),) if bidirectional else ()
            consumer_supervision = ["--supervisor-fd", str(child.fileno())] if bidirectional else []
            consumer = subprocess.Popen(
                [*consumer_cmd, *consumer_supervision], pass_fds=consumer_fds,
                start_new_session=True, stdout=consumer_log, stderr=subprocess.STDOUT,
            )
            child.close()
            grace = None
            while True:
                p_status, c_status = producer.poll(), consumer.poll()
                if p_status is not None and c_status is not None:
                    break
                if not bidirectional and p_status not in (0, None):
                    break
                try:
                    if parent.recv(1) == b"!":
                        problem = "export closure could not be confirmed"
                        if not bidirectional:
                            break
                        if grace is None:
                            grace = time.monotonic() + 0.3
                except (BlockingIOError, ConnectionResetError):
                    pass
                if bidirectional and grace is None and any(s not in (0, None) for s in (p_status, c_status)):
                    grace = time.monotonic() + 0.3
                if grace is not None:
                    cutoff = min(cutoff, grace)
                if not bidirectional and c_status not in (0, None):
                    # Give the exporter a brief chance to report the peer-side error.
                    cutoff = min(cutoff, time.monotonic() + 0.3)
                remaining = cutoff - time.monotonic()
                if remaining <= 0:
                    if not problem:
                        if bidirectional and grace is not None:
                            problem = "worker failed during event IPC"
                        else:
                            problem = "workers exceeded the deadline" if c_status in (0, None) else "consumer failed"
                    break
                time.sleep(min(0.01, remaining))
        finally:
            if bidirectional:
                # Neither worker can prove release by exiting first on a failed session.
                for worker in (producer, consumer):
                    if worker is not None and worker.poll() is None:
                        worker.terminate()
                stop(consumer)
                stop(producer)
            else:
                # A reaped importer is required before releasing an uncertain exporter.
                stop(consumer)
            if not bidirectional and producer is not None and producer.poll() is None:
                try:
                    parent.send(b"R")
                except (BrokenPipeError, ConnectionResetError, BlockingIOError):
                    pass
                try:
                    producer.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    stop(producer)
        return Run(producer.returncode, consumer.returncode, read_log(producer_log),
                   read_log(consumer_log), problem)


def run_pair(build_dir, *, size, count, warmup=0, capacity=None, timeout_ms=5000,
             limit=30.0, delay_ms=0, device=0, consumer_device=None, timings=False, staged=False,
             allow_peer_ptrace=False, events=False, streaming=False, queue_depth=1):
    if staged and allow_peer_ptrace:
        raise ValueError("--allow-peer-ptrace requires CUDA IPC")
    if staged and events:
        raise ValueError("--staged and --events are mutually exclusive")
    if queue_depth not in (1, 2) or (queue_depth == 2 and not events):
        raise ValueError("queue depth 2 requires Event IPC; supported depths are 1 and 2")
    build_dir = Path(build_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="gpulink-", dir="/tmp") as path:
        sock = Path(path) / "channel.sock"
        common = ["--socket", str(sock), "--timeout-ms", str(timeout_ms)]
        producer = [str(build_dir / "producer"), *common, "--device", str(device),
                    "--bytes", str(size), "--count", str(count), "--warmup", str(warmup)]
        consumer = [str(build_dir / "consumer"), *common, "--device",
                    str(device if consumer_device is None else consumer_device),
                    "--delay-ms", str(delay_ms), "--count", str(count), "--warmup", str(warmup)]
        if staged:
            producer += ["--staged"]
            consumer += ["--staged"]
        if events:
            producer += ["--events"]
            consumer += ["--events"]
        if events and queue_depth == 2:
            producer += ["--queue-depth", "2"]
            consumer += ["--queue-depth", "2"]
        if allow_peer_ptrace:
            producer += ["--allow-peer-ptrace"]
        if capacity is not None:
            producer += ["--capacity", str(capacity)]
        if timings:
            producer += ["--timings"]
            consumer += ["--timings"]
        if streaming:
            producer += ["--streaming"]
        result = run_workers(producer, consumer, limit, bidirectional=events)
        if result.ok and sock.exists():
            result.problem = "worker left its socket pathname after orderly shutdown"
        return result


def show(result):
    for role in ("producer", "consumer"):
        status = getattr(result, role + "_status")
        log = getattr(result, role + "_log")
        print(f"{role} exited {status}", file=sys.stderr)
        if log:
            print(log, end="", file=sys.stderr if status else sys.stdout)
    if result.problem:
        print(result.problem, file=sys.stderr)


def interrupt_on_term():
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--bytes", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--deadline", type=float, default=30.0)
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--staged", action="store_true")
    transport.add_argument("--events", action="store_true", help="use experimental CUDA IPC events")
    parser.add_argument("--queue-depth", type=int, choices=(1, 2), default=1,
                        help="Event IPC slot count (depth 1 is the default)")
    parser.add_argument("--allow-peer-ptrace", action="store_true",
                        help="temporarily allow the trusted CUDA IPC consumer to ptrace the producer")
    args = parser.parse_args()
    interrupt_on_term()
    try:
        result = run_pair(args.build_dir, size=args.bytes, count=args.count,
                          capacity=args.capacity, device=args.device, timeout_ms=args.timeout_ms,
                          limit=args.deadline, staged=args.staged, allow_peer_ptrace=args.allow_peer_ptrace,
                          events=args.events, queue_depth=args.queue_depth)
        show(result)
        return 0 if result.ok else 1
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
