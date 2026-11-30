#!/usr/bin/env python3
"""Run standalone CUDA IPC capability checks in independently launched processes."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time


def probe(binary, mode, count, device, deadline, allow_peer_ptrace=False, delay_ms=0):
    event_protocol = mode in ("protocol", "bad-ack")
    allow_peer_ptrace = allow_peer_ptrace and mode in ("memory", "combined")
    left, right = socket.socketpair(type=socket.SOCK_STREAM if event_protocol else socket.SOCK_SEQPACKET)
    if event_protocol:
        left.setblocking(False)
        right.setblocking(False)
    workers = {}
    reason = None
    failure_cutoff = None
    with left, right, tempfile.TemporaryFile() as producer_log, tempfile.TemporaryFile() as consumer_log:
        logs = {"consumer": consumer_log, "producer": producer_log}
        try:
            for role, peer in (("consumer", right), ("producer", left)):
                command = [str(binary), role, mode, str(count), str(device)]
                if event_protocol:
                    command.append(str(delay_ms))
                elif role == "producer" and allow_peer_ptrace:
                    command.append(str(workers["consumer"].pid))
                workers[role] = subprocess.Popen(
                    command, stdin=peer, stdout=subprocess.PIPE, stderr=logs[role],
                    text=True, start_new_session=True,
                )
            left.close()
            right.close()
            cutoff = time.monotonic() + deadline
            while any(worker.poll() is None for worker in workers.values()):
                now = time.monotonic()
                if failure_cutoff is None and any(
                    worker.poll() not in (None, 0) or os.fstat(logs[role].fileno()).st_size
                    for role, worker in workers.items()
                ):
                    failure_cutoff = now + 0.5
                if now >= cutoff or (failure_cutoff is not None and now >= failure_cutoff):
                    reason = "worker failure during IPC probe" if failure_cutoff is not None else "deadline exceeded"
                    break
                time.sleep(0.01)
        finally:
            # Stop both workers before reaping either on a failed session.
            for worker in workers.values():
                if worker.poll() is None:
                    worker.kill()
            for worker in workers.values():
                worker.wait(timeout=2)

        result = {"mode": mode, "count": count, "allow_peer_ptrace": allow_peer_ptrace,
                  "problem": reason}
        for role, log in logs.items():
            stdout, _ = workers[role].communicate(timeout=2)
            log.seek(0)
            result[role] = {
                "status": workers[role].returncode,
                "stdout": stdout,
                "stderr": log.read().decode(errors="replace"),
            }
        result["ok"] = reason is None and all(worker.returncode == 0 for worker in workers.values())
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--mode", choices=("memory", "events", "combined", "protocol", "bad-ack"))
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--deadline", type=float, default=60)
    parser.add_argument("--delay-ms", type=int, default=0, help="delay the first v2 ACK")
    parser.add_argument("--allow-peer-ptrace", action="store_true",
                        help="temporarily allow the trusted consumer to ptrace the memory exporter")
    args = parser.parse_args()
    if not 0 <= args.count <= 1000000 or not math.isfinite(args.deadline) or args.deadline <= 0:
        parser.error("require a count in 0..1000000 and a finite positive deadline")
    if not 0 <= args.delay_ms < 5000 or (args.delay_ms and args.mode not in ("protocol", "bad-ack")):
        parser.error("--delay-ms requires the v2 fixture and must be below 5000")
    binary = args.build_dir.resolve() / "cuda_event_probe"
    if not binary.is_file():
        parser.error(f"build the cuda_event_probe target first ({binary})")
    modes = (args.mode,) if args.mode else ("memory", "events", "combined")
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        results = [probe(binary, mode, args.count, args.device, args.deadline,
                         args.allow_peer_ptrace, args.delay_ms)
                   for mode in modes]
    except KeyboardInterrupt:
        return 130
    print(json.dumps(results, indent=2))
    return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
