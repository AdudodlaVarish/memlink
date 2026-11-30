#!/usr/bin/env python3
"""Check process ownership, reap ordering, and private-directory cleanup without CUDA."""

import argparse
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from run_pair import run_pair


def worker():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--supervisor-fd", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--events", action="store_true")
    args, _ = parser.parse_known_args()
    directory = args.socket.parent
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    print(directory, flush=True)
    if args.events:
        print(f"worker {os.getpid()}", flush=True)
        with socket.socket(fileno=args.supervisor_fd) as gate:
            if args.count == 1:
                gate.sendall(b"!")
            signal.pause()
        return
    if args.supervisor_fd is None:
        (directory / "importer.pid").write_text(str(os.getpid()))
        signal.pause()
        return

    importer = directory / "importer.pid"
    while not importer.exists():
        time.sleep(0.01)
    with socket.socket(fileno=args.supervisor_fd) as gate:
        if args.count == 1:
            gate.sendall(b"!")
        assert gate.recv(1) == b"R"
    pid = int(importer.read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print("importer reaped before exporter released")
        sys.exit(11)
    raise RuntimeError("importer was still alive when the exporter was released")


def main():
    with tempfile.TemporaryDirectory() as folder:
        for role in ("producer", "consumer"):
            (Path(folder) / role).symlink_to(Path(__file__).resolve())
        sentinel = subprocess.Popen(["sleep", "10"])
        try:
            for count, reason in ((1, "export closure could not be confirmed"),
                                  (2, "workers exceeded the deadline")):
                result = run_pair(folder, size=1, count=count, limit=0.6 if count == 2 else 4)
                assert not result.ok and result.problem == reason, result
                assert result.producer_status == 11, result
                assert result.consumer_status == -signal.SIGTERM, result
                assert "importer reaped before exporter released" in result.producer_log, result
                assert not Path(result.producer_log.splitlines()[0]).exists(), result
            for depth in (1, 2):
                for count, reason in ((1, "export closure could not be confirmed"),
                                      (2, "workers exceeded the deadline")):
                    result = run_pair(folder, size=1, count=count, events=True,
                                      queue_depth=depth, limit=0.6 if count == 2 else 4)
                    assert not result.ok and result.problem == reason, result
                    assert result.producer_status == result.consumer_status == -signal.SIGTERM, result
                    for log in (result.producer_log, result.consumer_log):
                        directory, worker = log.splitlines()
                        assert not Path(directory).exists(), result
                        try:
                            os.kill(int(worker.split()[1]), 0)
                        except ProcessLookupError:
                            pass
                        else:
                            raise RuntimeError(f"worker was still alive after abandonment: {worker}")
            assert sentinel.poll() is None
        finally:
            sentinel.terminate()
            sentinel.wait()


if __name__ == "__main__":
    if Path(sys.argv[0]).name in {"producer", "consumer"}:
        worker()
    else:
        main()
