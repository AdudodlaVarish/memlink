#!/usr/bin/env python3
"""Measure verified, ACK-completed GpuLink and host-staged handoffs."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

from run_pair import interrupt_on_term, run_pair

ROOT = Path(__file__).resolve().parents[1]
SIZES = [4 << 10, 64 << 10, 1 << 20, 16 << 20, 64 << 20]


def command(*args):
    try:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=5)
        return (result.stdout or result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)


def environment(build_dir):
    settings = {}
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        keys = ("CMAKE_BUILD_TYPE", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CUDA_COMPILER",
                "CMAKE_CUDA_HOST_COMPILER", "CMAKE_CXX_COMPILER")
        for line in cache.read_text().splitlines():
            lhs, separator, value = line.partition("=")
            key = lhs.partition(":")[0]
            if separator and key in keys:
                settings[key] = value
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "system": platform.system(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "distribution": platform.freedesktop_os_release().get("PRETTY_NAME", ""),
        "gpu": command("nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                       "--format=csv"),
        "toolkit": command(settings.get("CMAKE_CUDA_COMPILER", "nvcc"), "--version"),
        "host_compiler": command(settings.get("CMAKE_CXX_COMPILER", "c++"), "--version"),
        "cmake": settings,
        "commit": command("git", "rev-parse", "HEAD"),
        "dirty": bool(command("git", "status", "--porcelain", "--untracked-files=no")),
    }


def measurements(result, count, warmup):
    if not result.ok:
        return {}
    fields = {"setup_ns": [], "elapsed_ns": [], "sample_ns": []}
    for line in result.producer_log.splitlines():
        key, _, value = line.partition(" ")
        if key in fields:
            fields[key].append(int(value))
    setup, elapsed, samples = (fields[key] for key in ("setup_ns", "elapsed_ns", "sample_ns"))
    if (len(setup) != 1 or len(elapsed) != 1 or len(samples) != count or
            elapsed[0] <= 0 or sum(samples) > elapsed[0] or any(sample <= 0 for sample in samples) or
            f"verified {count + warmup} messages" not in result.consumer_log.splitlines()):
        result.problem = "worker output did not confirm the measured workload"
        return {}
    return {"setup_ns": setup[0], "elapsed_ns": elapsed[0], "sample_ns": samples}


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def report(runs, sizes):
    print(f"{'bytes':>10} {'mode':>7} {'samples':>8} {'p50 µs':>10} {'p95 µs':>10}"
          f" {'GiB/s':>10} {'setup ms':>10}  correctness")
    for size in sizes:
        for mode in ("ipc", "staged"):
            group = [run for run in runs if run["bytes"] == size and run["mode"] == mode]
            passed = [run for run in group if "sample_ns" in run]
            if not passed:
                print(f"{size:>10} {mode:>7} {0:>8} {'-':>10} {'-':>10}"
                      f" {'-':>10} {'-':>10}  FAILED {len(group)}/{len(group)}")
                continue
            samples = [sample for run in passed for sample in run["sample_ns"]]
            elapsed = sum(run["elapsed_ns"] for run in passed)
            setup = percentile([run["setup_ns"] for run in passed], 0.5)
            gib_per_s = size * len(samples) * 1e9 / elapsed / (1 << 30)
            failed = len(group) - len(passed)
            status = f"FAILED {failed}/{len(group)}" if failed else "PASS"
            print(f"{size:>10} {mode:>7} {len(samples):>8}"
                  f" {percentile(samples, 0.5) / 1000:>10.2f}"
                  f" {percentile(samples, 0.95) / 1000:>10.2f}"
                  f" {gib_per_s:>10.2f} {setup / 1e6:>10.2f}  {status}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES, metavar="BYTES")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--allow-peer-ptrace", action="store_true",
                        help="temporarily allow the trusted consumer to ptrace the producer in IPC runs")
    args = parser.parse_args()
    if (not 1 <= args.count <= 1000000 or not 0 <= args.warmup <= 1000000 or
            args.repeats <= 0 or any(not 1 <= size <= 256 << 20 for size in args.sizes)):
        parser.error("require positive repeats, count in 1..1000000, warmup in 0..1000000, "
                     "and sizes in 1..268435456 bytes")

    interrupt_on_term()
    build_dir = args.build_dir.resolve()
    runs = []
    data = {
        "environment": environment(build_dir),
        "parameters": {"sizes": args.sizes, "device": args.device, "count": args.count,
                       "warmup": args.warmup, "repeats": args.repeats,
                       "allow_peer_ptrace": args.allow_peer_ptrace,
                       "producer_generation": "kernel writes directly into each mode's device buffer"},
        "runs": runs,
    }
    for size in args.sizes:
        for repeat in range(1, args.repeats + 1):
            modes = ("ipc", "staged") if repeat % 2 else ("staged", "ipc")
            for mode in modes:
                result = run_pair(build_dir, size=size, count=args.count, warmup=args.warmup,
                                  device=args.device, timings=True, staged=mode == "staged",
                                  allow_peer_ptrace=args.allow_peer_ptrace and mode == "ipc",
                                  timeout_ms=10000, limit=60)
                timed = measurements(result, args.count, args.warmup)
                logs = asdict(result)
                if timed:
                    logs["producer_log"] = "\n".join(line for line in result.producer_log.splitlines()
                                                     if not line.startswith("sample_ns "))
                runs.append({"bytes": size, "mode": mode, "repeat": repeat, **logs, **timed})

    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    report(runs, args.sizes)
    print(f"Raw runs and environment saved to {args.output}")
    return 0 if all("sample_ns" in run for run in runs) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
