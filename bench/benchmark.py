#!/usr/bin/env python3
"""Measure verified end-to-end MemLink handoffs across processes."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

from run_pair import interrupt_on_term, run_pair

ROOT = Path(__file__).resolve().parents[1]
SIZES = [4 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20]
MODES = ("staged", "host", "events")
POLICIES = ("latency", "streaming")
CPU_FIELDS = ("user_cpu_ns", "system_cpu_ns", "wall_ns")
TIMING_FIELDS = ("setup_ns", "submission_ns", "completion_ns", "shutdown_ns")
PIPELINE_FIELDS = ("queue_depth", "logical_capacity_bytes", "slot_stride_bytes", "allocation_bytes",
                   "event_count", "acquire_ack_waits", "acquire_ack_wait_ns",
                   "acquire_ack_wait_max_ns", "full_queue_acquires", "max_unacknowledged")
EXTRA_FIELDS = ("producer_stream_init_ns", "producer_resource_setup_ns", "handshake_ns",
                "consumer_stream_init_ns", "consumer_resource_setup_ns", "first_receive_ns",
                "producer_submission_user_cpu_ns", "producer_submission_system_cpu_ns",
                "producer_submission_wall_ns", "producer_completion_drain_user_cpu_ns",
                "producer_completion_drain_system_cpu_ns", "producer_completion_drain_wall_ns",
                "consumer_submission_user_cpu_ns", "consumer_submission_system_cpu_ns",
                "consumer_submission_wall_ns")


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
        "working_tree_status": command("git", "status", "--porcelain", "--untracked-files=all"),
        "dirty": bool(command("git", "status", "--porcelain", "--untracked-files=all")),
    }


def timing_fields(log, names):
    fields = {name: [] for name in names}
    for line in log.splitlines():
        key, _, value = line.partition(" ")
        if key in fields:
            fields[key].append(int(value))
    return fields


def measurements(result, count, warmup, streaming=False, event_mode=False):
    if not result.ok:
        return {}
    try:
        fields = timing_fields(result.producer_log, (*TIMING_FIELDS, "sample_ns"))
        samples = fields.pop("sample_ns")
        timed = {key: values[0] for key, values in fields.items() if len(values) == 1}
        if (len(timed) != len(TIMING_FIELDS) or not 0 < timed["submission_ns"] <= timed["completion_ns"] or
                timed["setup_ns"] <= 0 or timed["shutdown_ns"] <= 0 or
                len(samples) != (0 if streaming else count) or sum(samples) > timed["completion_ns"] or
                any(sample <= 0 for sample in samples) or
                f"sent {count + warmup} messages" not in result.producer_log.splitlines() or
                f"verified {count + warmup} messages" not in result.consumer_log.splitlines()):
            raise ValueError("bad timing or message count")
        for role in ("producer", "consumer"):
            cpu = timing_fields(getattr(result, role + "_log"), CPU_FIELDS)
            if any(len(values) != 1 or values[0] < 0 for values in cpu.values()) or cpu["wall_ns"][0] == 0:
                raise ValueError("bad process accounting")
            timed.update({f"{role}_{key}": values[0] for key, values in cpu.items()})
        producer_extra = timing_fields(result.producer_log, EXTRA_FIELDS)
        consumer_extra = timing_fields(result.consumer_log, EXTRA_FIELDS)
        for key in EXTRA_FIELDS:
            values = producer_extra[key] or consumer_extra[key]
            if len(values) == 1:
                timed[key] = values[0]
        if event_mode:
            pipeline = timing_fields(result.producer_log, PIPELINE_FIELDS)
            if any(len(values) != 1 or values[0] < 0 for values in pipeline.values()):
                raise ValueError("missing pipeline metrics")
            timed.update({key: values[0] for key, values in pipeline.items()})
    except ValueError:
        result.problem = "worker output did not confirm the measured workload"
        return {}
    timed["final_drain_ns"] = timed["completion_ns"] - timed["submission_ns"]
    return {**timed, "sample_ns": samples, "verified": True}


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def summarize(runs, parameters):
    summaries = []
    for size in parameters["sizes"]:
        for policy in parameters["benchmarks"]:
            for mode in parameters["modes"]:
                depths = parameters["queue_depths"] if mode == "events" else (1,)
                for depth in depths:
                    group = [r for r in runs if (r["bytes"], r["benchmark"], r["mode"], r["queue_depth"]) ==
                             (size, policy, mode, depth)]
                    passed = [r for r in group if r["verified"]]
                    summary = {"bytes": size, "mode": mode, "queue_depth": depth, "benchmark": policy,
                               "passed": len(passed), "failed": len(group) - len(passed)}
                    if passed:
                        for field in TIMING_FIELDS:
                            summary[field] = median(r[field] for r in passed)
                        for field in PIPELINE_FIELDS:
                            values = [r[field] for r in passed if field in r]
                            if values:
                                summary[field] = median(values)
                        summary["final_drain_ns"] = median(r["completion_ns"] - r["submission_ns"]
                                                            for r in passed)
                        for field in EXTRA_FIELDS:
                            values = [r[field] for r in passed if field in r]
                            if values:
                                summary[field] = median(values)
                        for role in ("producer", "consumer"):
                            summary[role + "_cpu_ns"] = median(
                                r[role + "_user_cpu_ns"] + r[role + "_system_cpu_ns"] for r in passed)
                        summary["gib_s"] = median(size * parameters["count"] * 1e9 / r["completion_ns"] / (1 << 30)
                                                  for r in passed)
                        for role in ("producer", "consumer"):
                            cpu_ns = summary[role + "_cpu_ns"]
                            wall_ns = median(r[role + "_wall_ns"] for r in passed)
                            summary[role + "_wall_ns"] = wall_ns
                            summary[role + "_cpu_utilization"] = cpu_ns / wall_ns
                        samples = [value for r in passed for value in r["sample_ns"]]
                        if samples:
                            summary["latency_ns"] = {"count": len(samples), "min": min(samples),
                                                     "p50": percentile(samples, .5), "p95": percentile(samples, .95),
                                                     "p99": percentile(samples, .99), "max": max(samples)}
                    summaries.append(summary)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES, metavar="BYTES")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--queue-depths", nargs="+", type=int, choices=(1, 2), default=(1, 2),
                        help="Event IPC depths; staged and Host IPC always use depth 1")
    parser.add_argument("--benchmarks", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--deadline", type=float, default=60)
    parser.add_argument("--allow-peer-ptrace", action="store_true",
                        help="temporarily allow the trusted consumer to ptrace the producer in IPC runs")
    args = parser.parse_args()
    if (not 1 <= args.count <= 1000000 or not 0 <= args.warmup <= 1000000 or
            args.repeats <= 0 or any(not 1 <= size <= 256 << 20 for size in args.sizes)):
        parser.error("require positive repeats, count in 1..1000000, warmup in 0..1000000, "
                     "and sizes in 1..268435456 bytes")
    if not math.isfinite(args.deadline) or args.deadline <= 0:
        parser.error("--deadline must be finite and positive")
    if any(len(set(values)) != len(values) for values in
           (args.sizes, args.modes, args.benchmarks, args.queue_depths)):
        parser.error("sizes, modes, benchmarks and queue depths must not contain duplicates")
    configurations = [(mode, depth) for mode in args.modes
                      for depth in (args.queue_depths if mode == "events" else (1,))]

    interrupt_on_term()
    build_dir = args.build_dir.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    gpu_conditions = ("nvidia-smi", "--query-gpu=index,uuid,temperature.gpu,pstate,power.draw,clocks.gr,clocks.mem",
                      "--format=csv")
    data = {
        "environment": environment(build_dir),
        "parameters": {"sizes": args.sizes, "device": args.device, "count": args.count,
                       "warmup": args.warmup, "repeats": args.repeats,
                       "allow_peer_ptrace": args.allow_peer_ptrace, "modes": args.modes,
                       "queue_depths": args.queue_depths,
                       "benchmarks": args.benchmarks, "deadline": args.deadline, "timeout_ms": 10000,
                       "producer_generation": "kernel writes directly into each mode's device buffer"},
        "gpu_conditions_before": command(*gpu_conditions),
        "runs": runs,
    }
    for size in args.sizes:
        for repeat in range(args.repeats):
            shift = repeat % len(configurations)
            ordered = configurations[shift:] + configurations[:shift]
            policies = args.benchmarks if repeat % 2 == 0 else args.benchmarks[::-1]
            for policy in policies:
                for mode, depth in ordered:
                    streaming = policy == "streaming"
                    ptrace = args.allow_peer_ptrace and mode != "staged"
                    result = run_pair(build_dir, size=size, count=args.count, warmup=args.warmup,
                                      device=args.device, timings=True, staged=mode == "staged",
                                      allow_peer_ptrace=ptrace, events=mode == "events", streaming=streaming,
                                      queue_depth=depth, timeout_ms=10000, limit=args.deadline)
                    timed = measurements(result, args.count, args.warmup, streaming, mode == "events")
                    logs = asdict(result)
                    if timed:
                        logs["producer_log"] = "\n".join(line for line in result.producer_log.splitlines()
                                                         if not line.startswith("sample_ns "))
                    runs.append({"run_order": len(runs) + 1, "bytes": size, "capacity_bytes": size,
                                 "mode": mode, "queue_depth": depth,
                                 "repeat": repeat + 1, "benchmark": policy,
                                 "allow_peer_ptrace": ptrace, "verified": False, **logs, **timed})
                    if not timed:
                        print(f"FAILED {size} bytes {mode} {policy} repeat {repeat + 1}", file=sys.stderr)
        data["summary"] = summarize(runs, data["parameters"])
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    data["gpu_conditions_after"] = command(*gpu_conditions)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for row in data["summary"]:
        label = f"{row['bytes']:>9} B {row['mode']:>6} d{row['queue_depth']} {row['benchmark']:>9}"
        metrics = f", {row['gib_s']:.3f} GiB/s" if row["passed"] else ""
        print(f"{label}  {row['passed']} passed, {row['failed']} failed{metrics}")
    print(f"Raw runs and environment saved to {args.output}")
    return 0 if all(run["verified"] for run in runs) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
