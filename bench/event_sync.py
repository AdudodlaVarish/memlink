#!/usr/bin/env python3
"""Compare synchronization in the existing same-process CUDA probe."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import subprocess

from benchmark import environment, percentile


def measure(binary, mode, policy, size, args):
    command = [str(binary), "bench", mode, policy, str(args.count), str(args.warmup),
               str(size), str(args.device)]
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        return {"status": "timeout", "stdout": (error.stdout or b"").decode(errors="replace"),
                "stderr": (error.stderr or b"").decode(errors="replace")}
    result = {"status": run.returncode, "stdout": run.stdout, "stderr": run.stderr}
    if run.returncode != 0:
        return result

    fields = defaultdict(list)
    for line in run.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key in ("setup_ns", "submit_ns", "complete_ns", "sample_ns"):
            fields[key].append(int(value))
    samples = fields["sample_ns"]
    if (not all(len(fields[key]) == 1 for key in ("setup_ns", "submit_ns", "complete_ns")) or
            len(samples) != (args.count if policy == "latency" else 0) or
            f"PASS verified {args.warmup} warm-up and {args.count} measured payloads" not in run.stdout):
        result["status"] = "unconfirmed verification or timing"
        return result
    setup, submit, complete = (fields[key][0] for key in ("setup_ns", "submit_ns", "complete_ns"))
    if not (0 < submit <= complete and all(sample > 0 for sample in samples)):
        result["status"] = "invalid timing"
        return result
    del result["stdout"]
    return {**result, "setup_ns": setup, "submit_ns": submit, "complete_ns": complete,
            "sample_ns": samples, "verified": args.count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=(4096, 65536, 1 << 20, 16 << 20))
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if (not 1 <= args.count <= 1000000 or not 0 <= args.warmup <= 1000000 or
            args.repeats < 1 or not all(1 <= size <= (16 << 20) + 1 for size in args.sizes)):
        parser.error("invalid sizes, counts or repeat count")
    binary = args.build_dir.resolve() / "cuda_event_probe"
    if not binary.is_file():
        parser.error("build cuda_event_probe first")
    runs = []
    data = {"environment": environment(binary.parent), "workload": "same-process CUDA synchronization",
            "parameters": {key: getattr(args, key) for key in ("sizes", "count", "warmup", "repeats", "device")},
            "runs": runs}
    for size in args.sizes:
        for policy in ("streaming", "latency"):
            for n in range(args.repeats):
                modes = ("host", "events") if n % 2 == 0 else ("events", "host")
                for mode in modes:
                    result = measure(binary, mode, policy, size, args)
                    runs.append({"bytes": size, "mode": mode, "policy": policy, "repeat": n + 1, **result})
                    args.output.write_text(json.dumps(data, indent=2) + "\n")
            for mode in ("host", "events"):
                group = [r for r in runs if (r["bytes"], r["policy"], r["mode"], r["status"]) ==
                         (size, policy, mode, 0)]
                if not group:
                    print(size, policy, mode, "FAILED")
                    continue
                submit = median(r["submit_ns"] for r in group)
                complete = median(r["complete_ns"] for r in group)
                rate = size * args.count * 1e9 / complete / (1 << 30)
                line = (f"{size} {policy} {mode} {len(group)}/{args.repeats} passed, "
                        f"submit {submit / 1e6:.3f} ms, complete {complete / 1e6:.3f} ms, {rate:.3f} GiB/s")
                samples = [sample for r in group for sample in r["sample_ns"]]
                if samples:
                    line += (f", {len(samples)} samples, p50 {percentile(samples, .5) / 1e3:.2f} µs, "
                             f"p95 {percentile(samples, .95) / 1e3:.2f} µs")
                print(line)
    return 0 if all(run["status"] == 0 for run in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
