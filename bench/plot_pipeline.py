#!/usr/bin/env python3
"""Render the committed pipeline results as small, dependency-free SVG charts."""

import argparse
import html
import json
import math
from pathlib import Path


COLORS = {
    "staged": "#64748b",
    "host": "#334155",
    "events-d1": "#2563eb",
    "events-d2": "#0f766e",
}
MARKERS = {"staged": "square", "host": "diamond", "events-d1": "circle", "events-d2": "triangle"}
STYLES = {"staged": "5 4", "host": "2 3", "events-d1": "", "events-d2": ""}


def text(x, y, value, size=12, anchor="middle", color="#1e293b"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="sans-serif" font-size="{size}" fill="{color}">'
            f'{html.escape(str(value))}</text>')


def svg_header(title, subtitle, width, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text(width / 2, 27, title, 19),
        text(width / 2, 49, subtitle, 11, color="#475569"),
    ]


def axes(width, height, y_max, y_step):
    left, right, top, bottom = 82, width - 28, 76, height - 112
    out = [f'<path d="M{left},{top} V{bottom} H{right}" fill="none" stroke="#334155"/>']
    for value in range(0, y_max + 1, y_step):
        y = bottom - value / y_max * (bottom - top)
        out += [f'<path d="M{left},{y:.1f} H{right}" stroke="#e2e8f0"/>',
                text(left - 10, y + 4, value, anchor="end")]
    return out, (left, right, top, bottom)


def x_position(value, bounds, low, high):
    left, right, _, _ = bounds
    scale = (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))
    return left + scale * (right - left)


def y_position(value, bounds, y_max):
    _, _, top, bottom = bounds
    return bottom - value / y_max * (bottom - top)


def marker(x, y, shape, color, size=4):
    if shape == "square":
        return f'<rect x="{x-size:.1f}" y="{y-size:.1f}" width="{2*size}" height="{2*size}" fill="white" stroke="{color}" stroke-width="2"/>'
    if shape == "diamond":
        return f'<path d="M{x:.1f},{y-size:.1f} L{x+size:.1f},{y:.1f} L{x:.1f},{y+size:.1f} L{x-size:.1f},{y:.1f} Z" fill="white" stroke="{color}" stroke-width="2"/>'
    if shape == "triangle":
        return f'<path d="M{x:.1f},{y-size:.1f} L{x+size:.1f},{y+size:.1f} L{x-size:.1f},{y+size:.1f} Z" fill="white" stroke="{color}" stroke-width="2"/>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size-1}" fill="white" stroke="{color}" stroke-width="2"/>'


def gpu_caption(data, detail):
    env = data["environment"]
    gpu = next((line.split(",")[1].strip() for line in env["gpu"].splitlines()
                if "NVIDIA" in line), "NVIDIA GPU")
    platform = "WSL2" if "microsoft" in env.get("kernel", "").lower() else env.get("system", "Linux")
    params = data["parameters"]
    commit = env.get("commit", "unknown")[:8]
    return (f'{gpu} · {platform} · {params["count"]} messages · '
            f'{params["repeats"]} repeats · {detail} · {commit}')


def successful_runs(data, size, mode, depth, benchmark="streaming"):
    return [run for run in data["runs"]
            if run["bytes"] == size and run["mode"] == mode and
            run["queue_depth"] == depth and run["benchmark"] == benchmark and
            run.get("verified") and run.get("producer_status") == 0 and
            run.get("consumer_status") == 0 and run.get("completion_ns", 0) > 0]


def rate_gib_s(data, run):
    return (run["bytes"] * data["parameters"]["count"] * 1e9 /
            run["completion_ns"] / (1 << 30))


def repeat_range(data, size, mode, depth, field="completion_ns"):
    runs = successful_runs(data, size, mode, depth)
    if not runs:
        raise ValueError(f"no verified streaming runs for {size=} {mode=} {depth=}")
    if field == "gib_s":
        values = [rate_gib_s(data, run) for run in runs]
    else:
        values = [run[field] for run in runs]
    return min(values), max(values), runs


def legend_item(out, x, y, key, label):
    color = COLORS[key]
    out.append(f'<path d="M{x},{y-4} h25" stroke="{color}" stroke-width="2.5" '
               f'stroke-dasharray="{STYLES[key]}"/>')
    out.append(marker(x + 12, y - 4, MARKERS[key], color, 3.5))
    out.append(text(x + 32, y, label, anchor="start"))


def throughput_plot(data, path):
    sizes = data["parameters"]["sizes"]
    modes = [("staged", 1, "Staged"), ("host", 1, "Host IPC"),
             ("events", 1, "Event IPC d1"), ("events", 2, "Event IPC d2")]
    width, height = 920, 510
    out = svg_header("Streaming logical throughput",
                     gpu_caption(data, "median; whiskers min–max"), width, height)
    grid, bounds = axes(width, height, 120, 20)
    out += grid
    for size in sizes:
        x = x_position(size, bounds, min(sizes), max(sizes))
        label = f'{size/(1<<20):g} MiB' if size >= (1 << 20) else f'{size//1024} KiB'
        out += [f'<path d="M{x:.1f},{bounds[3]} V{bounds[3]+5}" stroke="#334155"/>',
                text(x, bounds[3] + 21, label)]

    for mode, depth, _ in modes:
        key = f"events-d{depth}" if mode == "events" else mode
        points = []
        for size in sizes:
            summary = next(row for row in data["summary"] if row["bytes"] == size and
                           row["benchmark"] == "streaming" and row["mode"] == mode and
                           row["queue_depth"] == depth)
            low, high, runs = repeat_range(data, size, mode, depth, "gib_s")
            x, y = x_position(size, bounds, min(sizes), max(sizes)), \
                   y_position(summary["gib_s"], bounds, 120)
            out += [f'<path d="M{x:.1f},{y_position(high,bounds,120):.1f} '
                    f'V{y_position(low,bounds,120):.1f}" stroke="{COLORS[key]}" stroke-width="1.5"/>',
                    f'<path d="M{x-4:.1f},{y_position(high,bounds,120):.1f} H{x+4:.1f} '
                    f'M{x-4:.1f},{y_position(low,bounds,120):.1f} H{x+4:.1f}" '
                    f'stroke="{COLORS[key]}"/>']
            points.append((x, y))
            if len(runs) != data["parameters"]["repeats"]:
                raise ValueError(f"expected all repeats for {size=} {mode=} {depth=}")
        dash = f' stroke-dasharray="{STYLES[key]}"' if STYLES[key] else ""
        out.append('<polyline points="' + ' '.join(f'{x:.1f},{y:.1f}' for x, y in points) +
                   f'" fill="none" stroke="{COLORS[key]}" stroke-width="2.5"{dash}/>')
        out.extend(marker(x, y, MARKERS[key], COLORS[key]) for x, y in points)

    for i, (mode, depth, label) in enumerate(modes):
        key = f"events-d{depth}" if mode == "events" else mode
        legend_item(out, 125 + i * 185, bounds[3] + 48, key, label)
    out += [text(18, 78, "GiB/s", anchor="start"),
            text(width / 2, height - 15, "Payload size (log scale) · logical payload bytes / completion time"),
            '</svg>']
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')


def size_sweep_plot(data, path):
    sizes = data["parameters"]["sizes"]
    width, height = 920, 510
    out = svg_header("Event IPC payload-size sweep",
                     gpu_caption(data, "depth 1 and 2 · median; whiskers min–max"), width, height)
    grid, bounds = axes(width, height, 140, 20)
    out += grid
    for size in sizes:
        x = x_position(size, bounds, min(sizes), max(sizes))
        out += [f'<path d="M{x:.1f},{bounds[3]} V{bounds[3]+5}" stroke="#334155"/>',
                text(x, bounds[3] + 21, f'{size/(1<<20):g} MiB')]
    for depth in (1, 2):
        key = f"events-d{depth}"
        points = []
        for size in sizes:
            rows = successful_runs(data, size, "events", depth)
            if len(rows) != data["parameters"]["repeats"]:
                raise ValueError(f"expected all repeats for {size=} {depth=}")
            vals = [rate_gib_s(data, run) for run in rows]
            median = sorted(vals)[len(vals) // 2]
            low, high = min(vals), max(vals)
            x, y = x_position(size, bounds, min(sizes), max(sizes)), \
                   y_position(median, bounds, 140)
            out += [f'<path d="M{x:.1f},{y_position(high,bounds,140):.1f} '
                    f'V{y_position(low,bounds,140):.1f}" stroke="{COLORS[key]}" stroke-width="1.5"/>',
                    f'<path d="M{x-4:.1f},{y_position(high,bounds,140):.1f} H{x+4:.1f} '
                    f'M{x-4:.1f},{y_position(low,bounds,140):.1f} H{x+4:.1f}" '
                    f'stroke="{COLORS[key]}"/>']
            points.append((x, y))
        dash = f' stroke-dasharray="{STYLES[key]}"' if STYLES[key] else ""
        out.append('<polyline points="' + ' '.join(f'{x:.1f},{y:.1f}' for x, y in points) +
                   f'" fill="none" stroke="{COLORS[key]}" stroke-width="2.5"{dash}/>')
        out.extend(marker(x, y, MARKERS[key], COLORS[key]) for x, y in points)
    legend_item(out, 345, bounds[3] + 48, "events-d1", "Event IPC d1")
    legend_item(out, 505, bounds[3] + 48, "events-d2", "Event IPC d2")
    out += [text(18, 78, "GiB/s", anchor="start"),
            text(width / 2, height - 15, "Per-slot payload size (log scale)"), '</svg>']
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')


def timing_plot(data, path):
    configs = [("staged", 1, "Staged"), ("host", 1, "Host IPC"),
               ("events", 1, "Event IPC d1"), ("events", 2, "Event IPC d2")]
    size = 64 << 20
    width, height = 900, 490
    out = svg_header("64 MiB streaming: submission and completion",
                     gpu_caption(data, "200 verified messages · median; whiskers min–max"), width, height)
    values = [next(row for row in data["summary"] if row["bytes"] == size and
                   row["benchmark"] == "streaming" and row["mode"] == mode and
                   row["queue_depth"] == depth) for mode, depth, _ in configs]
    max_ms = max(row["completion_ns"] for row in values) / 1e6
    y_max = math.ceil(max_ms / 500) * 500
    grid, bounds = axes(width, height, y_max, max(100, y_max // 5))
    out += grid
    for i, ((mode, depth, label), row) in enumerate(zip(configs, values)):
        key = f"events-d{depth}" if mode == "events" else mode
        center = bounds[0] + (i + 0.5) * (bounds[1] - bounds[0]) / len(configs)
        for shift, field, opacity in ((-12, "submission_ns", 0.45), (12, "completion_ns", 1)):
            median = row[field] / 1e6
            raw = successful_runs(data, size, mode, depth)
            if len(raw) != data["parameters"]["repeats"]:
                raise ValueError(f"expected all repeats for {size=} {mode=} {depth=}")
            low = min(run[field] for run in raw) / 1e6
            high = max(run[field] for run in raw) / 1e6
            x, y = center + shift, y_position(median, bounds, y_max)
            out += [f'<rect x="{x-7:.1f}" y="{y:.1f}" width="14" '
                    f'height="{bounds[3]-y:.1f}" fill="{COLORS[key]}" opacity="{opacity}"/>',
                    f'<path d="M{x:.1f},{y_position(high,bounds,y_max):.1f} '
                    f'V{y_position(low,bounds,y_max):.1f}" stroke="{COLORS[key]}"/>']
        out += [text(center, bounds[3] + 21, label),
                text(center - 12, bounds[3] + 37, "sub", 10),
                text(center + 12, bounds[3] + 37, "done", 10)]
    for i, (mode, depth, label) in enumerate(configs):
        key = f"events-d{depth}" if mode == "events" else mode
        legend_item(out, 115 + i * 190, bounds[3] + 66, key, label)
    out += [text(18, 78, "ms", anchor="start"),
            text(width / 2, height - 12, "Lighter bar: submission · solid bar: full GPU completion"), '</svg>']
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path,
                        default=Path("bench/results/rtx4060-wsl2-pipeline.json"))
    parser.add_argument("--sweep", type=Path,
                        default=Path("bench/results/rtx4060-wsl2-pipeline-size-sweep.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("bench/results"))
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text())
    sweep = json.loads(args.sweep.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    throughput_plot(benchmark, args.output_dir / "pipeline-throughput.svg")
    size_sweep_plot(sweep, args.output_dir / "pipeline-size-sweep.svg")
    timing_plot(benchmark, args.output_dir / "pipeline-submit-complete.svg")


if __name__ == "__main__":
    main()
