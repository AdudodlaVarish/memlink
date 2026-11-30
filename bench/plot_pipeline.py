#!/usr/bin/env python3
"""Render compact SVG charts from the committed pipeline benchmark JSON."""

import argparse
import html
import json
import math
from pathlib import Path


COLORS = {"staged": "#777777", "host": "#2878b5", "events-d1": "#e08b25",
          "events-d2": "#398a55"}


def svg_header(title, width=900, height=500):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="{width/2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="19">{html.escape(title)}</text>']


def text(x, y, value, size=12, anchor="middle", color="#222"):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="sans-serif" font-size="{size}" fill="{color}">{html.escape(str(value))}</text>'


def axes(width, height, y_max, y_step, log_x=True):
    left, right, top, bottom = 82, width - 28, 58, height - 74
    out = [f'<path d="M{left},{top} V{bottom} H{right}" fill="none" stroke="#333"/>']
    for value in range(0, y_max + 1, y_step):
        y = bottom - value / y_max * (bottom - top)
        out += [f'<path d="M{left},{y:.1f} H{right}" stroke="#ddd"/>', text(left - 10, y + 4, value, anchor="end")]
    return out, (left, right, top, bottom)


def x_position(value, bounds, low, high):
    left, right, _, _ = bounds
    scale = (math.log(value) - math.log(low)) / (math.log(high) - math.log(low))
    return left + scale * (right - left)


def y_position(value, bounds, y_max):
    _, _, top, bottom = bounds
    return bottom - value / y_max * (bottom - top)


def throughput_plot(data, path):
    sizes = data["parameters"]["sizes"]
    modes = [("staged", 1, "staged"), ("host", 1, "host IPC"),
             ("events", 1, "Event IPC d1"), ("events", 2, "Event IPC d2")]
    out = svg_header("Streaming logical throughput", 900, 500)
    grid, bounds = axes(900, 500, 120, 20)
    out += grid
    for size in sizes:
        x = x_position(size, bounds, min(sizes), max(sizes))
        out += [f'<path d="M{x:.1f},{bounds[3]} V{bounds[3]+5}" stroke="#333"/>',
                text(x, bounds[3] + 22, f'{size/(1<<20):g} MiB' if size >= 1<<20 else f'{size//1024} KiB')]
    for mode, depth, label in modes:
        rows = [next(row for row in data["summary"] if row["bytes"] == size and
                     row["benchmark"] == "streaming" and row["mode"] == mode and
                     row["queue_depth"] == depth) for size in sizes]
        points = [(x_position(r["bytes"], bounds, min(sizes), max(sizes)),
                   y_position(r.get("gib_s", 0), bounds, 120)) for r in rows]
        color = COLORS["events-d" + str(depth) if mode == "events" else mode]
        out.append('<polyline points="' + ' '.join(f'{x:.1f},{y:.1f}' for x,y in points) +
                   f'" fill="none" stroke="{color}" stroke-width="2.5"/>')
        out.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>' for x,y in points)
    legend = [("staged", "staged"), ("host", "Host IPC"),
              ("events-d1", "Event IPC d1"), ("events-d2", "Event IPC d2")]
    for i, (key, label) in enumerate(legend):
        x = 190 + i * 165
        out += [f'<path d="M{x},{bounds[3]+52} h25" stroke="{COLORS[key]}" stroke-width="3"/>',
                text(x + 32, bounds[3] + 56, label, anchor="start")]
    out += [text(18, 52, "GiB/s", anchor="start"),
            text(450, 486, "Payload size (log scale)") , '</svg>']
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')


def size_sweep_plot(data, path):
    sizes = data["parameters"]["sizes"]
    out = svg_header("Event IPC size sweep: median and repeat range", 900, 500)
    grid, bounds = axes(900, 500, 140, 20)
    out += grid
    for size in sizes:
        x = x_position(size, bounds, min(sizes), max(sizes))
        out += [f'<path d="M{x:.1f},{bounds[3]} V{bounds[3]+5}" stroke="#333"/>',
                text(x, bounds[3] + 22, f'{size/(1<<20):g} MiB')]
    for depth, color in ((1, COLORS["events-d1"]), (2, COLORS["events-d2"])):
        points = []
        for size in sizes:
            rows = [r for r in data["runs"] if r["bytes"] == size and r["mode"] == "events" and
                    r["queue_depth"] == depth and r["verified"]]
            vals = [r["bytes"] * data["parameters"]["count"] * 1e9 /
                    r["completion_ns"] / (1 << 30) for r in rows]
            mid = sorted(vals)[len(vals)//2]
            low, high = min(vals), max(vals)
            x = x_position(size, bounds, min(sizes), max(sizes))
            y = y_position(mid, bounds, 140)
            out += [f'<path d="M{x:.1f},{y_position(high,bounds,140):.1f} V{y_position(low,bounds,140):.1f}" stroke="{color}" stroke-width="2"/>',
                    f'<path d="M{x-4:.1f},{y_position(high,bounds,140):.1f} H{x+4:.1f} M{x-4:.1f},{y_position(low,bounds,140):.1f} H{x+4:.1f}" stroke="{color}"/>']
            points.append((x,y))
        out.append('<polyline points="'+' '.join(f'{x:.1f},{y:.1f}' for x,y in points)+
                   f'" fill="none" stroke="{color}" stroke-width="2.5"/>')
        out.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>' for x,y in points)
    for i, (key, label) in enumerate((("events-d1","depth 1"),("events-d2","depth 2"))):
        x=350+i*130
        out += [f'<path d="M{x},{bounds[3]+52} h25" stroke="{COLORS[key]}" stroke-width="3"/>',text(x+32,bounds[3]+56,label,anchor="start")]
    out += [text(18,52,"GiB/s",anchor="start"),text(450,486,"Per-slot payload size (log scale)"),'</svg>']
    path.write_text('\n'.join(out)+'\n',encoding='utf-8')


def timing_plot(data, path):
    configs=[("staged",1,"staged"),("host",1,"Host IPC"),("events",1,"Event d1"),("events",2,"Event d2")]
    rows=[next(r for r in data["summary"] if r["bytes"]==64<<20 and r["benchmark"]=="streaming" and r["mode"]==m and r["queue_depth"]==d) for m,d,_ in configs]
    max_ms=max(r["completion_ns"] for r in rows)/1e6
    y_max=math.ceil(max_ms/500)*500
    out=svg_header("64 MiB streaming: submission and completion",850,470)
    grid,bounds=axes(850,470,y_max,max(100,y_max//5),False); out+=grid
    for i,((mode,depth,label),row) in enumerate(zip(configs,rows)):
        center=bounds[0]+(i+.5)*(bounds[1]-bounds[0])/len(rows)
        for shift,key,color,name in [(-13,"submission_ns","#6699cc","submission"),(13,"completion_ns","#d17b3f","completion")]:
            value=row[key]/1e6; y=y_position(value,bounds,y_max)
            out += [f'<rect x="{center+shift-8:.1f}" y="{y:.1f}" width="16" height="{bounds[3]-y:.1f}" fill="{color}"/>']
        out += [text(center,bounds[3]+22,label)]
    for i,(color,label) in enumerate((("#6699cc","submission"),("#d17b3f","completion"))):
        x=330+i*140
        out += [f'<rect x="{x}" y="{bounds[3]+48}" width="14" height="14" fill="{color}"/>',text(x+21,bounds[3]+60,label,anchor="start")]
    out += [text(18,52,"ms",anchor="start"),text(425,460,"Time to submit and fully complete 200 verified messages"),'</svg>']
    path.write_text('\n'.join(out)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,default=Path("bench/results/rtx4060-wsl2-pipeline.json"))
    parser.add_argument("--sweep",type=Path,default=Path("bench/results/rtx4060-wsl2-pipeline-size-sweep.json"))
    parser.add_argument("--output-dir",type=Path,default=Path("bench/results"))
    args=parser.parse_args()
    main_data=json.loads(args.benchmark.read_text())
    sweep_data=json.loads(args.sweep.read_text())
    args.output_dir.mkdir(parents=True,exist_ok=True)
    throughput_plot(main_data,args.output_dir/"pipeline-throughput.svg")
    size_sweep_plot(sweep_data,args.output_dir/"pipeline-size-sweep.svg")
    timing_plot(main_data,args.output_dir/"pipeline-submit-complete.svg")


if __name__=="__main__":
    main()
