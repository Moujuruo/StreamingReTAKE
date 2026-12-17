#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot the validated B72 wall-clock-paced run")
    parser.add_argument("--result", required=True)
    parser.add_argument("--event-csv", required=True)
    parser.add_argument("--video-csv", required=True)
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_summary(path: Path, result: dict[str, Any], events: list[dict[str, str]]) -> None:
    missed = [row for row in events if int(row["deadline_missed"])]
    startup = [row for row in missed if float(row["source_timestamp"]) < 3.0]
    later = [row for row in missed if float(row["source_timestamp"]) >= 3.0]
    stability = result["stability"]
    deadlines = result["deadlines"]
    post_start = result["post_start_end_to_end_seconds"]
    row = {
        "videos": result["scope"]["videos"],
        "questions": result["scope"]["questions"],
        "frames": deadlines["frames"],
        "source_hours": sum(float(video["source_seconds"]) for video in result["per_video"]) / 3600.0,
        "deadline_misses": deadlines["misses"],
        "deadline_miss_percent": 100.0 * deadlines["miss_rate"],
        "startup_misses_first_3s": len(startup),
        "later_misses": len(later),
        "post_start_p50_ms": 1000.0 * post_start["median"],
        "post_start_p95_ms": 1000.0 * post_start["p95"],
        "post_start_p99_ms": 1000.0 * post_start["p99"],
        "maximum_backlog_frames": stability["maximum_backlog_frames"]["maximum"],
        "terminal_backlog_frames_maximum": stability["terminal_backlog_frames"]["maximum"],
        "videos_zero_terminal_backlog": stability["videos_with_zero_terminal_backlog"],
        "videos_realtime_factor_at_most_one": stability["videos_with_realtime_factor_at_most_one"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def save_figure(figure: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "qwen3vl8b_b72_paced_realtime"
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")


def plot(
    result: dict[str, Any],
    events: list[dict[str, str]],
    videos: list[dict[str, str]],
    output_dir: Path,
) -> None:
    import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    teal = "#147D92"
    blue = "#2563A6"
    gray = "#9CA3AF"
    red = "#B91C1C"
    labels = [str(row["sample_id"]) for row in videos]
    positions = list(range(len(videos)))
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 3.2), gridspec_kw={"width_ratios": [1.35, 1.0, 1.35]})

    axis = axes[0]
    for metric, color, marker, label in (
        ("end_to_end_p50_ms", gray, "o", "p50"),
        ("end_to_end_p95_ms", teal, "s", "p95"),
        ("end_to_end_p99_ms", blue, "^", "p99"),
    ):
        axis.plot(
            positions,
            [float(row[metric]) for row in videos],
            color=color,
            marker=marker,
            linewidth=1.4,
            markersize=4.5,
            label=label,
        )
    axis.axhline(500.0, color=red, linestyle="--", linewidth=1.3, label="500 ms frame interval")
    axis.set_xticks(positions, labels)
    axis.set_xlabel("Video sample ID")
    axis.set_ylabel("Frame end-to-end latency (ms)")
    axis.set_ylim(0, 560)
    axis.set_title("(a) Sustained frame latency", loc="left", fontweight="bold")
    axis.legend(frameon=False, ncol=2, loc="upper left")
    axis.grid(axis="y", color="#D1D5DB", linewidth=0.6, alpha=0.7)
    axis.set_axisbelow(True)

    axis = axes[1]
    width = 0.36
    maxima = [int(row["maximum_backlog_frames"]) for row in videos]
    terminal = [int(row["terminal_backlog_frames"]) for row in videos]
    left = [position - width / 2 for position in positions]
    right = [position + width / 2 for position in positions]
    axis.bar(left, maxima, width=width, color=teal, label="Maximum")
    axis.bar(right, terminal, width=width, color=gray, edgecolor="#4B5563", label="Terminal")
    axis.set_xticks(positions, labels)
    axis.set_xlabel("Video sample ID")
    axis.set_ylabel("Backlog-equivalent frames")
    axis.set_ylim(0, 6.3)
    axis.set_title("(b) Backlog clears", loc="left", fontweight="bold")
    axis.legend(frameon=False, loc="upper right")
    axis.grid(axis="y", color="#D1D5DB", linewidth=0.6, alpha=0.7)
    axis.set_axisbelow(True)
    axis.text(0.03, 0.91, "0 terminal backlog\nfor all 8 videos", transform=axis.transAxes, va="top", fontsize=8)

    axis = axes[2]
    video_position = {int(row["sample_id"]): position for position, row in enumerate(videos)}
    missed = [row for row in events if int(row["deadline_missed"])]
    time_ticks = [0, 1, 2, 10, 100, 500, 1000]
    for startup, color, marker, label in (
        (True, red, "o", "Startup (<3 s)"),
        (False, blue, "D", "Later answer frame"),
    ):
        selected = [row for row in missed if (float(row["source_timestamp"]) < 3.0) == startup]
        axis.scatter(
            [math.log10(1.0 + float(row["source_timestamp"])) for row in selected],
            [video_position[int(row["sample_id"])] for row in selected],
            color=color,
            marker=marker,
            s=24 if startup else 34,
            label=label,
            zorder=3,
        )
    axis.set_yticks(positions, labels)
    axis.set_xticks([math.log10(1.0 + value) for value in time_ticks], [str(value) for value in time_ticks])
    axis.set_xlim(-0.08, math.log10(1101.0))
    axis.set_xlabel("Source time (s; log scale)")
    axis.set_ylabel("Video sample ID")
    axis.set_title("(c) All 27 deadline misses", loc="left", fontweight="bold")
    axis.legend(frameon=False, loc="lower right")
    axis.grid(color="#D1D5DB", linewidth=0.6, alpha=0.7)
    axis.set_axisbelow(True)
    axis.text(
        0.02,
        0.96,
        "24 startup + 3 later\n27 / 15,638 = 0.173%",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )

    post_start = result["post_start_end_to_end_seconds"]
    figure.text(
        0.01,
        -0.05,
        "Actual wall-clock 2-FPS input, Qwen3-VL-8B B72, one causal stream per H100. "
        f"Post-start frame latency: p50 {1000.0 * post_start['median']:.1f} ms, "
        f"p95 {1000.0 * post_start['p95']:.1f} ms, p99 {1000.0 * post_start['p99']:.1f} ms. "
        "Answers interrupt frame service; every transient backlog clears by video end.",
        fontsize=7.5,
        color="#374151",
    )
    figure.subplots_adjust(wspace=0.42, bottom=0.25)
    save_figure(figure, output_dir)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    result = json.loads(Path(args.result).read_text(encoding="utf-8"))
    if result.get("status") != "completed_validated":
        raise ValueError("refusing to plot an unvalidated paced result")
    events = load_csv(Path(args.event_csv))
    videos = load_csv(Path(args.video_csv))
    write_summary(Path(args.summary_csv), result, events)
    plot(result, events, videos, Path(args.output_dir))
    print(
        json.dumps(
            {
                "summary_csv": args.summary_csv,
                "figure_stem": "qwen3vl8b_b72_paced_realtime",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
