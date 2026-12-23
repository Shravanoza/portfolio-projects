"""Visualise ball movement for a soccer tracking sequence using matplotlib."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, Circle, Rectangle

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = DATA_DIR / "soccer_tracking_data.csv"

PITCH_HALF_X = 52.5
PITCH_HALF_Y = 34.0


def draw_pitch(ax: matplotlib.axes.Axes) -> None:
    """Draw a standard 105m x 68m soccer pitch centered at (0, 0)."""
    line_color = "#FFFFFF"
    turf_dark = "#2E7D32"
    turf_light = "#358A39"

    ax.set_facecolor(turf_dark)

    # Alternating vertical mowing stripes
    stripe_edges = np.linspace(-PITCH_HALF_X, PITCH_HALF_X, 11)
    for idx in range(len(stripe_edges) - 1):
        if idx % 2 == 0:
            ax.add_patch(
                Rectangle(
                    (stripe_edges[idx], -PITCH_HALF_Y),
                    stripe_edges[idx + 1] - stripe_edges[idx],
                    2 * PITCH_HALF_Y,
                    facecolor=turf_light,
                    edgecolor="none",
                    zorder=0,
                )
            )

    lw = 1.4
    # Outer boundary & halfway line
    ax.add_patch(
        Rectangle(
            (-PITCH_HALF_X, -PITCH_HALF_Y),
            2 * PITCH_HALF_X,
            2 * PITCH_HALF_Y,
            fill=False,
            edgecolor=line_color,
            linewidth=lw,
            zorder=1,
        )
    )
    ax.plot([0, 0], [-PITCH_HALF_Y, PITCH_HALF_Y], color=line_color, lw=lw, zorder=1)

    # Center circle & spot
    ax.add_patch(Circle((0, 0), 9.15, fill=False, edgecolor=line_color, lw=lw, zorder=1))
    ax.add_patch(Circle((0, 0), 0.35, color=line_color, zorder=1))

    # Penalty areas (16.5m x 40.32m), 6-yard boxes (5.5m x 18.32m), goals (7.32m)
    for side in (-1, 1):
        goal_x = side * PITCH_HALF_X
        # Penalty area
        pen_x = goal_x - 16.5 if side == 1 else goal_x
        ax.add_patch(
            Rectangle((pen_x, -20.16), 16.5, 40.32, fill=False, edgecolor=line_color, lw=lw, zorder=1)
        )
        # 6-yard box
        box_x = goal_x - 5.5 if side == 1 else goal_x
        ax.add_patch(
            Rectangle((box_x, -9.16), 5.5, 18.32, fill=False, edgecolor=line_color, lw=lw, zorder=1)
        )
        # Goal frame
        g_x = goal_x if side == 1 else goal_x - 2.0
        ax.add_patch(
            Rectangle((g_x, -3.66), 2.0, 7.32, fill=False, edgecolor=line_color, lw=lw + 0.3, zorder=1)
        )
        # Penalty spot & arc
        spot_x = side * (PITCH_HALF_X - 11.0)
        ax.add_patch(Circle((spot_x, 0), 0.3, color=line_color, zorder=1))
        theta1, theta2 = (127, 233) if side == 1 else (-53, 53)
        ax.add_patch(
            Arc(
                (spot_x, 0),
                width=18.3,
                height=18.3,
                angle=0,
                theta1=theta1,
                theta2=theta2,
                edgecolor=line_color,
                lw=lw,
                zorder=1,
            )
        )

    ax.set_xlim(-PITCH_HALF_X - 3.5, PITCH_HALF_X + 3.5)
    ax.set_ylim(-PITCH_HALF_Y - 3.5, PITCH_HALF_Y + 3.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Pitch X (meters)", fontsize=10)
    ax.set_ylabel("Pitch Y (meters)", fontsize=10)

    # Attack direction hint centered below the touchline
    ax.text(
        -2.5,
        -PITCH_HALF_Y - 2.0,
        "Attacking Direction",
        ha="right",
        va="center",
        color="#E8F5E9",
        fontsize=9,
        fontweight="bold",
    )
    ax.annotate(
        "",
        xy=(16, -PITCH_HALF_Y - 2.0),
        xytext=(-1.0, -PITCH_HALF_Y - 2.0),
        arrowprops=dict(arrowstyle="->", color="#E8F5E9", lw=1.6),
    )


def plot_ball_sequence(
    csv_path: Path = DEFAULT_CSV,
    dataset: str = "test_data_1",
    sequence_id: str = "sequence_1",
    output_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plot the ball's full pitch trajectory and kinematics for one sequence."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    seq = (
        df[(df["dataset"] == dataset) & (df["sequence_id"] == sequence_id)]
        .sort_values("frame")
        .reset_index(drop=True)
    )
    if seq.empty:
        raise ValueError(f"No rows found for dataset={dataset!r}, sequence_id={sequence_id!r}")

    x = seq["ball_x"].to_numpy()
    y = seq["ball_y"].to_numpy()
    t = seq["time_sec"].to_numpy()

    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    dt = np.diff(t, prepend=t[0])
    step_dist = np.hypot(dx, dy)
    speed_mps = np.divide(step_dist, dt, out=np.zeros_like(step_dist), where=dt > 0)
    total_dist = float(step_dist[1:].sum())

    fig = plt.figure(figsize=(13, 9.2), dpi=160, constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.0])

    # Top panel: pitch + time-colored ball trajectory
    ax_pitch = fig.add_subplot(gs[0])
    draw_pitch(ax_pitch)

    points = np.column_stack([x, y]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(t.min(), t.max())
    lc = LineCollection(segments, cmap="plasma", norm=norm, linewidth=3.0, zorder=4)
    lc.set_array(t[:-1])
    ax_pitch.add_collection(lc)

    # Frame dots along the path (10 Hz)
    ax_pitch.scatter(x, y, c=t, cmap="plasma", norm=norm, s=18, edgecolor="none", alpha=0.85, zorder=5)

    # Direction arrows along segments with noticeable movement
    arrow_indices = np.linspace(4, len(x) - 5, 10, dtype=int)
    for idx in arrow_indices:
        vx, vy = x[idx + 1] - x[idx - 1], y[idx + 1] - y[idx - 1]
        if np.hypot(vx, vy) > 0.35:
            ax_pitch.annotate(
                "",
                xy=(x[idx + 1], y[idx + 1]),
                xytext=(x[idx - 1], y[idx - 1]),
                arrowprops=dict(arrowstyle="-|>", color="#FFFFFF", lw=1.4, mutation_scale=13),
                zorder=6,
            )

    # Start and End markers
    ax_pitch.scatter(
        x[0], y[0], s=140, color="#00E676", edgecolor="#111111", linewidth=1.6, zorder=7,
        label=f"Start (t={t[0]:.1f}s, x={x[0]:.1f}m, y={y[0]:.1f}m)",
    )
    ax_pitch.scatter(
        x[-1], y[-1], s=160, marker="X", color="#FF1744", edgecolor="#FFFFFF", linewidth=1.3, zorder=7,
        label=f"End (t={t[-1]:.1f}s, x={x[-1]:.1f}m, y={y[-1]:.1f}m)",
    )

    # Timestamp callouts every ~2 seconds, skipping overlapping labels
    placed_xy: list[tuple[float, float]] = [(float(x[0]), float(y[0])), (float(x[-1]), float(y[-1]))]
    for sec in np.arange(2.0, t[-1] - 0.5, 2.0):
        idx = int(np.argmin(np.abs(t - sec)))
        px, py = float(x[idx]), float(y[idx])
        if any(np.hypot(px - ox, py - oy) < 4.5 for ox, oy in placed_xy):
            continue
        placed_xy.append((px, py))
        ax_pitch.annotate(
            f"{t[idx]:.0f}s",
            xy=(px, py),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.2", fc="#111111", ec="none", alpha=0.7),
            zorder=8,
        )

    cbar = fig.colorbar(lc, ax=ax_pitch, fraction=0.025, pad=0.02)
    cbar.set_label("Time (seconds)", fontsize=10)

    ax_pitch.legend(
        loc="lower right",
        bbox_to_anchor=(0.985, 0.065),
        frameon=True,
        facecolor="#1B1B1B",
        edgecolor="#FFFFFF",
        labelcolor="#FFFFFF",
        fontsize=9,
    )
    ax_pitch.set_title(
        f"Ball Movement — {dataset} / {sequence_id} "
        f"({len(seq)} frames, {t[-1]:.1f}s @ 10 Hz, total distance {total_dist:.1f} m)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )

    # Bottom panel: ball coordinates & speed over time
    ax_ts = fig.add_subplot(gs[1])
    l1 = ax_ts.plot(t, x, color="#1565C0", lw=2.0, label="ball_x (m)")
    l2 = ax_ts.plot(t, y, color="#EF6C00", lw=2.0, label="ball_y (m)")
    ax_ts.axhline(0, color="#9E9E9E", lw=0.8, ls="--")
    ax_ts.set_xlabel("Time (seconds)", fontsize=10)
    ax_ts.set_ylabel("Position (meters)", fontsize=10)
    ax_ts.set_xlim(t.min(), t.max())
    ax_ts.grid(True, alpha=0.3)

    ax_speed = ax_ts.twinx()
    l3 = ax_speed.fill_between(t, 0, speed_mps, color="#8E24AA", alpha=0.18, label="Ball speed (m/s)")
    l4 = ax_speed.plot(t, speed_mps, color="#8E24AA", lw=1.2, alpha=0.8)
    ax_speed.set_ylabel("Speed (m/s)", color="#6A1B9A", fontsize=10)
    ax_speed.tick_params(axis="y", labelcolor="#6A1B9A")
    ax_speed.set_ylim(0, max(speed_mps.max() * 1.15, 1.0))

    lines = l1 + l2 + [l3]
    labels = [line.get_label() for line in lines]
    ax_ts.legend(lines, labels, loc="upper left", ncol=3, fontsize=9, frameon=True)
    ax_ts.set_title("Ball Coordinates & Instantaneous Speed Over Time", fontsize=11, fontweight="bold")

    saved_path: Path | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
        saved_path = output_path
        print(f"Saved ball movement visualisation to {output_path}")

    if show:
        plt.show()
    plt.close(fig)
    return saved_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualise ball movement for a tracking sequence.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to tracking CSV.")
    parser.add_argument("--dataset", default="test_data_1", help="Dataset name (default: test_data_1).")
    parser.add_argument("--sequence", default="sequence_1", help="Sequence ID (default: sequence_1).")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "sequence_1_ball_movement.png",
        help="Output PNG path.",
    )
    parser.add_argument("--show", action="store_true", help="Display the interactive matplotlib window.")
    args = parser.parse_args()

    plot_ball_sequence(
        csv_path=args.csv,
        dataset=args.dataset,
        sequence_id=args.sequence,
        output_path=args.output,
        show=args.show,
    )


if __name__ == "__main__":
    main()
