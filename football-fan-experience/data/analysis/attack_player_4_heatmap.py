"""Heatmap and positional analysis for attack_player_4 across all sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Circle, Rectangle

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = DATA_DIR / "soccer_tracking_data.csv"

PITCH_HALF_X = 52.5
PITCH_HALF_Y = 34.0


def draw_pitch(ax: matplotlib.axes.Axes, dark: bool = True) -> None:
    """Draw a 105m x 68m soccer pitch centered at (0, 0)."""
    bg = "#162619" if dark else "#2E7D32"
    line_color = "#D8E6DC" if dark else "#FFFFFF"
    lw = 1.15

    ax.set_facecolor(bg)
    ax.add_patch(
        Rectangle(
            (-PITCH_HALF_X, -PITCH_HALF_Y),
            2 * PITCH_HALF_X,
            2 * PITCH_HALF_Y,
            fill=False,
            edgecolor=line_color,
            linewidth=lw,
            zorder=4,
        )
    )
    ax.plot([0, 0], [-PITCH_HALF_Y, PITCH_HALF_Y], color=line_color, lw=lw, zorder=4)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, edgecolor=line_color, lw=lw, zorder=4))
    ax.add_patch(Circle((0, 0), 0.35, color=line_color, zorder=4))

    for side in (-1, 1):
        goal_x = side * PITCH_HALF_X
        pen_x = goal_x - 16.5 if side == 1 else goal_x
        box_x = goal_x - 5.5 if side == 1 else goal_x
        g_x = goal_x if side == 1 else goal_x - 2.0
        spot_x = side * (PITCH_HALF_X - 11.0)
        theta1, theta2 = (127, 233) if side == 1 else (-53, 53)

        ax.add_patch(Rectangle((pen_x, -20.16), 16.5, 40.32, fill=False, edgecolor=line_color, lw=lw, zorder=4))
        ax.add_patch(Rectangle((box_x, -9.16), 5.5, 18.32, fill=False, edgecolor=line_color, lw=lw, zorder=4))
        ax.add_patch(Rectangle((g_x, -3.66), 2.0, 7.32, fill=False, edgecolor=line_color, lw=lw, zorder=4))
        ax.add_patch(Circle((spot_x, 0), 0.3, color=line_color, zorder=4))
        ax.add_patch(
            Arc((spot_x, 0), 18.3, 18.3, angle=0, theta1=theta1, theta2=theta2, edgecolor=line_color, lw=lw, zorder=4)
        )

    ax.set_xlim(-PITCH_HALF_X - 3.0, PITCH_HALF_X + 3.0)
    ax.set_ylim(-PITCH_HALF_Y - 3.0, PITCH_HALF_Y + 3.0)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8)


def gaussian_smooth_2d(grid: np.ndarray, sigma_x: float, sigma_y: float) -> np.ndarray:
    """Separable 2D Gaussian smoothing using pure NumPy."""
    def _kernel(sigma: float) -> np.ndarray:
        radius = max(1, int(np.ceil(3.0 * sigma)))
        coords = np.arange(-radius, radius + 1, dtype=np.float64)
        k = np.exp(-0.5 * (coords / sigma) ** 2)
        return k / k.sum()

    kx = _kernel(sigma_x)
    ky = _kernel(sigma_y)

    # Convolve along axis 0 (y) then axis 1 (x)
    pad_y = len(ky) // 2
    padded = np.pad(grid, ((pad_y, pad_y), (0, 0)), mode="edge")
    out_y = np.apply_along_axis(lambda col: np.convolve(col, ky, mode="valid"), 0, padded)

    pad_x = len(kx) // 2
    padded_x = np.pad(out_y, ((0, 0), (pad_x, pad_x)), mode="edge")
    return np.apply_along_axis(lambda row: np.convolve(row, kx, mode="valid"), 1, padded_x)


def compute_smooth_density(
    x: np.ndarray,
    y: np.ndarray,
    nx: int = 105,
    ny: int = 68,
    sigma: float = 3.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a smooth 2D pitch density surface over [-52.5, 52.5] x [-34, 34]."""
    x_edges = np.linspace(-PITCH_HALF_X, PITCH_HALF_X, nx + 1)
    y_edges = np.linspace(-PITCH_HALF_Y, PITCH_HALF_Y, ny + 1)
    hist, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    density = gaussian_smooth_2d(hist.T, sigma_x=sigma, sigma_y=sigma)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    return x_centers, y_centers, density


def build_heat_cmap() -> LinearSegmentedColormap:
    """Transparent-to-hot colormap so pitch markings remain crisp underneath."""
    return LinearSegmentedColormap.from_list(
        "pitch_heat",
        [
            (0.00, (0.09, 0.15, 0.10, 0.00)),
            (0.18, (0.13, 0.35, 0.55, 0.45)),
            (0.45, (0.95, 0.58, 0.11, 0.78)),
            (0.75, (0.94, 0.23, 0.12, 0.90)),
            (1.00, (1.00, 0.96, 0.65, 0.97)),
        ],
    )


def analyse_player(
    csv_path: Path = DEFAULT_CSV,
    player: str = "attack_player_4",
    output_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Generate a 4-panel heatmap and positional analysis figure for a player."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    x_col, y_col = f"{player}_x", f"{player}_y"
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Columns {x_col!r}/{y_col!r} not found in {csv_path}")

    x = df[x_col].to_numpy()
    y = df[y_col].to_numpy()
    dist_ball = np.hypot(x - df["ball_x"].to_numpy(), y - df["ball_y"].to_numpy())
    near_mask = dist_ball <= 5.0
    n_seq = df.groupby(["dataset", "sequence_id"]).ngroups

    xc, yc, dens_all = compute_smooth_density(x, y, sigma=3.4)
    peak_iy, peak_ix = np.unravel_index(np.argmax(dens_all), dens_all.shape)
    peak_x, peak_y = float(xc[peak_ix]), float(yc[peak_iy])
    mean_x, mean_y = float(x.mean()), float(y.mean())

    _, _, dens_ball = compute_smooth_density(x[near_mask], y[near_mask], sigma=3.8)
    bpeak_iy, bpeak_ix = np.unravel_index(np.argmax(dens_ball), dens_ball.shape)
    bpeak_x, bpeak_y = float(xc[bpeak_ix]), float(yc[bpeak_iy])
    bmean_x, bmean_y = float(x[near_mask].mean()), float(y[near_mask].mean())

    heat_cmap = build_heat_cmap()

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160, constrained_layout=True)
    fig.suptitle(
        f"Positional Heatmap Analysis — {player} ({len(df):,} frames across all {n_seq} sequences, Attacking →)",
        fontsize=14,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # Panel 1: Overall Positional Density Heatmap
    # ------------------------------------------------------------------
    ax1 = axes[0, 0]
    draw_pitch(ax1, dark=True)
    im1 = ax1.imshow(
        dens_all,
        origin="lower",
        extent=[-PITCH_HALF_X, PITCH_HALF_X, -PITCH_HALF_Y, PITCH_HALF_Y],
        cmap=heat_cmap,
        aspect="equal",
        zorder=2,
    )
    # Contours enclosing the densest core zones
    levels = [dens_all.max() * frac for frac in (0.35, 0.65, 0.85)]
    ax1.contour(xc, yc, dens_all, levels=levels, colors=["#FFD54F", "#FF7043", "#FFFFFF"], linewidths=1.0, zorder=3)
    ax1.scatter(mean_x, mean_y, s=110, marker="o", color="#00E5FF", edgecolor="#000000", lw=1.2, zorder=6,
                label=f"Mean ({mean_x:+.1f}m, {mean_y:+.1f}m)")
    ax1.scatter(peak_x, peak_y, s=150, marker="*", color="#FFFFFF", edgecolor="#000000", lw=1.0, zorder=7,
                label=f"Peak Density ({peak_x:+.1f}m, {peak_y:+.1f}m)")
    ax1.legend(loc="lower right", frameon=True, facecolor="#111111", edgecolor="#CCCCCC", labelcolor="#FFFFFF", fontsize=8)
    ax1.set_title("1. Full-Sequence Positional Heatmap (All 12,457 Frames)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Pitch X (m)")
    ax1.set_ylabel("Pitch Y (m)")
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.032, pad=0.02)
    cbar1.set_label("Smoothed Frame Density", fontsize=8.5)

    # ------------------------------------------------------------------
    # Panel 2: 3x3 Tactical Zone Occupancy Grid
    # ------------------------------------------------------------------
    ax2 = axes[0, 1]
    draw_pitch(ax2, dark=True)
    x_thirds = [-PITCH_HALF_X, -17.5, 17.5, PITCH_HALF_X]
    y_lanes = [-PITCH_HALF_Y, -11.33, 11.33, PITCH_HALF_Y]
    x_bounds = [-np.inf, -17.5, 17.5, np.inf]
    y_bounds = [-np.inf, -11.33, 11.33, np.inf]
    third_names = ["Def. Third", "Mid. Third", "Att. Third"]
    lane_names = ["Right (y<0)", "Central", "Left (y>0)"]

    zone_all = np.zeros((3, 3))
    zone_ball = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            in_x = (x >= x_bounds[j]) & (x < x_bounds[j + 1])
            in_y = (y >= y_bounds[i]) & (y < y_bounds[i + 1])
            m = in_x & in_y
            zone_all[i, j] = m.mean() * 100.0
            zone_ball[i, j] = (m & near_mask).sum() / near_mask.sum() * 100.0

    vmax = zone_all.max()
    for i in range(3):
        for j in range(3):
            pct = zone_all[i, j]
            bpct = zone_ball[i, j]
            alpha = 0.12 + 0.68 * (pct / vmax)
            ax2.add_patch(
                Rectangle(
                    (x_thirds[j], y_lanes[i]),
                    x_thirds[j + 1] - x_thirds[j],
                    y_lanes[i + 1] - y_lanes[i],
                    facecolor="#FF6F00",
                    alpha=alpha,
                    edgecolor="#FFFFFF",
                    linewidth=1.1,
                    linestyle="--",
                    zorder=2,
                )
            )
            cx = 0.5 * (x_thirds[j] + x_thirds[j + 1])
            cy = 0.5 * (y_lanes[i] + y_lanes[i + 1])
            ax2.text(
                cx,
                cy,
                f"{pct:.1f}%\n(ball: {bpct:.1f}%)",
                ha="center",
                va="center",
                color="#FFFFFF",
                fontsize=9.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#000000", ec="none", alpha=0.45),
                zorder=6,
            )

    for j, tname in enumerate(third_names):
        ax2.text(0.5 * (x_thirds[j] + x_thirds[j + 1]), PITCH_HALF_Y + 1.2, tname,
                 ha="center", va="bottom", color="#FFFFFF", fontsize=8.5, fontweight="bold")
    for i, lname in enumerate(lane_names):
        ax2.text(PITCH_HALF_X + 1.0, 0.5 * (y_lanes[i] + y_lanes[i + 1]), lname,
                 ha="left", va="center", color="#FFFFFF", fontsize=8, fontweight="bold", rotation=270)

    ax2.set_title("2. 3x3 Pitch Zone Occupancy (% All Frames | % Within 5m of Ball)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Pitch X (m)")
    ax2.set_ylabel("Pitch Y (m)")

    # ------------------------------------------------------------------
    # Panel 3: On-Ball / High-Involvement Heatmap (<= 5m from ball)
    # ------------------------------------------------------------------
    ax3 = axes[1, 0]
    draw_pitch(ax3, dark=True)
    im3 = ax3.imshow(
        dens_ball,
        origin="lower",
        extent=[-PITCH_HALF_X, PITCH_HALF_X, -PITCH_HALF_Y, PITCH_HALF_Y],
        cmap=heat_cmap,
        aspect="equal",
        zorder=2,
    )
    ax3.scatter(bmean_x, bmean_y, s=110, marker="o", color="#00E5FF", edgecolor="#000000", lw=1.2, zorder=6,
                label=f"On-ball Mean ({bmean_x:+.1f}m, {bmean_y:+.1f}m)")
    ax3.scatter(bpeak_x, bpeak_y, s=150, marker="*", color="#FFFFFF", edgecolor="#000000", lw=1.0, zorder=7,
                label=f"On-ball Peak ({bpeak_x:+.1f}m, {bpeak_y:+.1f}m)")
    ax3.legend(loc="lower left", frameon=True, facecolor="#111111", edgecolor="#CCCCCC", labelcolor="#FFFFFF", fontsize=8)
    ax3.set_title(
        f"3. High-Involvement Heatmap (Within 5m of Ball: {near_mask.sum():,} frames / {near_mask.mean()*100:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax3.set_xlabel("Pitch X (m)")
    ax3.set_ylabel("Pitch Y (m)")
    cbar3 = fig.colorbar(im3, ax=ax3, fraction=0.032, pad=0.02)
    cbar3.set_label("On-Ball Density", fontsize=8.5)

    # ------------------------------------------------------------------
    # Panel 4: Per-Sequence Centroids (Role Consistency Check)
    # ------------------------------------------------------------------
    ax4 = axes[1, 1]
    draw_pitch(ax4, dark=True)
    seq_df = (
        df.groupby(["dataset", "sequence_id"], as_index=False)
        .agg(mean_x=(x_col, "mean"), mean_y=(y_col, "mean"), frames=("frame", "count"))
    )
    colors = {"test_data_1": "#4FC3F7", "test_data_2": "#FFB74D"}
    for ds, g in seq_df.groupby("dataset"):
        ax4.scatter(
            g["mean_x"],
            g["mean_y"],
            s=np.clip(g["frames"] * 0.45, 22, 160),
            color=colors.get(ds, "#FFFFFF"),
            alpha=0.82,
            edgecolor="#111111",
            lw=0.8,
            zorder=5,
            label=f"{ds} ({len(g)} seqs)",
        )
    # Draw 1-sigma ellipse / box around overall mean
    ax4.scatter(mean_x, mean_y, s=130, marker="X", color="#FF1744", edgecolor="#FFFFFF", lw=1.0, zorder=7,
                label=f"Grand Mean ({mean_x:+.1f}m, {mean_y:+.1f}m)")
    ax4.legend(loc="lower right", frameon=True, facecolor="#111111", edgecolor="#CCCCCC", labelcolor="#FFFFFF", fontsize=8)
    ax4.set_title("4. Per-Sequence Mean Positions (78 Sequences, Sized by Duration)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Pitch X (m)")
    ax4.set_ylabel("Pitch Y (m)")

    saved_path: Path | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160)
        saved_path = output_path
        print(f"Saved heatmap analysis to {output_path}")

    print(f"Overall mean: ({mean_x:+.2f}, {mean_y:+.2f}) | Peak density: ({peak_x:+.2f}, {peak_y:+.2f})")
    print(f"On-ball mean: ({bmean_x:+.2f}, {bmean_y:+.2f}) | On-ball peak: ({bpeak_x:+.2f}, {bpeak_y:+.2f})")

    if show:
        plt.show()
    plt.close(fig)
    return saved_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Heatmap & positional analysis for a tracking player.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to tracking CSV.")
    parser.add_argument("--player", default="attack_player_4", help="Player column prefix (default: attack_player_4).")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "attack_player_4_heatmap.png",
        help="Destination PNG path.",
    )
    parser.add_argument("--show", action="store_true", help="Open interactive matplotlib window.")
    args = parser.parse_args()

    analyse_player(csv_path=args.csv, player=args.player, output_path=args.output, show=args.show)


if __name__ == "__main__":
    main()
