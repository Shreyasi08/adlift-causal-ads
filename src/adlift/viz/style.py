"""One consistent static-figure style (matplotlib) for report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from adlift.config import PROJECT_ROOT  # noqa: E402

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Fixed categorical order (validated reference palette); assign in order, never cycle.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#8a8a8a"  # neutral reference lines (targets, thresholds)


def apply_style() -> None:
    """Set global matplotlib rcParams for report figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "font.family": "sans-serif",
            "figure.titlesize": 12,
            "figure.titleweight": "bold",
        }
    )


def save_figure(fig: Figure, name: str, out_dir: Path = FIGURES_DIR) -> Path:
    """Save ``fig`` as ``<out_dir>/<name>.png`` at 300 dpi and return the path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return path
