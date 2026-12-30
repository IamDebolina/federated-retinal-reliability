"""One look for every figure: sizes for a two-column journal page, restrained colours."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

WIDTH = 7.16  # inches, the full text width of an IEEE page
INK, MUTED, GRID = "#1a1a1a", "#5f5f5f", "#e6e6e6"
# Checked for colour-blind separation. Every series also has its own marker or its own row.
BASE, CONFIDENCE, MONITORING, AGENTIC = "#6b6b6b", "#0072B2", "#009E73", "#D55E00"
CORRECT, WRONG, REFERRED = "#8fa3b8", "#a50f15", "#ececec"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.titlesize": 10, "figure.titleweight": "bold",
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "ytick.labelcolor": INK,
    "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "xtick.major.width": 0.6, "legend.frameon": False, "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none",  # keep text editable
    "svg.hashsalt": "research-figures",
})


def new_figure(rows: int, columns: int, height: float, title: str, **options):
    figure, axes = plt.subplots(
        rows, columns, figsize=(WIDTH, height), layout="constrained", squeeze=False, **options
    )
    figure.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.04, hspace=0.05)
    figure.suptitle(title, x=0.008, ha="left")
    return figure, axes


def percent_axis(axis, label: str, top: float, which: str = "x", ticks: int = 5) -> None:
    """A percentage axis that always starts at zero."""
    getattr(axis, f"set_{which}lim")(0, top)
    getattr(axis, f"set_{which}label")(label)
    target = getattr(axis, f"{which}axis")
    target.set_major_formatter(PercentFormatter(100, decimals=0))
    target.set_major_locator(plt.MaxNLocator(ticks, steps=[1, 2, 2.5, 5, 10]))


def round_top(largest: float) -> float:
    """A tidy upper limit with room for labels. Data above it would be hidden, so never less."""
    for top in (20, 30, 40, 50, 60, 80, 100):
        if largest * 1.12 <= top:
            return top
    return 105


def save(figure, folder: Path, name: str, stand_in: bool) -> None:
    if stand_in:
        figure.text(0.5, 0.5, "STAND-IN IMAGES\nNOT RESULTS", ha="center", va="center",
                    rotation=25, fontsize=44, color="#c00000", alpha=0.3, zorder=99)
    figure.savefig(folder / f"{name}.png", dpi=300)
    figure.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(folder / f"{name}.svg", metadata={"Date": None})
    plt.close(figure)
