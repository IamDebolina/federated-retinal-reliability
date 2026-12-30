"""Figures for the report page and for a paper (300 dpi PNG and vector PDF)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from common.config import CLASS_NAMES, Config  # noqa: E402
from common.io import load_json  # noqa: E402
from experiments.tables import (  # noqa: E402
    ARMS,
    LIMIT_ARMS,
    LOOP_ARMS,
    MODELS,
    TEST_SETS,
    limit_name,
    limit_result,
)

LABELS = {"coverage": "Retina area"}  # elsewhere, coverage is the share of accepted images
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"fedavg": "#257de0", "fedprox": "#f47230", "baseline": "#00b894"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])


def _axes(width=6.4, height=3.8, columns=1):
    figure, axes = plt.subplots(1, columns, figsize=(width, height), layout="constrained")
    for axis in np.atleast_1d(axes):
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(GRID)
        axis.tick_params(colors=MUTED, labelsize=9, length=0)
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    return figure, axes


def _label(axis, title, x, y):
    axis.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    axis.set_xlabel(x, fontsize=9, color=MUTED)
    axis.set_ylabel(y, fontsize=9, color=MUTED)


def _save(figure, folder: Path, name: str) -> str:
    figure.savefig(folder / f"{name}.png", dpi=300, facecolor="white")
    figure.savefig(folder / f"{name}.pdf", facecolor="white")
    plt.close(figure)
    return f"{name}.png"


def convergence(config: Config, folder: Path) -> str:
    figure, axes = _axes(10, 3.8, columns=2)
    for name in ("fedavg", "fedprox"):
        history = load_json(config.path(name, "history.json"))
        rounds = [row["round"] for row in history]
        drift = [
            np.mean([site["drift_from_global"] for site in row["sites"].values()])
            for row in history
        ]
        style = {"color": COLORS[name], "linewidth": 2, "marker": "o", "markersize": 5}
        axes[0].plot(rounds, [row["qwk"] for row in history], label=MODELS[name], **style)
        axes[1].plot(rounds, drift, label=MODELS[name], **style)
    best = max(row["qwk"] for row in load_json(config.path("baseline", "history.json")))
    axes[0].axhline(best, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    axes[0].annotate(
        f"Central baseline {best:.2f}", (0.02, best), xycoords=("axes fraction", "data"),
        xytext=(0, 4), textcoords="offset points", fontsize=8, color=MUTED,
    )
    _label(axes[0], "Validation agreement per round", "Communication round", "QWK")
    _label(axes[1], "How far sites move from the global model", "Communication round", "Distance")
    axes[1].set_ylim(bottom=0)
    for axis in axes:
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.legend(frameon=False, fontsize=9, labelcolor=INK)
    return _save(figure, folder, "figure1_training")


def grading(config: Config, folder: Path) -> str:
    """QWK of the three models with 95% bootstrap intervals."""
    final = load_json(config.path("evaluation", "final.json"))
    figure, axis = _axes(7, 3.8)
    for number, (name, label) in enumerate(MODELS.items()):
        rows = [final["models"][name][key] for key in TEST_SETS]
        x = np.arange(len(rows)) + (number - 1) * 0.24
        values = np.array([row["qwk"] for row in rows])
        low, high = np.array([row["qwk_interval"] for row in rows]).T
        errors = [np.maximum(values - low, 0), np.maximum(high - values, 0)]
        axis.bar(x, values, 0.22, color=COLORS[name], label=label)
        axis.errorbar(x, values, yerr=errors, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for position, value, top in zip(x, values, high):
            axis.annotate(
                f"{value:.2f}", (position, max(value, top)), xytext=(0, 4), ha="center",
                textcoords="offset points", fontsize=9, color=INK,
            )
    axis.set_xticks(range(len(TEST_SETS)), TEST_SETS.values())
    axis.grid(axis="x", visible=False)
    axis.set_ylim(top=1.1)
    _label(axis, "Agreement with the true grade (95% interval)", "", "QWK")
    figure.legend(
        *axis.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
        fontsize=9, labelcolor=INK,
    )
    return _save(figure, folder, "figure2_grading")


def reliability_diagram(config: Config, folder: Path) -> str:
    result = load_json(config.path("reliability", "calibration.json"))
    figure, axes = _axes(9, 4, columns=2)
    for axis, key, title in (
        (axes[0], "before", "Before calibration"), (axes[1], "after", "After calibration"),
    ):
        bins = result[f"bins_{key}"]
        axis.bar(
            [(b["low"] + b["high"]) / 2 for b in bins], [b["accuracy"] for b in bins],
            width=0.085, color=COLORS["fedavg"],
        )
        axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        axis.annotate("Perfect calibration", (0.16, 0.08), fontsize=8, color=MUTED)
        axis.set(xlim=(0, 1), ylim=(0, 1))
        _label(axis, f"{title} (ECE {result[key]['ece']:.3f})", "Confidence", "Actual accuracy")
    return _save(figure, folder, "figure3_calibration")


def risk_coverage(config: Config, folder: Path) -> str:
    final = load_json(config.path("evaluation", "final.json"))
    figure, axis = _axes()
    for (key, label), color in zip(
        TEST_SETS.items(),
        ("#257de0", "#f47230"),
    ):
        curve = final["reliability"][key]["risk_coverage"]
        axis.plot(
            [100 * p["coverage"] for p in curve], [100 * p["risk"] for p in curve],
            color=color, linewidth=2, label=label,
        )
    axis.axhline(100 * config.target_risk, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    axis.annotate(
        f"Target {config.target_risk:.0%}", (0.01, 100 * config.target_risk),
        xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
        fontsize=8, color=MUTED,
    )
    axis.set_ylim(bottom=0)
    _label(axis, "Error among the most confident cases", "Coverage (%)", "Error (%)")
    axis.legend(frameon=False, fontsize=9, labelcolor=INK)
    return _save(figure, folder, "figure4_risk_coverage")


def confusion(config: Config, folder: Path) -> str:
    final = load_json(config.path("evaluation", "final.json"))
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    for axis, (key, title) in zip(axes, TEST_SETS.items()):
        matrix = np.array(final["models"][final["selected"]][key]["confusion"])
        share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for (row, column), count in np.ndenumerate(matrix):
            color = "white" if share[row, column] > 0.5 else INK
            axis.text(column, row, count, ha="center", va="center", color=color, fontsize=9)
        ticks = [name.replace(" DR", "") for name in CLASS_NAMES]
        axis.set_xticks(range(5), ticks, rotation=30, ha="right")
        axis.set_yticks(range(5), ticks)
        axis.tick_params(colors=MUTED, labelsize=9, length=0)
        axis.spines[:].set_visible(False)
        _label(axis, title, "Predicted grade", "True grade")
    return _save(figure, folder, "figure5_confusion")


def drift(config: Config, folder: Path) -> str:
    summary = load_json(config.path("monitoring", "summary.json"))
    site = summary["shifted_site"]
    figure, axis = _axes(7.5, 4.6)
    for offset, (name, label, color) in zip(
        (-0.2, 0.2),
        ((f"site_{site}_normal", "Unchanged images", "#257de0"),
         (f"site_{site}_camera_change", "Simulated camera change", "#f47230")),
    ):
        rows = load_json(config.path("monitoring", f"{name}.json"))["features"]
        axis.barh(
            np.arange(len(rows)) + offset, [r["psi"] for r in rows], 0.34, color=color, label=label
        )
    names = [LABELS.get(row["feature"], row["feature"].capitalize()) for row in rows]
    axis.set_yticks(range(len(rows)), names)
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.axvline(0.25, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    _label(axis, f"Drift at Site {site}; dashed line is the 0.25 limit", "PSI", "")
    axis.legend(frameon=False, fontsize=9, labelcolor=INK)
    return _save(figure, folder, "figure6_drift")


def orchestrator(config: Config, folder: Path) -> str:
    """The same stream handled with and without the orchestrator."""
    ablation = load_json(config.path("evaluation", "final.json"))["ablation"]
    settings, colors = ablation["settings"], ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    figure, axes = _axes(10, 4.4, columns=2)
    panels = (
        ("wrong_per_100", 1, "Wrong AI answers per 100 images", "Wrong answers"),
        ("coverage", 100, "Images handled by the AI", "Coverage (%)"),
    )
    for axis, (key, factor, title, unit) in zip(axes, panels):
        for (arm, label), color, marker in zip(ARMS.items(), colors, "osD^v"):
            rows = [row for row in ablation["timeline"] if row["arm"] == arm]
            axis.plot(
                [row["batch"] for row in rows], [factor * row[key] for row in rows],
                color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor="white",
                label=label,
            )
        start = settings["change_at_batch"] - 0.5
        axis.axvline(start, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        axis.set_ylim(bottom=0, top=axis.get_ylim()[1] * 1.12)
        axis.annotate(
            "Camera change", (start, 0.97), xycoords=("data", "axes fraction"), xytext=(5, 0),
            textcoords="offset points", fontsize=8, color=MUTED, va="top",
        )
        axis.xaxis.get_major_locator().set_params(integer=True)
        _label(axis, title, f"Batch ({settings['batch_size']} images each)", unit)
    figure.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5,
        frameon=False, fontsize=9, labelcolor=INK,
    )
    return _save(figure, folder, "figure7_orchestrator")


def agentic_loop(config: Config, folder: Path) -> str:
    """Coverage and error with the loop, without it, and with one tool removed."""
    results = load_json(config.path("evaluation", "final.json"))["loop"]
    figure, axes = _axes(10, 4.2, columns=2)
    positions = np.arange(len(LOOP_ARMS))
    panels = (("coverage", "Images handled by the AI (%)"), ("selective_risk", "Error if used (%)"))
    for axis, (key, title) in zip(axes, panels):
        for offset, (name, label), color in zip(
            (-0.19, 0.19), TEST_SETS.items(), ("#257de0", "#f47230")
        ):
            values = [100 * (results[name][arm][key] or 0) for arm in LOOP_ARMS]
            axis.barh(positions + offset, values, 0.34, color=color, label=label)
            for position, value, arm in zip(positions + offset, values, LOOP_ARMS):
                empty = results[name][arm][key] is None
                axis.annotate(
                    "none accepted" if empty else f"{value:.1f}", (value, position),
                    xytext=(4, 0), va="center", textcoords="offset points", fontsize=8, color=INK,
                )
        axis.set_yticks(positions, LOOP_ARMS.values())
        axis.invert_yaxis()
        axis.grid(axis="y", visible=False)
        axis.margins(x=0.12)
        _label(axis, title, "", "")
    axes[1].tick_params(labelleft=False)
    figure.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
        frameon=False, fontsize=9, labelcolor=INK,
    )
    return _save(figure, folder, "figure8_agentic_loop")


def error_limits(config: Config, folder: Path) -> str:
    """Coverage and error of three ways of working at every error limit."""
    rows = load_json(config.path("evaluation", "limits.json"))["limits"]
    figure, axes = plt.subplots(
        2, 2, figsize=(10, 6.6), layout="constrained", sharex=True, sharey="row"
    )
    x = np.arange(len(rows))
    for column, (test_set, name) in enumerate(TEST_SETS.items()):
        for line, key, unit in (
            (0, "coverage", "Handled by the AI (%)"), (1, "selective_risk", "Error if used (%)"),
        ):
            axis = axes[line, column]
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color(GRID)
            axis.tick_params(colors=MUTED, labelsize=9, length=0, labelleft=True)
            axis.grid(color=GRID, linewidth=0.8)
            axis.set_axisbelow(True)
            for (arm, label), color, marker in zip(
                LIMIT_ARMS.items(), ("#257de0", "#f47230", "#00b894"), "osD"
            ):
                found = [limit_result(row, test_set, arm)[key] for row in rows]
                # No accepted image means no error to show, not an error of zero.
                values = [np.nan if value is None else 100 * value for value in found]
                axis.plot(x, values, color=color, marker=marker, linewidth=2, markersize=6,
                          markeredgecolor="white", label=label)
            if key == "selective_risk":
                axis.plot(x, [100 * row["limit"] for row in rows], color=MUTED, linewidth=1.5,
                          linestyle=(0, (4, 3)), label="The error limit")
            axis.set_xticks(x, [limit_name(row) for row in rows])
            axis.set_xlim(-0.3, len(rows) - 0.7)
            _label(axis, name if line == 0 else "", "Error limit" if line else "", unit)
    for axis in axes[:, 0]:
        axis.set_ylim(bottom=0)
    figure.legend(
        *axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4,
        frameon=False, fontsize=9, labelcolor=INK,
    )
    return _save(figure, folder, "figure9_error_limits")


def make_all(config: Config, folder: Path) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    figures = (
        convergence, grading, reliability_diagram, risk_coverage, confusion, drift, orchestrator,
        agentic_loop, error_limits,
    )
    return {make.__name__: make(config, folder) for make in figures}
