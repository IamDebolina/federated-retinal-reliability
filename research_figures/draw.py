"""Draw the paper figures from the collected decisions:  python -m research_figures.draw

Needs only numpy, pandas, matplotlib and the files in research_figures/data. No model, no images.
Every number in a figure, a caption or an interpretation is computed from those files.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

from research_figures.intervals import risk_curve, summarize, summarize_streams, wilson
from research_figures.style import (
    AGENTIC,
    BASE,
    CONFIDENCE,
    CORRECT,
    GRID,
    INK,
    MONITORING,
    MUTED,
    REFERRED,
    WRONG,
    new_figure,
    percent_axis,
    round_top,
    save,
)

SETS = {
    "internal_test": "Internal test (Sites A, B, C)",
    "camera_change": "Internal test (Site B), simulated camera change",
    "site_D": "Held-out evaluation (Site D)",
}
TRADE_OFF = {
    "base": ("Base classifier, no abstention", BASE, "s"),
    "confidence": ("Confidence-based abstention", CONFIDENCE, "o"),
    "full": ("Full agentic workflow", AGENTIC, "D"),
}
ABLATION = {
    "full": "Full agentic workflow",
    "no_enhance": "Without image enhancement",
    "no_views": "Without multi-view evaluation",
    "no_second_opinion": "Without second-model check",
    "single_pass": "Single-pass baseline",
}
SAVED_ARMS = {"loop": "full", "no_loop": "single_pass"}  # names in limits.json; others match
# Figure 3: name, colour, arm in the camera-change streams, arm in the image-level decisions.
APPROACHES = [
    ("Model only", BASE, "model_only", "base"),
    ("Fixed threshold", CONFIDENCE, "fixed_threshold", "confidence"),
    ("Monitoring-enabled", MONITORING, "orchestrator", None),
    ("Full agentic workflow", AGENTIC, "agentic_loop", "full"),
]
HALO = [withStroke(linewidth=2, foreground="white")]  # keeps labels readable over lines
RISK, COVERAGE = "Error rate among accepted (%)", "Coverage (%)"


def pick(table: pd.DataFrame, **where) -> pd.Series:
    for column, value in where.items():
        table = table[table[column] == value]
    return table.iloc[0]


def error_bars(axis, x: float, y: float, row, direction: str, color: str) -> None:
    if np.isfinite([row.low, row.high, row.value]).all():
        # A bootstrap interval may just miss the estimate; a bar cannot have negative length.
        reach = [[100 * max(row.value - row.low, 0)], [100 * max(row.high - row.value, 0)]]
        axis.errorbar(x, y, **{f"{direction}err": reach}, fmt="none", ecolor=color,
                      elinewidth=1.1, capsize=2.2, capthick=1.1, zorder=3)


def highest(*tables: pd.DataFrame) -> float:
    values = pd.concat([table[["value", "high"]].stack() for table in tables])
    return 100 * float(values.max()) if len(values) else 0.0


def _approved(arm: str, facts: dict) -> bool:
    """The saved confidence limit may have failed the target. Then the system never uses it."""
    return arm != "confidence" or facts["policy_target_met"]


def _marker(arm: str, color: str, facts: dict) -> dict:
    if _approved(arm, facts):
        # A larger circle stays visible under the diamond.
        size = 9.5 if arm == "confidence" else 5.5
        return {"color": color, "markersize": size, "markeredgecolor": "white",
                "markeredgewidth": 0.8}
    return {"color": color, "markersize": 6, "markerfacecolor": "white", "markeredgewidth": 1.4}


def other_limits(limits: list[dict], name: str) -> dict[tuple, list[str]]:
    """The agentic workflow at the other error limits: point (in %) to the limits that gave it.

    A limit that accepted nothing has no error rate, so it has no point.
    """
    points: dict[tuple, list[str]] = {}
    for row in limits:
        result = row["loop"][name]["loop"]
        if not row["main"] and result["selective_risk"] is not None:
            place = (100 * result["coverage"], 100 * result["selective_risk"])
            points.setdefault(place, []).append(f"{row['limit']:.0%}")
    return points


def label_groups(points: dict[tuple, list[str]], apart: float = 6.0) -> list[tuple]:
    """One label for points too close to label separately: (x, y, text), at the leftmost point."""
    groups: list[tuple] = []
    last = -np.inf
    for (across, up), labels in sorted(points.items()):
        if across - last < apart:
            x, y, text = groups[-1]
            groups[-1] = (x, max(y, up), ", ".join([text, *labels]))
        else:
            groups.append((across, up, ", ".join(labels)))
        last = across
    return groups


def figure1(curves: dict, metrics, facts, folder: Path, limits: list[dict] = ()) -> None:
    """Coverage against selective risk. curves holds a risk_curve table for each set."""
    names = ("internal_test", "site_D")
    figure, axes = new_figure(1, 2, 3.45, "Coverage and selective risk", sharey=True)
    top = 0.0
    for axis, name, letter in zip(axes[0], names, "ab"):
        curve = 100 * curves[name]
        axis.fill_between(curve["coverage"], curve["low"], curve["high"], color=CONFIDENCE,
                          alpha=0.13, linewidth=0)
        axis.plot(curve["coverage"], curve["risk"], color=CONFIDENCE, linewidth=1.3, alpha=0.75)
        axis.axhline(100 * facts["target_risk"], color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
        top = max(top, curve["high"].max())
        for arm, (label, color, marker) in TRADE_OFF.items():
            x = pick(metrics, set=name, arm=arm, metric="coverage")
            y = pick(metrics, set=name, arm=arm, metric="selective_risk")
            if not x.accepted:
                note = f"{label}: no image accepted at the {facts['target_risk']:.0%} limit"
                axis.text(0.03, 0.95, note, transform=axis.transAxes, fontsize=7, color=INK,
                          va="top")
                continue
            error_bars(axis, 100 * x.value, 100 * y.value, y, "y", color)
            if arm != "base":
                error_bars(axis, 100 * x.value, 100 * y.value, x, "x", color)
            axis.plot(100 * x.value, 100 * y.value, marker, zorder=5, clip_on=False,
                      **_marker(arm, color, facts))
            top = max(top, 100 * np.nanmax([y.value, y.high]))
        others = other_limits(limits, name)
        for across, up in others:
            axis.plot(across, up, "D", color=AGENTIC, markersize=4.5, markerfacecolor="white",
                      markeredgewidth=1.1, zorder=4, clip_on=False)
            top = max(top, up)
        groups = label_groups(others)
        for across, up, text in groups:
            # Only the last label goes above, so that neighbouring labels cannot stack.
            place = (-5, 4) if (across, up, text) == groups[-1] else (3, -12)
            axis.annotate(text, (across, up), xytext=place, fontsize=6.5, color=INK,
                          textcoords="offset points", ha="right" if place[0] < 0 else "center",
                          zorder=6, path_effects=HALO)
        axis.set_title(f"({letter}) {SETS[name]}, n = {x.n:,}")
        percent_axis(axis, COVERAGE, 104)
        axis.set_xticks(range(0, 101, 20))
    percent_axis(axes[0, 0], RISK, round_top(top), "y")
    axes[0, 1].tick_params(labelleft=False)
    drawn = set(metrics[metrics["set"].isin(names) & (metrics["accepted"] > 0)]["arm"])
    handles = [
        Line2D([], [], marker=marker, linestyle="", **_marker(arm, color, facts),
               label=label + ("" if _approved(arm, facts) else " (limit missed the target)"))
        for arm, (label, color, marker) in TRADE_OFF.items() if arm in drawn
    ]
    if any(other_limits(limits, name) for name in names):
        handles.append(Line2D([], [], color=AGENTIC, marker="D", linestyle="", markersize=4.5,
                              markerfacecolor="white", markeredgewidth=1.1,
                              label="Agentic workflow, other error limits"))
    handles += [
        Line2D([], [], color=CONFIDENCE, linewidth=1.3, alpha=0.75, label="All confidence limits"),
        Line2D([], [], color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)),
               label=f"Error target ({facts['target_risk']:.0%})"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=3 if len(handles) > 4 else 2)
    save(figure, folder, "figure1_coverage_selective_risk", facts["stand_in"])


def loop_is_on(facts: dict) -> bool:
    """False when the validation search kept "no re-examination". Then every arm is one rule."""
    return facts["loop_settings"]["loop_threshold"] is not None


def ablation_at_other_limit(limits: list[dict]) -> tuple[float, pd.DataFrame] | None:
    """The ablation at the strictest other limit where validation switched the loop on.

    limits.json holds totals, not images, so the intervals are Wilson intervals.
    """
    active = [row for row in limits
              if not row["main"] and row["loop_settings"]["loop_threshold"] is not None]
    if not active:
        return None
    chosen, rows = min(active, key=lambda row: row["limit"]), []
    for name, arms in chosen["loop"].items():
        for arm, result in arms.items():
            n, kept = result["n"], result["accepted"]
            errors = round((result["selective_risk"] or 0) * kept)
            low, high = wilson(errors, kept) if kept else (np.nan, np.nan)
            rows.append({
                "set": name, "arm": SAVED_ARMS.get(arm, arm), "metric": "selective_risk", "n": n,
                "accepted": kept, "errors": errors, "value": errors / kept if kept else np.nan,
                "low": low, "high": high,
            })
    return chosen["limit"], pd.DataFrame(rows)


def figure2(metrics, facts, folder: Path, limit: float | None = None) -> None:
    """The full workflow with one component removed at a time."""
    sets = [name for name in SETS if name in set(metrics["set"])]
    title = "Contribution of each agentic component"
    if limit is not None:
        title += f" ({limit:.0%} error limit)"
    figure, axes = new_figure(len(sets), 2, 0.6 + 1.9 * len(sets), title, sharey=True,
                              gridspec_kw={"width_ratios": [1.25, 1]})
    risks = metrics[(metrics["metric"] == "selective_risk") & metrics["arm"].isin(ABLATION)]
    top = round_top(highest(risks))
    y = np.arange(len(ABLATION))
    last = len(sets) - 1
    for row, name in enumerate(sets):
        left, right = axes[row]
        for place, arm in zip(y, ABLATION):
            risk = pick(metrics, set=name, arm=arm, metric="selective_risk")
            wrong = 100 * risk.errors / risk.n
            right_answers = 100 * (risk.accepted - risk.errors) / risk.n
            referred = 100 - wrong - right_answers
            start = 0.0
            for share, color in (
                (right_answers, CORRECT), (wrong, WRONG), (referred, REFERRED)
            ):
                left.barh(place, share, 0.62, left=start, color=color, edgecolor="white",
                          linewidth=0.8)
                start += share
            # Room for the number: inside the referred part, else to the right of the bar.
            inside = referred >= 15
            left.text(98.5 if inside else 101.5, place, f"{referred:.1f}%", va="center",
                      ha="right" if inside else "left", fontsize=7, color=INK)
            if risk.accepted:
                error_bars(right, 100 * risk.value, place, risk, "x", INK)
                right.plot(100 * risk.value, place, "o", color=INK, markersize=5,
                           markerfacecolor=INK if arm == "full" else "white", zorder=5)
            right.text(1.02, place, f"{risk.errors}/{risk.accepted}", va="center", fontsize=7,
                       color=MUTED, transform=right.get_yaxis_transform())
        full = pick(metrics, set=name, arm="full", metric="selective_risk")
        if full.accepted:
            right.axvline(100 * full.value, color=MUTED, linewidth=0.7, linestyle=(0, (2, 2)))
        left.set_yticks(y, ABLATION.values())
        left.invert_yaxis() if row == 0 else None
        for axis in (left, right):
            axis.grid(axis="y", visible=False)
        right.text(1.02, 1.03, "wrong/accepted", transform=right.transAxes, fontsize=7,
                   color=MUTED)
        left.set_title(f"({'abc'[row]}) {SETS[name]}, n = {full.n:,}")
        percent_axis(left, "Share of images (%)" if row == last else "", 112)
        left.set_xticks(range(0, 101, 20))
        percent_axis(right, RISK if row == last else "", top)
    handles = [
        Patch(color=CORRECT, label="Accepted, correct grade"),
        Patch(color=WRONG, label="Accepted, wrong grade"),
        Patch(facecolor=REFERRED, label="Referred to a clinician (rate shown)"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=3)
    save(figure, folder, "figure2_component_ablation", facts["stand_in"])


def figure3(metrics, streams, facts, folder: Path) -> None:
    """Four approaches before and after a camera change, and on held-out Site D."""
    figure, axes = new_figure(2, 2, 4.7, "Reliability under distribution shift", sharey=True)
    ours = metrics[(metrics["set"] == "site_D") & metrics["arm"].isin(TRADE_OFF)]
    top = round_top(highest(
        streams[streams["metric"] == "selective_risk"], ours[ours["metric"] == "selective_risk"]
    ))
    y = np.arange(len(APPROACHES))
    for column, (metric, label) in enumerate((("coverage", COVERAGE), ("selective_risk", RISK))):
        shift, held_out = axes[:, column]
        for place, (_, color, stream_arm, image_arm) in zip(y, APPROACHES):
            shown = []
            for phase, offset in (("normal", -0.17), ("changed", 0.17)):
                row = pick(streams, phase=phase, arm=stream_arm, metric=metric)
                if np.isnan(row.value):
                    shown.append("original" if phase == "normal" else "changed")
                    continue
                error_bars(shift, 100 * row.value, place + offset, row, "x", color)
                shift.plot(100 * row.value, place + offset, "o" if phase == "normal" else "D",
                           color=color, markersize=5.5 if phase == "normal" else 5, zorder=5,
                           markerfacecolor="white" if phase == "normal" else color, clip_on=False)
            if shown:
                shift.text(1, place, f"None accepted ({', '.join(shown)})", fontsize=7,
                           color=MUTED, va="center")
            if image_arm is None:
                held_out.text(1.5 * top / 100 if column else 1.5, place, "Not evaluated",
                              fontsize=7, color=MUTED, va="center", style="italic")
                continue
            row = pick(metrics, set="site_D", arm=image_arm, metric=metric)
            if row.accepted == 0 or not _approved(image_arm, facts):
                held_out.text(1, place, "None accepted", fontsize=7, color=MUTED, va="center")
                continue
            error_bars(held_out, 100 * row.value, place, row, "x", color)
            held_out.plot(100 * row.value, place, "s", color=color, markersize=5.5, zorder=5,
                          clip_on=False)
        for axis in (shift, held_out):
            axis.grid(axis="y", visible=False)
            for edge in y[:-1] + 0.5:
                axis.axhline(edge, color=GRID, linewidth=0.6)
            percent_axis(axis, label, 104 if metric == "coverage" else top)
            if metric == "coverage":
                axis.set_xticks(range(0, 101, 20))
    axes[0, 0].set_yticks(y, [name for name, *_ in APPROACHES])
    axes[0, 0].set_ylim(len(y) - 0.5, -0.5)
    stream = facts["stream"]
    axes[0, 0].set_title(f"(a) Site {stream['site']} test images, n = {stream['images_available']}")
    axes[1, 0].set_title(f"(b) {SETS['site_D']}, n = {ours['n'].iloc[0]:,}")
    handles = [
        Line2D([], [], color=INK, marker="o", markerfacecolor="white", linestyle="", markersize=5.5,
               label="Original images"),
        Line2D([], [], color=INK, marker="D", linestyle="", markersize=5,
               label="Simulated camera change"),
        Line2D([], [], color=INK, marker="s", linestyle="", markersize=5.5,
               label="Held-out Site D images"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=3)
    save(figure, folder, "figure3_distribution_shift", facts["stand_in"])


# Text -----------------------------------------------------------------------------------------

def share(row) -> str:
    if np.isnan(row.value):
        return "undefined, because no image was accepted"
    text = f"{100 * row.value:.1f}%"
    if np.isnan(row.low):
        return text
    return f"{text} (95% CI {100 * row.low:.1f} to {100 * row.high:.1f})"


def change(row, what: str) -> str:
    """How the full workflow differs from this row, stated without a claim of significance."""
    if np.isnan(row.minus_full):
        return f"{what} cannot be compared, because one of the two accepted nothing"
    if row.minus_full == row.minus_full_low == row.minus_full_high == 0:
        return f"{what} unchanged"
    # Adding 0.0 turns a rounded "-0.0" into "0.0".
    value, low, high = (
        round(-100 * number, 1) + 0.0
        for number in (row.minus_full, row.minus_full_high, row.minus_full_low)
    )
    text = f"{what} {value:+.1f} percentage points"
    if np.isnan(low):
        return text
    clear = "excludes" if low > 0 or high < 0 else "includes"
    return f"{text} (95% CI {low:+.1f} to {high:+.1f}, which {clear} zero)"


def compare(table: pd.DataFrame, **where) -> str:
    coverage = change(pick(table, metric="coverage", **where), "coverage")
    return f"{coverage}; {change(pick(table, metric='selective_risk', **where), 'selective risk')}"


def _limits_caption(limits: list[dict], target: str) -> str:
    if not limits:
        return ""
    return (
        f" The main result uses the {target} error limit. Small open diamonds show the agentic "
        "workflow refitted for other limits (labelled), without intervals. Those limits were "
        "added after a first quick run and all of them are reported. Each was fitted without "
        "test or Site D images."
    )


def _limits_text(limits: list[dict]) -> list[str]:
    lines = ["- Agentic workflow at the other error limits:"] if limits else []
    for row in limits:
        if row["main"]:
            continue
        parts = []
        for name in ("internal_test", "site_D"):
            result = row["loop"][name]["loop"]
            parts.append(f"{SETS[name]}: " + (
                "no image accepted, so no error rate" if result["selective_risk"] is None else
                f"coverage {result['coverage']:.1%}, selective risk {result['selective_risk']:.1%}"
            ))
        met = "" if row["loop_met"] else " (could not be met on the policy split)"
        lines.append(f"  - {row['limit']:.0%}{met}: {'; '.join(parts)}.")
    return lines


def _recomputed(facts: dict) -> str:
    """How far the recomputed values are from the totals the experiment saved."""
    largest = 100 * max((row["difference"] for row in facts.get("checks", [])), default=0)
    if largest < 0.05:
        return ""
    return (
        "- Figures 1 and 3 use decisions recomputed from the saved models and limits. They differ "
        f"from the totals saved by the experiment by at most {largest:.2f} percentage points of "
        "all images, so a figure and a table can differ in the last digit."
    )


def captions(metrics, streams, facts, complete: bool, limits: list[dict] = (),
             curves: dict | None = None) -> str:
    target = f"{facts['target_risk']:.0%}"
    counts = metrics.drop_duplicates("set").set_index("set")["n"]
    common = (
        "Bars and bands are 95% intervals from resampling patients. They describe the test images "
        "of one training run, not the variation between training runs."
    )
    lines = ["# Figure captions and interpretation", ""]
    if facts["stand_in"]:
        lines += ["**MADE FROM GENERATED STAND-IN IMAGES. THESE ARE NOT RESULTS.**", ""]
    if facts["profile"] == "quick":
        lines += ["**Preliminary:** the quick profile uses about 10,000 training-site images and "
                  "limits the share of healthy patients.", ""]
    if not facts["policy_target_met"]:
        lines += [f"**Warning:** on the policy split no confidence limit met the {target} error "
                  "target. The confidence-based point in Figure 1 is the limit that came closest. "
                  "It was never approved, so the real system refers those images.", ""]
    lines += [
        "## Figure 1. Coverage and selective risk", "",
        "**Caption.** Error rate among accepted predictions against coverage for the base "
        "classifier, confidence-based abstention and the full agentic workflow. (a) Internal test "
        f"images of Sites A, B and C (n = {counts['internal_test']:,}). (b) Held-out Site D "
        f"(n = {counts['site_D']:,}). The line shows every possible confidence limit and is "
        "descriptive only; the marked limits were fixed beforehand on the policy split. An error "
        f"is any grade other than the reference grade. {common}"
        f"{_limits_caption(limits, target)}", "",
        "**Interpretation.**",
    ]
    for name in ("internal_test", "site_D"):
        lines.append(f"- {SETS[name]}:")
        for arm, (label, *_) in TRADE_OFF.items():
            risk = pick(metrics, set=name, arm=arm, metric="selective_risk")
            covered = pick(metrics, set=name, arm=arm, metric="coverage")
            lines.append(f"  - {label}: coverage {100 * covered.value:.1f}%, "
                         f"selective risk {share(risk)}.")
        lines.append("  - Full workflow compared with confidence-based abstention: "
                     f"{compare(metrics, set=name, arm='confidence')}.")
    lines += _limits_text(limits)
    if not loop_is_on(facts):
        lines.append(
            f"- At the {target} limit the validation search did not switch re-examination on. The "
            "full workflow is then the confidence limit plus the safety checks, so this figure "
            "does not show what the tools can do."
        )
    outside = pick(metrics, set="site_D", arm="full", metric="selective_risk")
    if outside.low > facts["target_risk"]:
        lines.append(f"- On Site D the error among accepted images is above the {target} limit, "
                     "so a limit set on Sites A, B and C does not carry over to Site D.")
    if curves:
        curve = curves["site_D"]
        first = curve.iloc[(curve["coverage"] - 0.1).abs().argmin()]
        overall = pick(metrics, set="site_D", arm="base", metric="selective_risk").value
        if first.risk > overall:
            lines.append(
                f"- On Site D the most confident {first.coverage:.0%} of images have an error rate "
                f"of {100 * first.risk:.1f}%, above the {100 * overall:.1f}% for all images. High "
                "confidence is therefore not a reliable sign of a correct grade there. This was "
                "seen after the test and was not used to set any limit."
            )
    if not complete:
        lines += ["", "## Figures 2 and 3: not drawn", "",
                  "The full agentic workflow accepted no internal test image, so its error rate is "
                  "undefined and its components cannot be compared. This is missing data, not an "
                  "error rate of 0%."]
        return "\n".join(lines) + "\n"
    lines += (
        _ablation_text(metrics, counts, common) if loop_is_on(facts)
        else _other_ablation_text(ablation_at_other_limit(limits), target)
    )
    lines += _shift_text(metrics, streams, facts, counts)
    return "\n".join(lines) + "\n"


def _other_ablation_text(found, target: str) -> list[str]:
    reason = (
        f"At the main {target} limit, the validation search did not switch re-examination on, so "
        "all five versions apply the same rule and a comparison would say nothing about the tools."
    )
    if found is None:
        return ["", "## Figure 2: not drawn", "", f"{reason} No other limit switched it on either."]
    limit, table = found
    lines = [
        "", f"## Figure 2. Contribution of each agentic component ({limit:.0%} error limit)", "",
        f"**Caption.** {reason} This figure therefore uses {limit:.0%}, the strictest other limit "
        "at which validation switched re-examination on. It is a secondary result: the other "
        "limits were added after a first quick run. The rule that picks this limit looks only at "
        "validation settings, but it was written after the test tables of the first full run had "
        "been seen, and those tables showed a difference only at 30%. Left: what happens to "
        "every image, with the referral rate. Right: error rate among accepted predictions, with "
        "wrong and accepted "
        "counts. In the single-pass baseline a poor picture is enhanced but still referred. Bars "
        "are 95% Wilson intervals, which treat images as independent. The camera change was not "
        "tested with components removed at this limit.", "", "**Interpretation.**",
    ]
    for name in table["set"].unique():
        full = pick(table, set=name, arm="full")
        lines.append(f"- {SETS[name]}: the full workflow accepted {full.accepted:,} of "
                     f"{full.n:,} images, {full.errors:,} of them wrong.")
        for arm, label in ABLATION.items():
            row = pick(table, set=name, arm=arm)
            if arm != "full":
                lines.append(
                    f"  - {label}: {row.accepted - full.accepted:+,} accepted and "
                    f"{row.errors - full.errors:+,} wrong compared with the full workflow."
                )
    return lines


def _ablation_text(metrics, counts, common: str) -> list[str]:
    lines = [
        "", "## Figure 2. Contribution of each agentic component", "",
        "**Caption.** The full agentic workflow, the workflow with one component removed, and a "
        "single pass with all checks, in which a poor picture is enhanced but still referred. "
        "Left: what happens to every image, with the referral rate. Right: error rate "
        "among accepted predictions, with wrong and accepted counts; the dotted line marks the "
        "full workflow. Limits were not chosen again "
        f"after removing a component. (a) Internal test (n = {counts['internal_test']:,}). "
        f"(b) Site B test images after a simulated camera change (n = {counts['camera_change']:,}),"
        f" with monitoring switched off. (c) Held-out Site D (n = {counts['site_D']:,}). {common}",
        "", "**Interpretation.** Each line says what the full workflow changes compared with the "
        "version named.",
    ]
    for name, title in SETS.items():
        lines.append(f"- {title}:")
        lines += [f"  - {label}: {compare(metrics, set=name, arm=arm)}."
                  for arm, label in ABLATION.items() if arm != "full"]
    return lines


def _after_hold(facts: dict) -> str:
    if facts["stream"]["recalibrated_policy"]:
        return "later a recalibrated policy, approved by a simulated reviewer, applies"
    if facts.get("investigation", {}).get("action") == "NO_ACTION":
        return (
            "it stays there, because the simulated reviewer never lifts a hold, although the "
            "investigation found that a person may lift it. Coverage after the change is "
            "therefore lower than it could be in use"
        )
    return "it stays there, because no recalibrated policy passed validation"


def _shift_text(metrics, streams, facts, counts) -> list[str]:
    drift, stream = facts["site_D_drift"], facts["stream"]
    lines = [
        "", "## Figure 3. Reliability under distribution shift", "",
        "**Caption.** Coverage and error rate among accepted predictions for four approaches. "
        f"(a) Site {stream['site']} test images (n = {stream['images_available']}) in simulated "
        f"streams of {stream['batches']} batches of {stream['batch_size']}. A simulated camera "
        f"change starts at batch {stream['change_at_batch']}. After a critical alert the site is "
        f"put on hold; {_after_hold(facts)}. Values average {stream['repeats']} streams; intervals "
        f"replay the streams on {facts['stream_resamples']} patient resamples. (b) Held-out Site D "
        f"(n = {counts['site_D']:,}), evaluated once per image with limits fixed on Sites A, B and "
        "C. The monitoring-enabled approach was not evaluated there. In (b) the full workflow runs "
        "without a site alert.", "", "**Interpretation.**",
    ]
    for phase, title in (("normal", "Original images"), ("changed", "Simulated camera change")):
        lines.append(f"- {title}:")
        for label, _, arm, _ in APPROACHES:
            covered = pick(streams, phase=phase, arm=arm, metric="coverage")
            risk = pick(streams, phase=phase, arm=arm, metric="selective_risk")
            lines.append(f"  - {label}: coverage {share(covered)}, selective risk {share(risk)}.")
        for arm, label in (("fixed_threshold", "the fixed threshold"),
                           ("orchestrator", "monitoring without re-examination")):
            lines.append(f"  - Full workflow compared with {label}: "
                         f"{compare(streams, phase=phase, arm=arm)}.")
    if not loop_is_on(facts):
        lines.append("- Re-examination was not switched on, so any difference between the full "
                     "workflow and monitoring alone comes from extra caution, not from the tools.")
    lines += [
        f"- Site D, first look: drift was rated \"{drift['severity']}\" "
        f"({drift['drifted_share']:.0%} of the measurements moved)."
        + (" With monitoring switched on, the site would be put on hold and every image referred."
           if drift["severity"] == "critical" else ""),
        "", "## State these limits with the figures", "",
        "- One training run (seed "
        f"{facts['seed']}). Whether the differences hold for other seeds is unknown.",
        "- No significance test was made. An interval that excludes zero is not corrected for the "
        "number of comparisons.",
        "- Sites A, B and C are parts of EyePACS and the camera change is simulated.",
        "- The agentic limits were chosen partly on policy images with the same kind of simulated "
        "camera change. The fixed threshold was not, so Figures 2b and 3a favour the full "
        "workflow." if loop_is_on(facts) else
        "- In Figure 2 the settings were chosen for the full workflow and not chosen again after "
        "removing a component.",
        "- APTOS gives no patient ids, so Site D intervals treat every image as a separate patient "
        "and may be slightly too narrow.",
        _recomputed(facts),
    ]
    return [line for i, line in enumerate(lines) if line or i < len(lines) - 1]


def draw(folder: Path) -> None:
    """folder holds data/ and receives the figures."""
    data = folder / "data"
    if not (data / "decisions.csv").exists():
        raise SystemExit(f"No results in {data}. Run python -m research_figures.collect first.")
    types = {"image_id": str, "patient_id": str}
    decisions = pd.read_csv(data / "decisions.csv", dtype=types)
    facts = json.loads((data / "provenance.json").read_text(encoding="utf-8"))
    facts["stand_in"] = facts["profile"] not in ("quick", "full")
    metrics = summarize(decisions)
    streams = summarize_streams(pd.read_csv(data / "streams.csv"))
    metrics.to_csv(folder / "metrics_images.csv", index=False)
    streams.to_csv(folder / "metrics_camera_change.csv", index=False)
    base = decisions[decisions["arm"] == "base"]
    curves = {name: risk_curve(base[base["set"] == name]) for name in ("internal_test", "site_D")}
    saved = data / "limits.json"
    limits = json.loads(saved.read_text(encoding="utf-8"))["limits"] if saved.exists() else []
    figure1(curves, metrics, facts, folder, limits)
    complete = bool(pick(metrics, set="internal_test", arm="full", metric="coverage").accepted)
    if complete:
        other = None if loop_is_on(facts) else ablation_at_other_limit(limits)
        if loop_is_on(facts):
            figure2(metrics, facts, folder)
        elif other:
            print(f"Figure 2 uses the {other[0]:.0%} limit: the loop is off at the main limit.")
            figure2(other[1], facts, folder, other[0])
        else:
            print("Figure 2 is not drawn: re-examination is off at every limit.")
            for old in folder.glob("figure2_*"):
                old.unlink()
        figure3(metrics, streams, facts, folder)
    else:
        print("Figures 2 and 3 are not drawn: the agentic workflow accepted no image, so there is "
              "nothing to compare.")
        for old in (*folder.glob("figure2_*"), *folder.glob("figure3_*")):
            old.unlink()  # drawn from an earlier run, so no longer true
    text = captions(metrics, streams, facts, complete, limits, curves)
    (folder / "captions.md").write_text(text, "utf-8")
    print(f"Figures (PNG, PDF, SVG), captions and numbers: {folder}")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else None
    output = Path(os.environ.get("FRR_OUTPUT_DIR", "outputs"))
    draw(Path(root) if root else output / "research_figures")
