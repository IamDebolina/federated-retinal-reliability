"""The paper figures: intervals, honest gaps, and every file format."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from agents.case_agent import default_settings, examine_all
from agents.tools import Toolbox
from models.efficientnet import build_model
from models.inference import run_images
from preprocessing.site_data import SiteData
from reliability.policy import Policy
from reliability.uncertainty import NoveltyDetector
from research_figures.collect import compare_with_saved, look_once
from research_figures.draw import (
    ABLATION,
    APPROACHES,
    ablation_at_other_limit,
    draw,
    label_groups,
    other_limits,
)
from research_figures.intervals import risk_curve, summarize, summarize_streams, wilson


def decisions(accept: bool = True) -> pd.DataFrame:
    rng, rows = np.random.default_rng(0), []
    for name, n in (("internal_test", 200), ("camera_change", 80), ("site_D", 160)):
        base = pd.DataFrame(
            {"set": name, "image_id": [f"{i}" for i in range(n)], "site": "B",
             "patient_id": np.arange(n) // 2, "label": rng.integers(0, 5, n),
             "confidence": rng.uniform(0.3, 1, n)}
        )
        wrong = rng.uniform(size=n) > base["confidence"]
        for number, arm in enumerate(["base", "confidence", *ABLATION]):
            accepted = base["confidence"] > 0.3 + 0.05 * number
            if arm == "base":
                accepted[:] = True
            elif not accept:
                accepted[:] = False
            rows.append(base.assign(arm=arm, accepted=accepted, prediction=0, wrong=wrong))
    return pd.concat(rows, ignore_index=True)


def streams() -> pd.DataFrame:
    rng, rows = np.random.default_rng(1), []
    for resample in range(-1, 40):
        for phase in ("normal", "changed"):
            for _, _, arm, _ in APPROACHES:
                used = int(rng.integers(100, 200))
                rows.append({"resample": resample, "stream": 0, "phase": phase, "arm": arm,
                             "images": 240, "used": used, "wrong": used // 5, "missed": 0})
    return pd.DataFrame(rows)


def write_run(folder, accept=True, target_met=True, loop=0.6):
    data = folder / "data"
    data.mkdir(parents=True, exist_ok=True)
    decisions(accept).to_csv(data / "decisions.csv", index=False)
    streams().to_csv(data / "streams.csv", index=False)
    facts = {
        "profile": "smoke", "seed": 1, "target_risk": 0.15, "policy_target_met": target_met,
        "stream": {"site": "B", "images_available": 80, "batches": 12, "batch_size": 60,
                   "change_at_batch": 5, "repeats": 30, "recalibrated_policy": loop is not None},
        "loop_settings": {"loop_threshold": loop}, "investigation": {"action": "NO_ACTION"},
        "stream_resamples": 40, "site_D_drift": {"severity": "critical", "drifted_share": 0.6},
    }
    (data / "provenance.json").write_text(json.dumps(facts))


def test_all_figures_and_formats(tmp_path):
    write_run(tmp_path)
    draw(tmp_path)
    for kind in ("png", "pdf", "svg"):
        assert len(list(tmp_path.glob(f"figure*.{kind}"))) == 3
    text = (tmp_path / "captions.md").read_text()
    assert "STAND-IN" in text and "Held-out" in text and "nan" not in text


def test_nothing_accepted_is_never_shown_as_zero_error(tmp_path):
    write_run(tmp_path)
    draw(tmp_path)
    write_run(tmp_path, accept=False, target_met=False)
    draw(tmp_path)
    assert [p.name for p in tmp_path.glob("*.png")] == ["figure1_coverage_selective_risk.png"]
    assert "not drawn" in (tmp_path / "captions.md").read_text()
    table = pd.read_csv(tmp_path / "metrics_images.csv")
    risk = table[(table["arm"] == "full") & (table["metric"] == "selective_risk")]
    assert risk[["value", "low", "high", "minus_full"]].isna().all(axis=None)


def test_intervals():
    table = decisions()
    result = summarize(table).set_index(["set", "arm", "metric"])
    full = result.loc[("internal_test", "full", "selective_risk")]
    assert full["low"] < full["value"] < full["high"]
    assert full["minus_full"] == full["minus_full_low"] == full["minus_full_high"] == 0
    assert result.loc[("internal_test", "base", "coverage"), "value"] == 1
    # Patients, not images: copying every patient's images must not narrow the interval.
    one = table[(table["set"] == "site_D") & (table["arm"].isin(["base", "full"]))]
    twice = pd.concat([one, one.assign(image_id="copy" + one["image_id"])])
    width = [
        (r["high"] - r["low"]).iloc[0] for r in (
            summarize(t).query("arm == 'base' and metric == 'selective_risk'")
            for t in (one, twice.sort_values("arm", kind="stable"))
        )
    ]
    assert width[0] == pytest.approx(width[1])
    low, high = wilson(0, 50)
    assert low == 0 and 0.05 < high < 0.1


def test_curve_ends_at_the_base_classifier():
    base = decisions().query("set == 'site_D' and arm == 'base'")
    curve = risk_curve(base)
    assert curve["coverage"].iloc[-1] == 1
    assert curve["risk"].iloc[-1] == pytest.approx(base["wrong"].mean())
    assert (curve["low"] <= curve["high"]).all()


def test_stream_values_come_from_the_saved_streams():
    table = streams()
    result = summarize_streams(table).query("metric == 'coverage'")
    saved = table[table["resample"] == -1].set_index(["phase", "arm"])
    for row in result.itertuples():
        assert row.value == pytest.approx(saved.loc[(row.phase, row.arm), "used"] / 240)


def test_results_from_another_system_are_refused():
    table = decisions()
    table = table[table["set"] != "camera_change"]
    names = {"no_loop": "single_pass", "loop": "full", "no_enhance": "no_enhance",
             "no_views": "no_views", "no_second_opinion": "no_second_opinion"}

    def totals(name, arm):
        rows = table[(table["set"] == name) & (table["arm"] == arm)]
        kept = rows[rows["accepted"]]
        return {"n": len(rows), "accepted": len(kept), "coverage": len(kept) / len(rows),
                "selective_risk": kept["wrong"].mean(),
                "risk_without_abstention": rows["wrong"].mean()}

    sets = ("internal_test", "site_D")
    final = {
        "loop": {s: {old: totals(s, arm) for old, arm in names.items()} for s in sets},
        "reliability": {s: {"confidence_only": totals(s, "confidence"),
                            "full_rule": totals(s, "base")} for s in sets},
        "ablation": {"phases": []},
    }
    played = streams().set_index(["resample", "stream", "phase", "arm"])
    assert max(c["difference"] for c in compare_with_saved(final, table, played)) < 1e-9
    final["loop"]["site_D"]["loop"]["coverage"] += 0.05
    with pytest.raises(SystemExit):
        compare_with_saved(final, table, played)


def test_other_limits_are_shown_without_inventing_an_error(tmp_path):
    def row(limit, coverage, risk, main=False):
        result = {"loop": {"coverage": coverage, "selective_risk": risk}}
        return {"limit": limit, "main": main, "loop_met": risk is not None,
                "loop": {"internal_test": result, "site_D": result}}

    rows = [row(0.10, 0.0, None), row(0.15, 0.4, 0.1, main=True), row(0.20, 0.6, 0.18),
            row(0.25, 0.8, 0.22), row(0.30, 0.8, 0.22)]
    points = other_limits(rows, "site_D")
    assert list(points.values()) == [["20%"], ["25%", "30%"]]
    write_run(tmp_path)
    (tmp_path / "data" / "limits.json").write_text(json.dumps({"limits": rows}))
    draw(tmp_path)
    text = (tmp_path / "captions.md").read_text()
    assert "10% (could not be met on the policy split)" in text
    assert "added after a first quick run" in text and "nan" not in text


def test_a_loop_that_is_off_is_not_shown_as_an_ablation(tmp_path):
    def row(limit, threshold, main=False):
        result = {"n": 100, "accepted": 90, "coverage": 0.9, "selective_risk": 0.2}
        arms = {"no_loop": {**result, "accepted": 85, "coverage": 0.85}, "loop": result,
                "no_enhance": result, "no_views": result, "no_second_opinion": result}
        return {"limit": limit, "main": main, "loop_met": True,
                "loop_settings": {"loop_threshold": threshold},
                "loop": {"internal_test": arms, "site_D": arms}}

    rows = [row(0.15, None, main=True), row(0.20, None), row(0.25, 0.6), row(0.30, 0.6)]
    assert ablation_at_other_limit(rows)[0] == 0.25  # the strictest one that is on
    write_run(tmp_path, loop=None)
    (tmp_path / "data" / "limits.json").write_text(json.dumps({"limits": rows}))
    draw(tmp_path)
    text = (tmp_path / "captions.md").read_text()
    assert "(25% error limit)" in text and "Single-pass baseline: -5 accepted" in text
    assert "did not switch re-examination on" in text and "nan" not in text
    assert "never lifts a hold" in text
    assert "written after the test tables of the first full run had been seen" in text
    (tmp_path / "data" / "limits.json").write_text(json.dumps({"limits": rows[:2]}))
    draw(tmp_path)
    assert "Figure 2: not drawn" in (tmp_path / "captions.md").read_text()
    assert not list(tmp_path.glob("figure2_*")) and list(tmp_path.glob("figure3_*"))


def test_skipping_unused_tools_changes_nothing():
    torch.manual_seed(0)
    model, rng = build_model(pretrained=False).eval(), np.random.default_rng(0)
    images = rng.integers(20, 255, (10, 64, 64, 3), dtype=np.uint8)
    images[:4] = images[:4] // 12  # too dark, so these get enhanced
    features = run_images(model, images, 64, 2).features
    toolbox = Toolbox(
        model, model, NoveltyDetector.fit(features, 2),
        {"red": 130.0, "green": 130.0, "blue": 130.0, "sharpness": 1.0}, 64, 2,
    )
    policy = Policy(1.0, 0.2, 9.0, 1e9, 0.15, True, 0.0, version=1, quality_limits={
        "brightness": [60.0, 1e12], "contrast": [0.0, 1e12], "sharpness": [0.0, 1e12]})
    data = SiteData(images, pd.DataFrame({"row": range(10)}))
    decisions = []
    for before, after in (toolbox.look_at_all(data), look_once(data, toolbox, [policy])):
        cases = examine_all(before, after, policy, default_settings(policy))
        decisions.append([(case.action, case.prediction, case.tools_used) for case in cases])
    assert decisions[0] == decisions[1]
    assert sum(bool(tools) for _, _, tools in decisions[0]) == 4


def test_labels_of_close_points_are_joined():
    points = {(97.4, 25.1): ["30%"], (81.3, 20.0): ["20%"], (96.3, 25.0): ["25%"]}
    assert label_groups(points) == [(81.3, 20.0, "20%"), (96.3, 25.1, "25%, 30%")]
