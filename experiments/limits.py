"""The same system with other error limits.

The main limit is config.target_risk. The others are fixed in advance in config.other_limits and
all of them are reported, so that nobody picks the limit that happens to look best. For each one,
the thresholds, the loop and the recalibration are fitted again on the calib, policy and stream
splits. Only after all limits are settled are the test images and Site D examined.

Nothing is trained here. The main results in evaluation/final.json are not touched.
"""

import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from agents.tools import Toolbox, remember_looks
from common.config import Config
from common.io import load_json, save_json
from experiments.ablation import run_ablation
from experiments.stages import (
    _evaluate_loop,
    final_sets,
    look_at_sites,
    make_orchestrator,
    run_agent,
    run_monitoring,
    run_reliability,
)
from monitoring.metrics import selective_metrics
from reliability.calibration import softmax
from reliability.uncertainty import NoveltyDetector

SETS = ("internal_test", "site_D")


def _settle(config: Config) -> None:
    """Choose everything for one limit, without any test or Site D image."""
    run_reliability(config)
    run_agent(config)
    run_monitoring(config)


def _confidence_only(config: Config) -> dict:
    """Accept on confidence alone. Nothing is accepted when the limit could not be met."""
    store = make_orchestrator(config).store
    toolbox, policy = Toolbox.load(config, store), store.get(1)
    result = {}
    for name, sources in final_sets(config).items():
        looks, _, labels = look_at_sites(toolbox, sources)
        first = softmax(np.stack([look.logits for look in looks]), policy.temperature)
        accepted = policy.target_met & (first.max(1) >= policy.confidence_threshold)
        result[name] = selective_metrics(accepted, first.argmax(1), labels)
    return result


def _settings(config: Config) -> dict:
    calibration = load_json(config.path("reliability", "calibration.json"))
    loop = load_json(config.path("reliability", "loop.json"))["settings"]
    return {
        "limit": config.target_risk,
        "policy_met": calibration["threshold"]["target_met"],
        "loop_met": loop["target_met"],
        "threshold_selection": calibration["threshold"],
        "loop_settings": loop,
    }


def _main_row(config: Config) -> dict:
    """The main limit, taken from the results that already exist."""
    final, row = load_json(config.path("evaluation", "final.json")), _settings(config)
    confidence = {}
    for name in SETS:
        saved = final["reliability"][name]["confidence_only"]
        if not row["policy_met"]:  # the saved row used a threshold that failed the limit
            saved = {
                **saved, "accepted": 0, "coverage": 0.0, "referral_rate": 1.0,
                "selective_risk": None, "missed_referable": 0,
            }
        confidence[name] = saved
    return {
        **row, "main": True, "confidence_only": confidence, "loop": final["loop"],
        "ablation": final["ablation"],
    }


def run_limits(config: Config) -> dict:
    rows = [_main_row(config)]
    with tempfile.TemporaryDirectory() as folder, remember_looks():
        runs = []
        for limit in config.other_limits:
            run = replace(
                config, target_risk=limit, output_dir=Path(folder) / f"limit_{round(100 * limit)}"
            )
            run.output_dir.mkdir()
            for name in ("fedavg", "fedprox"):  # the trained models are shared, not copied
                (run.output_dir / name).symlink_to(config.output_dir / name)
            print(f"Settling the {limit:.0%} limit", flush=True)
            _settle(run)
            runs.append(run)
        for run in runs:
            print(f"Testing the {run.target_risk:.0%} limit", flush=True)
            store = make_orchestrator(run).store
            detector = NoveltyDetector.load(run.path("reliability", "novelty.npz"))
            rows.append(
                {
                    **_settings(run), "main": False, "confidence_only": _confidence_only(run),
                    "loop": _evaluate_loop(run, store), "ablation": run_ablation(run, detector),
                }
            )
            saved = config.path("limits", run.output_dir.name)
            shutil.rmtree(saved, ignore_errors=True)
            for name in ("reliability", "monitoring"):
                shutil.copytree(run.output_dir / name, saved / name)
    result = {"limits": sorted(rows, key=lambda row: row["limit"])}
    save_json(config.path("evaluation", "limits.json"), result)
    return result
