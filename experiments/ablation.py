"""What do the agents add? The same image stream under five ways of working.

The stream comes from the test split of Site B, which no other step has used for tuning. It
starts normal, then the simulated camera change begins. Labels are only used for scoring.

  model_only       every prediction is used
  fixed_threshold  the calibrated confidence threshold, never revised
  all_checks       adds the disagreement, novelty and image quality checks
  orchestrator     adds drift monitoring, the site hold and the recalibrated policy
  agentic_loop     adds the case agent, which re-examines unsure pictures with its tools
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from agents.case_agent import examine_all, load_settings
from agents.tools import Toolbox
from common.config import SHIFTED_SITE, Config
from models.efficientnet import load_model
from models.inference import Outputs, run_site
from monitoring.drift_detection import detect_drift
from monitoring.simulate_shift import shift_site
from preprocessing.site_data import load_site
from reliability.orchestrator import ACCEPT, HOLD, NORMAL, WATCH, EventLog, ReliabilityOrchestrator
from reliability.policy import Policy, PolicyStore
from reliability.scoring import accepted_mask, score_table

ARMS = ["model_only", "fixed_threshold", "all_checks", "orchestrator", "agentic_loop"]
BATCHES, CHANGE_AT, BATCH_SIZE, REPEATS = 12, 5, 60, 30
# Batches between the alert and the decision on the recalibrated policy. An assumption.
DECISION_DELAY = 2


def run_ablation(config: Config, detector) -> dict:
    model, _ = load_model(config.path("final_model.pt"))
    data = load_site(config, SHIFTED_SITE, "test")
    phases, sources, looped = {}, {}, {}
    for name, images in (("normal", data), ("changed", shift_site(data, config.seed + 7))):
        phases[name] = run_site(model, images, config.image_size, config.mc_samples)
        sources[name] = images
    policies = config.path("reliability", "policies", "x").parent
    store = PolicyStore(policies)
    versions = store.all()
    toolbox = Toolbox.load(config, store)

    # Score every image once under each policy; the repeats below only draw batches.
    scored = {
        (phase, policy.version): _scored(outputs, detector, policy)
        for phase, outputs in phases.items() for policy in versions
    }
    for phase, images in sources.items():
        before, after = toolbox.look_at_all(images)
        for policy in versions:
            settings = load_settings(store, policy)
            for status in (NORMAL, WATCH, HOLD):
                cases = examine_all(before, after, policy, settings, status)
                predictions = np.array([case.prediction for case in cases])
                looped[phase, policy.version, status] = pd.DataFrame(
                    {
                        "accepted": [case.action == ACCEPT for case in cases],
                        "wrong": predictions != images.labels,
                        "missed": (images.labels >= 2) & (predictions < 2),
                    }
                )
    rows = []
    for repeat in range(REPEATS):
        rng = np.random.default_rng([config.seed, repeat])
        rows += _one_stream(scored, looped, versions, policies, config, rng, repeat)
    table = pd.DataFrame(rows)
    return {
        "settings": {
            "site": SHIFTED_SITE, "batches": BATCHES, "change_at_batch": CHANGE_AT,
            "batch_size": BATCH_SIZE, "repeats": REPEATS, "decision_delay": DECISION_DELAY,
            "images_available": len(data), "recalibrated_policy": len(versions) > 1,
        },
        "timeline": _summarize(table, ["arm", "batch"]),
        "phases": _summarize(table, ["arm", "phase"]),
    }


def _scored(outputs: Outputs, detector, policy: Policy) -> pd.DataFrame:
    table = score_table(outputs, detector, policy)
    table["wrong"] = table["prediction"].to_numpy() != outputs.labels
    table["missed"] = (outputs.labels >= 2) & (table["prediction"].to_numpy() < 2)
    table["accepted"] = accepted_mask(table, policy)
    table["confident"] = policy.target_met & (table["confidence"] >= policy.confidence_threshold)
    return table


def _one_stream(
    scored, looped, versions, policies: Path, config: Config, rng, repeat: int
) -> list[dict]:
    """Play one stream through the real orchestrator, using a throwaway copy of its state."""
    rows, first = [], versions[0]
    candidate = versions[1] if len(versions) > 1 else None
    size = len(scored["normal", first.version])
    with tempfile.TemporaryDirectory() as folder:
        shutil.copytree(policies, Path(folder) / "policies")
        orchestrator = ReliabilityOrchestrator(
            PolicyStore(Path(folder) / "policies"), EventLog(Path(folder) / "log.jsonl"),
            Path(folder) / "status.json",
        )
        decide_at = None
        for batch in range(1, BATCHES + 1):
            phase = "changed" if batch >= CHANGE_AT else "normal"
            chosen = rng.integers(0, size, BATCH_SIZE)
            if batch == decide_at and candidate is not None:
                if orchestrator.store.get(candidate.version).status == "candidate":
                    orchestrator.decide_policy(candidate.version, True, "simulated reviewer")
            active = orchestrator.store.active(SHIFTED_SITE)
            status = orchestrator.site_status(SHIFTED_SITE)
            on_hold = status == HOLD
            fixed = scored[phase, first.version].iloc[chosen]
            current = scored[phase, active.version].iloc[chosen]
            agent = looped[phase, active.version, status].iloc[chosen]
            handled = {
                "model_only": (np.ones(BATCH_SIZE, dtype=bool), fixed),
                "fixed_threshold": (fixed["confident"].to_numpy(), fixed),
                "all_checks": (fixed["accepted"].to_numpy(), fixed),
                "orchestrator": (current["accepted"].to_numpy() & (not on_hold), current),
                "agentic_loop": (agent["accepted"].to_numpy(), agent),
            }
            for arm, (used, answers) in handled.items():
                rows.append(
                    {
                        "repeat": repeat, "batch": batch, "phase": phase, "arm": arm,
                        "images": BATCH_SIZE, "used": int(used.sum()),
                        "wrong": int((used & answers["wrong"].to_numpy()).sum()),
                        "missed": int((used & answers["missed"].to_numpy()).sum()),
                    }
                )
            # The batch is checked after it was handled, as in real use.
            reference = orchestrator.store.reference(SHIFTED_SITE)
            drift = detect_drift(reference, current, min(config.min_batch_for_drift, BATCH_SIZE))
            orchestrator.assess_reliability(
                {"site": SHIFTED_SITE, "drift_severity": drift["severity"]}
            )
            newly_held = not on_hold and orchestrator.site_status(SHIFTED_SITE) == HOLD
            if newly_held and phase == "changed":
                decide_at = batch + 1 + DECISION_DELAY
    return rows


def _summarize(table: pd.DataFrame, keys: list[str]) -> list[dict]:
    """Mean and standard deviation over the repeated streams."""
    counts = ["images", "used", "wrong", "missed"]
    streams = table.groupby([*keys, "repeat"], sort=False)[counts].sum().reset_index()
    streams["coverage"] = streams["used"] / streams["images"]
    streams["wrong_per_100"] = 100 * streams["wrong"] / streams["images"]
    streams["missed_per_100"] = 100 * streams["missed"] / streams["images"]
    rows = []
    for values, group in streams.groupby(keys, sort=False):
        used = int(group["used"].sum())
        row = dict(zip(keys, values))
        for name in ("coverage", "wrong_per_100", "missed_per_100"):
            row[name], row[f"{name}_sd"] = float(group[name].mean()), float(group[name].std())
        row["error_if_used"] = float(group["wrong"].sum() / used) if used else None
        rows.append(row)
    return rows
