"""Record what the finished system decides on every test image:  python -m research_figures.collect

The saved results hold only totals, which are not enough for honest intervals. This script loads
the trained models and the frozen limits, repeats the final evaluation and keeps one row per image.
It trains nothing, chooses nothing and writes only to the new folder research_figures/data.
"""

import hashlib
import json
import shutil
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from agents.case_agent import (
    ALL_TOOLS,
    ENHANCE,
    SECOND_OPINION,
    VIEWS,
    _picture_problems,
    default_settings,
    examine_all,
    load_settings,
)
from agents.tools import Look, Toolbox, enhance
from common.config import HELD_OUT_SITE, SHIFTED_SITE, TRAIN_SITES, Config, load_config
from common.io import load_json, save_json
from experiments.ablation import ARMS, REPEATS, _one_stream, _scored
from models.efficientnet import load_model
from models.inference import run_images, run_site
from monitoring.simulate_shift import shift_site
from preprocessing import dataset_split
from preprocessing.image_quality import measure
from preprocessing.site_data import SiteData, load_site
from reliability.calibration import softmax
from reliability.orchestrator import ACCEPT, HOLD, NORMAL, WATCH
from reliability.policy import PolicyStore
from reliability.uncertainty import NoveltyDetector

# Resampled patient groups for the stream intervals. Each one replays STREAMS_EACH streams.
RESAMPLES, STREAMS_EACH = 300, 2
# A GPU can round differently between runs and flip a borderline image, but not many of them.
LARGEST_DIFFERENCE = 0.02

ABLATIONS = {
    "full": ALL_TOOLS,
    "no_enhance": tuple(t for t in ALL_TOOLS if t != ENHANCE),
    "no_views": tuple(t for t in ALL_TOOLS if t != VIEWS),
    "no_second_opinion": tuple(t for t in ALL_TOOLS if t != SECOND_OPINION),
}


def restore_images(config: Config) -> None:
    if (config.data_dir / "summary.json").exists():
        return
    archive = config.output_dir / "prepared_images.tar"
    print("Copying the prepared images from the saved run. This takes several minutes", flush=True)
    if not archive.exists() or not dataset_split.unpack(config, archive):
        raise SystemExit(f"No usable prepared images at {archive}. Run notebooks/run_all.ipynb.")


def look_once(data: SiteData, toolbox: Toolbox, policies: list) -> tuple[list, list]:
    """The same as toolbox.look_at_all, without what the agent never asks for.

    Only for policies whose loop is off: then the 8 views and the second model are never used, and
    a picture is enhanced only when it has a problem. That is about 20 times less work, so it
    also runs without a GPU. An unexpected request for a skipped part would fail, not mislead.
    """
    def examine(images: np.ndarray) -> list[Look]:
        seen = run_images(toolbox.model, images, toolbox.image_size, toolbox.samples)
        novelty = toolbox.detector.score(seen.features)
        return [Look(seen.logits[i], float(seen.disagreement[i]), float(novelty[i]), measure(image))
                for i, image in enumerate(images)]

    before, after = [], []
    for start in range(0, len(data), 64):
        images = data.batch(np.arange(start, min(start + 64, len(data))))
        looks = examine(images)
        poor = [i for i, look in enumerate(looks)
                if any(_picture_problems(look, policy) for policy in policies)]
        better: list = [None] * len(looks)
        if poor:
            again = examine(np.stack([enhance(images[i], toolbox.typical) for i in poor]))
            for i, look in zip(poor, again):
                better[i] = look
        before, after = before + looks, after + better
        if start % 640 == 0:
            print(f"  {start + len(images)} of {len(data)}", flush=True)
    return before, after


def image_rows(name: str, sources: list[SiteData], toolbox: Toolbox, policy, settings, look):
    """One row per image and arm."""
    looks, enhanced = [], []
    for data in sources:
        before, after = look(data)
        looks, enhanced = looks + before, enhanced + after
    base = pd.concat([data.table for data in sources], ignore_index=True)
    base = base[["image_id", "patient_id", "site", "grade"]].rename(columns={"grade": "label"})
    base.insert(0, "set", name)
    first = softmax(np.stack([look.logits for look in looks]), policy.temperature)
    base["confidence"] = first.max(1)

    decisions = {
        "base": (np.ones(len(base), bool), first.argmax(1)),
        "confidence": (first.max(1) >= policy.confidence_threshold, first.argmax(1)),
    }
    runs = {"single_pass": (default_settings(policy), ALL_TOOLS)}
    runs |= {arm: (settings, tools) for arm, tools in ABLATIONS.items()}
    for arm, (limits, tools) in runs.items():
        cases = examine_all(looks, enhanced, policy, limits, tools=tools)
        decisions[arm] = (
            np.array([case.action == ACCEPT for case in cases]),
            np.array([case.prediction for case in cases]),
        )
    rows = [
        base.assign(arm=arm, accepted=accepted, prediction=prediction)
        for arm, (accepted, prediction) in decisions.items()
    ]
    table = pd.concat(rows, ignore_index=True)
    table["wrong"] = table["prediction"] != table["label"]
    return table, looks, enhanced


def stream_rows(config: Config, model, detector, store: PolicyStore, images: dict, looks: dict):
    """The camera-change streams of experiments/ablation.py, plus patient-resampled copies.

    images and looks are keyed by phase: "normal" and "changed".
    """
    versions = store.all()
    outputs = {p: run_site(model, d, config.image_size, config.mc_samples)
               for p, d in images.items()}
    scored = {(p, v.version): _scored(o, detector, v) for p, o in outputs.items() for v in versions}
    looped = {}
    for phase, (before, after) in looks.items():
        labels = images[phase].labels
        for policy in versions:
            for status in (NORMAL, WATCH, HOLD):
                cases = examine_all(before, after, policy, load_settings(store, policy), status)
                guesses = np.array([case.prediction for case in cases])
                looped[phase, policy.version, status] = pd.DataFrame(
                    {
                        "accepted": [case.action == ACCEPT for case in cases],
                        "wrong": guesses != labels,
                        "missed": (labels >= 2) & (guesses < 2),
                    }
                )

    def play(score, loop, rng) -> pd.DataFrame:
        return pd.DataFrame(_one_stream(score, loop, versions, store.folder, config, rng, 0))

    rows = []
    for repeat in range(REPEATS):  # the same draws as the saved results
        rng = np.random.default_rng([config.seed, repeat])
        rows.append(play(scored, looped, rng).assign(resample=-1, stream=repeat))
    patients = images["normal"].table.groupby("patient_id").indices
    groups = list(patients.values())
    for resample in range(RESAMPLES):
        rng = np.random.default_rng([config.seed, 1000, resample])
        chosen = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        score = {key: table.iloc[chosen] for key, table in scored.items()}
        loop = {key: table.iloc[chosen] for key, table in looped.items()}
        for stream in range(STREAMS_EACH):
            rows.append(play(score, loop, rng).assign(resample=resample, stream=stream))
    counts = ["images", "used", "wrong", "missed"]
    table = pd.concat(rows, ignore_index=True)
    return table.groupby(["resample", "stream", "phase", "arm"], sort=False)[counts].sum()


def compare_with_saved(final: dict, decisions: pd.DataFrame, streams: pd.DataFrame) -> list[dict]:
    """Every total must match evaluation/final.json, or the figures would show another system."""
    checks = []

    def check(what: str, saved: float, now: float) -> None:
        checks.append({"what": what, "saved": saved, "recomputed": now,
                       "difference": abs(saved - now)})

    saved_names = {
        "no_loop": "single_pass", "loop": "full", "no_enhance": "no_enhance",
        "no_views": "no_views", "no_second_opinion": "no_second_opinion",
    }
    for name in ("internal_test", "site_D"):
        inside = decisions[decisions["set"] == name]
        arms = {arm: table for arm, table in inside.groupby("arm")}
        saved = {arm: final["loop"][name][old] for old, arm in saved_names.items()}
        saved["confidence"] = final["reliability"][name]["confidence_only"]
        for arm, row in saved.items():
            table, n = arms[arm], row["n"]
            if len(table) != n:
                raise SystemExit(f"{name} has {len(table)} images now but {n} in the saved results")
            errors = round((row["selective_risk"] or 0) * row["accepted"])
            check(f"{name}, {arm}: accepted share", row["coverage"], table["accepted"].mean())
            check(f"{name}, {arm}: accepted and wrong share", errors / n,
                  (table["accepted"] & table["wrong"]).mean())
        # Not the value in the loop rows: those count the loop's final grades, not the first look.
        first_look = final["reliability"][name]["full_rule"]["risk_without_abstention"]
        check(f"{name}, base: error", first_look, arms["base"]["wrong"].mean())
    original = streams.loc[-1].groupby(["arm", "phase"]).sum()
    for row in final["ablation"]["phases"]:
        now = original.loc[(row["arm"], row["phase"])]
        what = f"stream {row['phase']}, {row['arm']}"
        check(f"{what}: accepted share", row["coverage"], now["used"] / now["images"])
        check(f"{what}: accepted and wrong share", row["wrong_per_100"] / 100,
              now["wrong"] / now["images"])
    worst = max(checks, key=lambda c: c["difference"])
    print(f"{len(checks)} totals compared with the saved results. "
          f"Largest difference: {100 * worst['difference']:.2f} points ({worst['what']})")
    if worst["difference"] > LARGEST_DIFFERENCE:
        raise SystemExit("That is too much. The models or limits changed after the final test.")
    return checks


def collect(config: Config) -> None:
    final_file = config.output_dir / "evaluation" / "final.json"
    if not final_file.exists():
        raise SystemExit(f"{final_file} is missing. Run notebooks/run_all.ipynb to the end first.")
    final = load_json(final_file)
    restore_images(config)
    start = time.time()
    store = PolicyStore(config.output_dir / "reliability" / "policies")
    policy = store.get(1)
    settings = load_settings(store, policy)
    digest = hashlib.sha256(json.dumps(asdict(policy), sort_keys=True).encode()).hexdigest()
    if digest != final["policy_sha256"]:
        raise SystemExit("The accept limits are not the ones used in the final test.")
    model, details = load_model(config.output_dir / "final_model.pt")
    detector = NoveltyDetector.load(config.output_dir / "reliability" / "novelty.npz")
    toolbox = Toolbox.load(config, store)

    test = {site: load_site(config, site, "test") for site in TRAIN_SITES}
    changed = shift_site(test[SHIFTED_SITE], config.seed + 7)  # as in experiments/ablation.py
    held_out = load_site(config, HELD_OUT_SITE, "held_out", allow_held_out=True)
    if len(np.unique(held_out.labels)) < 2:
        raise SystemExit("Site D has only one grade, so its labels are wrong. Run the notebook.")

    policies = store.all()
    loop_on = any(load_settings(store, p).loop_threshold is not None for p in policies)

    if loop_on:
        print("The loop is on, so every tool runs on every image. This is slow without a GPU.")

    def look(data):
        return toolbox.look_at_all(data) if loop_on else look_once(data, toolbox, policies)

    def rows(name, sources):
        print(f"Examining {name}: {sum(map(len, sources))} images", flush=True)
        return image_rows(name, sources, toolbox, policy, settings, look)

    internal, before, after = rows("internal_test", list(test.values()))
    at = sum(len(test[s]) for s in TRAIN_SITES[: TRAIN_SITES.index(SHIFTED_SITE)])
    own = slice(at, at + len(test[SHIFTED_SITE]))
    shifted, before_changed, after_changed = rows("camera_change", [changed])
    decisions = pd.concat([internal, shifted, rows("site_D", [held_out])[0]], ignore_index=True)

    print("Replaying the camera-change streams", flush=True)
    streams = stream_rows(
        config, model, detector, store,
        {"normal": test[SHIFTED_SITE], "changed": changed},
        {"normal": (before[own], after[own]), "changed": (before_changed, after_changed)},
    )
    checks = compare_with_saved(final, decisions, streams)

    folder = config.output_dir / "research_figures" / "data"
    folder.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(folder / "decisions.csv", index=False)
    streams.reset_index().to_csv(folder / "streams.csv", index=False)
    other_limits = config.output_dir / "evaluation" / "limits.json"  # see experiments/limits.py
    if other_limits.exists():
        shutil.copyfile(other_limits, folder / "limits.json")
    else:
        (folder / "limits.json").unlink(missing_ok=True)
    training = details["details"]
    monitoring = load_json(config.output_dir / "monitoring" / "summary.json")
    save_json(folder / "provenance.json", {
        "profile": training.get("profile", config.profile), "seed": config.seed,
        "training_runs": 1, "federated_model": final["selected"],
        "target_risk": policy.target_risk, "policy_target_met": policy.target_met,
        "confidence_threshold": policy.confidence_threshold,
        "loop_settings": {k: v for k, v in asdict(settings).items() if k != "evidence"},
        "stream": final["ablation"]["settings"], "stream_arms": ARMS,
        "stream_resamples": RESAMPLES, "streams_per_resample": STREAMS_EACH,
        "investigation": monitoring.get("investigation", {}).get("recommendation", {}),
        "site_D_drift": final["site_D_drift"], "shifted_site": SHIFTED_SITE,
        "site_D_grades": np.bincount(held_out.labels, minlength=5).tolist(),
        "policy_sha256": digest, "checks": checks,
    })
    print(f"Saved in {folder} after {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    collect(load_config())
