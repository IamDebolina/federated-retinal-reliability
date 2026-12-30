"""The reliability, monitoring and final evaluation experiments."""

import hashlib
import json
import shutil
from dataclasses import asdict

import numpy as np
import pandas as pd

from agents.audit_agent import AuditAgent
from agents.case_agent import (
    ALL_TOOLS,
    ENHANCE,
    SECOND_OPINION,
    VIEWS,
    default_settings,
    examine_all,
    fit_loop,
    load_settings,
    save_settings,
    summarize,
)
from agents.reliability_agent import ReliabilityAgent, patient_halves
from agents.site_qc_agent import SiteQCAgent, run_site_qc
from agents.tools import Toolbox
from common.config import HELD_OUT_SITE, SHIFTED_SITE, TRAIN_SITES, Config
from common.io import load_json, save_json
from experiments.ablation import run_ablation
from models.efficientnet import load_model, save_model
from models.inference import Outputs, join, run_site
from monitoring.audit_reports import write_evidently_report
from monitoring.drift_detection import detect_drift
from monitoring.metrics import (
    bootstrap_interval,
    calibration_metrics,
    confusion_matrix,
    grading_metrics,
    quadratic_weighted_kappa,
    reliability_bins,
    risk_coverage_curve,
    selective_metrics,
)
from monitoring.simulate_shift import shift_site
from preprocessing.site_data import load_site
from reliability.calibration import fit_temperature, softmax
from reliability.orchestrator import EventLog, ReliabilityOrchestrator
from reliability.policy import PolicyStore, fit_policy
from reliability.scoring import accepted_mask, score_table
from reliability.uncertainty import NoveltyDetector


def make_orchestrator(config: Config) -> ReliabilityOrchestrator:
    return ReliabilityOrchestrator(
        PolicyStore(config.path("reliability", "policies", "x").parent),
        EventLog(config.path("reliability", "events.jsonl")),
        config.path("reliability", "site_status.json"),
    )


def _run_split(config: Config, model, split: str) -> Outputs:
    return join(
        [
            run_site(model, load_site(config, site, split), config.image_size, config.mc_samples)
            for site in TRAIN_SITES
        ]
    )


def select_global_model(config: Config) -> dict:
    """Pick FedAvg or FedProx by validation QWK. Site D plays no part in this choice."""
    best = {}
    for name in ("fedavg", "fedprox"):
        history = load_json(config.path(name, "history.json"))
        best[name] = max(row["qwk"] for row in history)
    chosen = max(best, key=best.get)
    model, details = load_model(config.path(chosen, "best.pt"))
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    save_model(
        config.path("final_model.pt"), state, details["image_size"], details["stored_size"],
        **details["details"], profile=config.profile,
    )
    result = {"selected": chosen, "validation_qwk": best}
    save_json(config.path("selection.json"), result)
    return result


def run_reliability(config: Config) -> dict:
    """Phases 4 and 5: calibrate, set limits, choose the threshold and save policy v1."""
    # This stage only runs when it has not finished before, so leftovers are from a crash.
    shutil.rmtree(config.output_dir / "reliability", ignore_errors=True)
    selection = select_global_model(config)
    print(f"Selected global model: {selection['selected']}")
    quality_limits = run_site_qc(config)
    model, _ = load_model(config.path("final_model.pt"))
    calib, tune = _run_split(config, model, "calib"), _run_split(config, model, "policy")
    detector = NoveltyDetector.fit(calib.features)
    detector.save(config.path("reliability", "novelty.npz"))
    # Novelty must be scored on images the detector was not fitted to.
    policy = fit_policy(
        calib, detector.score(tune.features), tune, detector.score(tune.features),
        target_risk=config.target_risk, min_accepted=config.min_accepted,
        limit_quantile=config.limit_quantile, quality_limits=quality_limits,
        reason="Initial policy",
    )
    orchestrator = make_orchestrator(config)
    store = orchestrator.store
    reference = score_table(tune, detector, policy)
    policy = store.add(policy, reference)
    orchestrator.decide_policy(policy.version, True, "initial setup (automatic)")

    before = softmax(tune.logits)
    after = softmax(tune.logits, policy.temperature)
    correct = after.argmax(1) == tune.labels
    result = {
        "temperature": policy.temperature,
        "before": calibration_metrics(before, tune.labels),
        "after": calibration_metrics(after, tune.labels),
        "bins_before": reliability_bins(before, tune.labels),
        "bins_after": reliability_bins(after, tune.labels),
        "threshold": policy.evidence["threshold_selection"],
        "risk_coverage": risk_coverage_curve(after.max(1), correct),
        "policy": asdict(policy),
    }
    save_json(config.path("reliability", "calibration.json"), result)
    if not policy.target_met:
        print(
            f"WARNING: no threshold keeps the error under {config.target_risk:.0%} with enough "
            "certainty, so the system will refer every image. Try more data."
        )
    return result


def look_at_sites(toolbox: Toolbox, sources: list) -> tuple[list, list, np.ndarray]:
    looks, enhanced = [], []
    for data in sources:
        before, after = toolbox.look_at_all(data)
        looks, enhanced = looks + before, enhanced + after
    return looks, enhanced, np.concatenate([data.labels for data in sources])


def run_agent(config: Config) -> dict:
    """Prepare the case agent: add a second model and choose the loop's limits.

    Uses the calib and policy splits only, like the policy itself.
    """
    selected = load_json(config.path("selection.json"))["selected"]
    peer_name = "fedprox" if selected == "fedavg" else "fedavg"
    shutil.copyfile(config.path(peer_name, "best.pt"), config.path("peer_model.pt"))
    store = make_orchestrator(config).store
    policy = store.get(1)
    toolbox = Toolbox.load(config, store)
    calib = _run_split(config, toolbox.peer, "calib")
    peer_temperature = fit_temperature(calib.logits, calib.labels)
    normal = [load_site(config, site, "policy") for site in TRAIN_SITES]
    changed = [shift_site(data, config.seed + 11) for data in normal]
    looks, enhanced, labels = look_at_sites(toolbox, normal)
    stress = look_at_sites(toolbox, changed)
    settings = fit_loop(
        looks, enhanced, labels, policy, peer_temperature, config.min_accepted, stress
    )
    save_settings(store, settings)
    plain = default_settings(policy)
    result = {
        "peer": peer_name, "settings": asdict(settings),
        "without_loop": summarize(examine_all(looks, enhanced, policy, plain), labels),
        "with_loop": summarize(examine_all(looks, enhanced, policy, settings), labels),
    }
    save_json(config.path("reliability", "loop.json"), result)
    return result


def _prepare_candidate_loop(config: Config, store: PolicyStore, version: int, data) -> bool:
    """Fit the loop for a recalibrated policy on half of the patients, check it on the rest."""
    toolbox, policy = Toolbox.load(config, store), store.get(version)
    before, after = toolbox.look_at_all(data)
    half = patient_halves(data.table["patient_id"].to_numpy(), config.seed)

    def part(number: int):
        keep = np.flatnonzero(half == number)
        return [before[i] for i in keep], [after[i] for i in keep], data.labels[keep]

    settings = fit_loop(
        *part(0), policy, load_settings(store, store.get(1)).peer_temperature,
        min(config.min_accepted, max(10, (half == 0).sum() // 4)),
    )
    looks, enhanced, labels = part(1)
    check = summarize(examine_all(looks, enhanced, policy, settings), labels)
    risk = check["selective_risk"]
    passed = settings.target_met and risk is not None and risk <= policy.target_risk
    if not passed:
        settings = default_settings(policy)  # keep the plain rule, which did pass
    settings.evidence["check"] = check
    save_settings(store, settings)
    return bool(passed)


def run_monitoring(config: Config) -> dict:
    """Phases 6 and 7: the closed loop on labelled stream data from Sites A, B and C."""
    model, _ = load_model(config.path("final_model.pt"))
    detector = NoveltyDetector.load(config.path("reliability", "novelty.npz"))
    orchestrator = make_orchestrator(config)
    # Start from the initial policy, also after an interrupted run.
    orchestrator.store.keep_only(1)
    orchestrator.status_file.unlink(missing_ok=True)
    audit = AuditAgent(orchestrator, config)
    result = {"normal": {}}

    def score(outputs: Outputs, site: str) -> pd.DataFrame:
        return score_table(outputs, detector, orchestrator.store.active(site))

    for site in TRAIN_SITES:
        outputs = run_site(
            model, load_site(config, site, "stream"), config.image_size, config.mc_samples
        )
        table = score(outputs, site)
        report = audit.review(site, table, f"site_{site}_normal")
        result["normal"][site] = {"severity": report["severity"], "share": report["drifted_share"]}
        for row in table.head(50).to_dict("records"):
            issues = SiteQCAgent(orchestrator.store.active(site).quality_limits).issues(row)
            orchestrator.decide_abstention({**row, "quality_issues": issues})
        print(f"Site {site}, unchanged images: drift {report['severity']}")

    site = SHIFTED_SITE
    shifted = shift_site(load_site(config, site, "stream"), config.seed)
    outputs = run_site(model, shifted, config.image_size, config.mc_samples)
    table = score(outputs, site)
    reference = orchestrator.store.reference(site)
    report = audit.review(site, table, f"site_{site}_camera_change")
    print(f"Site {site}, simulated camera change: drift {report['severity']}")
    write_evidently_report(
        reference, table, config.path("monitoring", f"site_{site}_camera_change_evidently.html")
    )
    result["shifted_site"] = site
    result["camera_change"] = {"severity": report["severity"], "share": report["drifted_share"]}
    if report["assessment"]["action"] == "RELIABILITY_INVESTIGATION":
        agent = ReliabilityAgent(orchestrator, detector, config)
        result["investigation"] = agent.investigate(site, outputs)
        print(result["investigation"]["recommendation"]["text"])
        version = result["investigation"]["recommendation"]["candidate_version"]
        if version is not None:
            result["candidate_loop_validated"] = _prepare_candidate_loop(
                config, orchestrator.store, version, shifted
            )
    save_json(config.path("monitoring", "summary.json"), result)
    return result


def _evaluate_policy(outputs: Outputs, detector: NoveltyDetector, policy) -> dict:
    """The selected model with calibration and with each version of the accept rule."""
    table = score_table(outputs, detector, policy)
    predictions, labels = table["prediction"].to_numpy(), outputs.labels
    confident = (table["confidence"] >= policy.confidence_threshold).to_numpy()
    return {
        "uncalibrated": calibration_metrics(softmax(outputs.logits), labels),
        "calibrated": calibration_metrics(softmax(outputs.logits, policy.temperature), labels),
        "confidence_only": selective_metrics(confident, predictions, labels),
        "full_rule": selective_metrics(accepted_mask(table, policy), predictions, labels),
        "risk_coverage": risk_coverage_curve(
            table["confidence"].to_numpy(), predictions == labels
        ),
    }


def final_sets(config: Config) -> dict:
    return {
        "internal_test": [load_site(config, site, "test") for site in TRAIN_SITES],
        "site_D": [load_site(config, HELD_OUT_SITE, "held_out", allow_held_out=True)],
    }


def _evaluate_loop(config: Config, store: PolicyStore) -> dict:
    """The same pictures with the loop, without it, and with one tool taken away."""
    toolbox, policy = Toolbox.load(config, store), store.get(1)
    settings, plain = load_settings(store, policy), default_settings(policy)
    without = {
        "no_enhance": tuple(t for t in ALL_TOOLS if t != ENHANCE),
        "no_views": tuple(t for t in ALL_TOOLS if t != VIEWS),
        "no_second_opinion": tuple(t for t in ALL_TOOLS if t != SECOND_OPINION),
    }
    result = {}
    for name, sources in final_sets(config).items():
        looks, enhanced, labels = look_at_sites(toolbox, sources)
        result[name] = {
            "no_loop": summarize(examine_all(looks, enhanced, policy, plain), labels),
            "loop": summarize(examine_all(looks, enhanced, policy, settings), labels),
        }
        for label, tools in without.items():
            cases = examine_all(looks, enhanced, policy, settings, tools=tools)
            result[name][label] = summarize(cases, labels)
    return result


def run_final_evaluation(config: Config) -> dict:
    """Test on the internal test split and on held-out Site D, with every setting fixed."""
    target = config.path("evaluation", "final.json")
    if target.exists():
        print("The final evaluation was already done.")
        return load_json(target)
    orchestrator = make_orchestrator(config)
    policy = orchestrator.store.get(1)  # fixed before any Site D image was opened
    detector = NoveltyDetector.load(config.path("reliability", "novelty.npz"))
    selected = load_json(config.path("selection.json"))["selected"]
    fingerprint = hashlib.sha256(json.dumps(asdict(policy), sort_keys=True).encode()).hexdigest()
    result = {
        "selected": selected, "policy_version": policy.version, "policy_sha256": fingerprint,
        "models": {}, "reliability": {},
    }
    held_out = load_site(config, HELD_OUT_SITE, "held_out", allow_held_out=True)
    for name in ("baseline", "fedavg", "fedprox"):
        model, _ = load_model(config.path(name, "best.pt"))
        sets = {
            "internal_test": _run_split(config, model, "test"),
            "site_D": run_site(model, held_out, config.image_size, config.mc_samples),
        }
        result["models"][name] = {}
        for set_name, outputs in sets.items():
            predictions = outputs.logits.argmax(1)
            result["models"][name][set_name] = {
                **grading_metrics(confusion_matrix(outputs.labels, predictions)),
                "qwk_interval": bootstrap_interval(
                    outputs.labels, predictions, quadratic_weighted_kappa
                ),
            }
            if name == selected:
                result["reliability"][set_name] = _evaluate_policy(
                    outputs, detector, policy
                )
        if name == selected:
            table = score_table(sets["site_D"], detector, policy)
            reference = pd.read_csv(orchestrator.store.folder / "reference_v1.csv")
            drift = detect_drift(reference, table, config.min_batch_for_drift)
            result["site_D_drift"] = {k: drift[k] for k in ("severity", "drifted_share")}
            save_json(config.path("monitoring", "site_D_first_look.json"), {
                **drift, "site": HELD_OUT_SITE, "name": "site_D_first_look",
                "mean_confidence": float(table["confidence"].mean()),
                "acceptance_rate": float(np.mean(accepted_mask(table, policy))),
            })
    result["loop"] = _evaluate_loop(config, orchestrator.store)
    result["ablation"] = run_ablation(config, detector)
    save_json(target, result)
    return result
