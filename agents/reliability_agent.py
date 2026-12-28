"""Reliability agent: investigates an alert with labelled images and proposes a fix."""

import numpy as np

from agents.site_qc_agent import SiteQCAgent
from common.config import Config
from models.inference import Outputs
from monitoring.metrics import calibration_metrics, selective_metrics
from reliability.calibration import softmax
from reliability.orchestrator import ReliabilityOrchestrator
from reliability.policy import Policy, fit_policy
from reliability.scoring import accepted_mask, score_table
from reliability.uncertainty import NoveltyDetector


class ReliabilityAgent:
    def __init__(
        self, orchestrator: ReliabilityOrchestrator, detector: NoveltyDetector, config: Config
    ):
        self.orchestrator, self.detector, self.config = orchestrator, detector, config

    def measure(self, outputs: Outputs, policy: Policy) -> dict:
        """Calibration and accepted-case error on labelled images under one policy."""
        table = score_table(outputs, self.detector, policy)
        probabilities = softmax(outputs.logits, policy.temperature)
        accepted = accepted_mask(table, policy)
        predictions = table["prediction"].to_numpy()
        return {
            **calibration_metrics(probabilities, outputs.labels),
            **selective_metrics(accepted, predictions, outputs.labels),
        }

    def investigate(self, site: str, stream: Outputs) -> dict:
        """Measure the site, fit a candidate on some patients and validate it on others."""
        half = self._patient_halves(stream)
        fit, check = stream.subset(half == 0), stream.subset(half == 1)
        current = self.orchestrator.store.active(site)
        before = self.measure(check, current)
        risk = before["selective_risk"]
        needs_change = before["ece"] > current.baseline_ece + 0.05 or (
            risk is not None and risk > current.target_risk
        )
        # A site where nearly everything is referred is safe but no longer useful.
        useful = current.evidence["threshold_selection"]["coverage"] / 2
        needs_change = bool(needs_change or before["coverage"] < useful)
        findings, version = {"needs_change": needs_change, "current_policy": before}, None
        if needs_change:
            candidate, after, passed = self._propose(site, fit, check, before)
            findings.update(candidate_policy=after, candidate_passed=passed)
            if passed:
                candidate.evidence["validation"] = {"before": before, "after": after}
                reference = score_table(fit, self.detector, candidate)
                version = self.orchestrator.store.add(candidate, reference).version
        recommendation = self.orchestrator.recommend_recalibration(
            {
                "site": site, "needs_change": needs_change,
                "candidate_version": version, "findings": findings,
            }
        )
        return {"site": site, "findings": findings, "recommendation": recommendation}

    def _propose(self, site, fit, check, before) -> tuple[Policy, dict, bool]:
        # The stream is small, so one half fits everything and the unseen half validates it.
        novelty = self.detector.score(fit.features)
        candidate = fit_policy(
            fit, novelty, fit, novelty,
            target_risk=self.config.target_risk,
            min_accepted=min(self.config.min_accepted, max(10, len(fit.labels) // 4)),
            limit_quantile=self.config.limit_quantile,
            quality_limits=SiteQCAgent.fit(fit.table).limits,
            scope=site, reason=f"Recalibration after drift at Site {site}",
        )
        after = self.measure(check, candidate)
        passed = (
            candidate.target_met
            and after["nll"] <= before["nll"]
            and after["accepted"] > 0
            and after["selective_risk"] <= candidate.target_risk
        )
        return candidate, after, bool(passed)

    def _patient_halves(self, outputs: Outputs) -> np.ndarray:
        """Split by patient so both eyes of one patient stay in the same half."""
        patients = outputs.table["patient_id"].to_numpy()
        names = np.unique(patients)
        order = np.random.default_rng(self.config.seed).permutation(len(names))
        part = dict(zip(names, order % 2))
        return np.array([part[p] for p in patients])
