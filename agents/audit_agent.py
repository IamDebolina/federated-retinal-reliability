"""Audit agent: watches each site after deployment and alerts the orchestrator."""

import pandas as pd

from common.config import Config
from common.io import save_json
from monitoring.drift_detection import detect_drift
from reliability.orchestrator import ReliabilityOrchestrator
from reliability.policy import now
from reliability.scoring import accepted_mask


class AuditAgent:
    def __init__(self, orchestrator: ReliabilityOrchestrator, config: Config):
        self.orchestrator, self.config = orchestrator, config

    def review(self, site: str, table: pd.DataFrame, name: str) -> dict:
        """Check one unlabelled batch, save a report and pass the result on.

        table is a score_table of the site's recent images.
        """
        store = self.orchestrator.store
        policy = store.active(site)
        report = detect_drift(store.reference(site), table, self.config.min_batch_for_drift)
        report.update(
            name=name, site=site, time=now(), policy_version=policy.version,
            mean_confidence=float(table["confidence"].mean()) if len(table) else None,
            acceptance_rate=float(accepted_mask(table, policy).mean()) if len(table) else None,
        )
        report["assessment"] = self.orchestrator.assess_reliability(
            {"site": site, "drift_severity": report["severity"]}
        )
        save_json(self.config.path("monitoring", f"{name}.json"), report)
        return report
