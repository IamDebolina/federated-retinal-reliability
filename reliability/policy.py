"""Versioned decision policies. A new one does nothing until a person approves it."""

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common.io import load_json, save_json
from monitoring.metrics import calibration_metrics
from reliability.abstention import choose_threshold
from reliability.calibration import fit_temperature, softmax

GLOBAL = "global"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Policy:
    """Everything needed to turn model output into accept or refer."""

    temperature: float
    confidence_threshold: float
    disagreement_limit: float
    novelty_limit: float
    target_risk: float
    target_met: bool
    baseline_ece: float
    scope: str = GLOBAL  # "global", or one site name
    version: int = 0
    status: str = "candidate"  # candidate, approved, rejected
    created_at: str = ""
    decided_by: str = ""
    decided_at: str = ""
    reason: str = ""
    evidence: dict | None = None
    quality_limits: dict | None = None  # see agents/site_qc_agent.py

    def accepts(self, confidence, disagreement, novelty):
        """The accept rule. Works on single values and on arrays.

        A policy that could not meet its error target accepts nothing.
        """
        return (
            self.target_met
            & (confidence >= self.confidence_threshold)
            & (disagreement <= self.disagreement_limit)
            & (novelty <= self.novelty_limit)
        )


def fit_policy(
    calib, calib_novelty, tune, tune_novelty, *,
    target_risk: float, min_accepted: int, limit_quantile: float,
    quality_limits: dict, scope: str = GLOBAL, reason: str = "",
) -> Policy:
    """Fit the temperature and limits on one split and the threshold on another."""
    temperature = fit_temperature(calib.logits, calib.labels)
    disagreement_limit = float(np.quantile(calib.disagreement, limit_quantile))
    novelty_limit = float(np.quantile(calib_novelty, limit_quantile))
    probabilities = softmax(tune.logits, temperature)
    eligible = (tune.disagreement <= disagreement_limit) & (tune_novelty <= novelty_limit)
    choice = choose_threshold(
        probabilities.max(1), probabilities.argmax(1) == tune.labels, eligible,
        target_risk, min_accepted,
    )
    return Policy(
        temperature=temperature,
        confidence_threshold=choice["threshold"],
        disagreement_limit=disagreement_limit,
        novelty_limit=novelty_limit,
        target_risk=target_risk,
        target_met=choice["target_met"],
        baseline_ece=calibration_metrics(probabilities, tune.labels)["ece"],
        scope=scope,
        reason=reason,
        quality_limits=quality_limits,
        evidence={"threshold_selection": choice},
    )


class PolicyStore:
    """Policies saved as numbered JSON files, each with its drift reference data."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, version: int) -> Path:
        return self.folder / f"policy_v{int(version)}.json"

    def versions(self) -> list[int]:
        found = (re.fullmatch(r"policy_v(\d+)\.json", p.name) for p in self.folder.iterdir())
        return sorted(int(match[1]) for match in found if match)

    def get(self, version: int) -> Policy:
        if version not in self.versions():
            raise KeyError(f"There is no policy version {version}")
        return Policy(**load_json(self._path(version)))

    def all(self) -> list[Policy]:
        return [self.get(version) for version in self.versions()]

    def add(self, policy: Policy, reference: pd.DataFrame) -> Policy:
        """Save a new candidate. The reference table is what drift is later compared with."""
        policy.version = max(self.versions(), default=0) + 1
        policy.status, policy.created_at = "candidate", now()
        reference.to_csv(self.folder / f"reference_v{policy.version}.csv", index=False)
        save_json(self._path(policy.version), asdict(policy))
        return policy

    def decide(self, version: int, approve: bool, person: str) -> Policy:
        """Record a person's decision on a candidate."""
        policy = self.get(version)
        if policy.status != "candidate":
            raise ValueError(f"Policy version {version} is already {policy.status}")
        if not person.strip():
            raise ValueError("The name of the person deciding is required")
        policy.status = "approved" if approve else "rejected"
        policy.decided_by, policy.decided_at = person.strip(), now()
        save_json(self._path(version), asdict(policy))
        return policy

    def keep_only(self, version: int) -> None:
        """Delete every other version. Used when the monitoring experiment starts over."""
        for other in self.versions():
            if other != version:
                self._path(other).unlink()
                (self.folder / f"reference_v{other}.csv").unlink(missing_ok=True)
                self.loop_path(other).unlink(missing_ok=True)

    def active(self, site: str | None = None) -> Policy:
        """The newest approved policy for a site, or the newest approved global one."""
        approved = [p for p in self.all() if p.status == "approved"]
        for scope in (site, GLOBAL):
            matching = [p for p in approved if scope and p.scope == scope]
            if matching:
                return max(matching, key=lambda p: p.version)
        raise LookupError("No approved policy yet. Run the 'reliability' stage first.")

    def loop_path(self, version: int) -> Path:
        """Settings of the case agent's loop for a policy (see agents/case_agent.py)."""
        return self.folder / f"loop_v{int(version)}.json"

    def reference_table(self, version: int) -> pd.DataFrame:
        return pd.read_csv(self.folder / f"reference_v{int(version)}.csv")

    def reference(self, site: str) -> pd.DataFrame:
        """Drift reference rows for a site; an unknown site is compared with all sites."""
        policy = self.active(site)
        table = self.reference_table(policy.version)
        own = table[table["site"] == site]
        return own if len(own) else table
