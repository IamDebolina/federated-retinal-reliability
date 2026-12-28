"""The Reliability Orchestrator: fixed, readable rules. It is not an LLM.

It applies the approved policy to each prediction, reacts to drift alerts and recommends
recalibration. It never changes a threshold itself.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from common.io import load_json, save_json
from reliability.policy import PolicyStore, now

ACCEPT = "AI_PREDICTION"
REFER = "CLINICIAN_REVIEW"
INVESTIGATE = "RELIABILITY_INVESTIGATION"
RECALIBRATE = "RECOMMEND_RECALIBRATION"
NO_ACTION = "NO_ACTION"

NORMAL, WATCH, HOLD = "normal", "watch", "hold"


@dataclass
class Decision:
    action: str
    reasons: list[str]
    policy_version: int
    site_status: str


def case_priority(case) -> str:
    """Referred cases where any opinion suggested severe disease should be seen first."""
    if case.action == ACCEPT:
        return "none"
    return "high" if case.worst_grade >= 3 else "routine"


class EventLog:
    """An append-only record of every decision, one JSON object per line."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind: str, **details) -> None:
        line = json.dumps({"time": now(), "kind": kind, **details}, default=float)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    def read(self, limit: int = 200) -> list[dict]:
        """The newest events first."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(line) for line in reversed(lines)]


class ReliabilityOrchestrator:
    def __init__(self, store: PolicyStore, log: EventLog, status_file: Path):
        self.store, self.log, self.status_file = store, log, Path(status_file)

    # Site status -------------------------------------------------------------

    def site_status(self, site: str) -> str:
        return load_json(self.status_file, {"sites": {}})["sites"].get(site, NORMAL)

    def set_site_status(self, site: str, status: str, reason: str) -> None:
        saved = load_json(self.status_file, {"sites": {}})
        previous = saved["sites"].get(site, NORMAL)
        saved["sites"][site] = status
        save_json(self.status_file, saved)
        if status != previous:
            self.log.write("site_status", site=site, before=previous, after=status, reason=reason)

    # The three responsibilities ----------------------------------------------

    def assess_reliability(self, metrics: dict) -> dict:
        """Judge a site from its drift severity and, when labels exist, its measured error.

        metrics: site, drift_severity ("none", "warning", "critical", "insufficient_data"),
        and optionally ece and selective_risk from labelled images.
        """
        site = metrics["site"]
        policy = self.store.active(site)
        severity, reasons, status = metrics["drift_severity"], [], NORMAL
        if severity == "critical":
            status = HOLD
            reasons.append("Critical drift: every case is referred until a person has reviewed it")
        elif severity == "warning":
            status = WATCH
            reasons.append("Some measurements moved away from the reference data")
        elif severity == "insufficient_data":
            status = self.site_status(site)  # too few images to change anything
            reasons.append("Too few images to judge drift")
        ece, risk = metrics.get("ece"), metrics.get("selective_risk")
        if ece is not None and ece > policy.baseline_ece + 0.05:
            status = HOLD
            reasons.append(f"Calibration error rose to {ece:.3f} from {policy.baseline_ece:.3f}")
        if risk is not None and risk > policy.target_risk:
            status = HOLD
            reasons.append(f"Error among accepted cases is {risk:.1%}, above the target")
        # A hold is only lifted by approving a policy or by release_hold, both done by a person.
        if status != HOLD and self.site_status(site) == HOLD:
            status = HOLD
            reasons.append("The site is still on hold from an earlier alert")
        action = INVESTIGATE if status == HOLD else NO_ACTION
        self.set_site_status(site, status, "; ".join(reasons))
        self.log.write(
            "assessment", site=site, action=action, status=status, severity=severity,
            reasons=reasons,
        )
        return {"site": site, "action": action, "status": status, "reasons": reasons}

    def decide_abstention(self, prediction: dict, record: bool = True) -> Decision:
        """Accept one prediction or send it to a clinician, and say why.

        prediction: site, confidence, disagreement, novelty and optionally quality_issues.
        """
        site = prediction["site"]
        policy, status, reasons = self.store.active(site), self.site_status(site), []
        if status == HOLD:
            reasons.append(f"Site {site} is on hold after a reliability alert")
        reasons += [f"Image quality: {issue}" for issue in prediction.get("quality_issues", [])]
        if not policy.target_met:
            reasons.append(f"Policy v{policy.version} does not meet its error target")
        if prediction["confidence"] < policy.confidence_threshold:
            reasons.append(
                f"Confidence {prediction['confidence']:.1%} is below the "
                f"{policy.confidence_threshold:.1%} threshold"
            )
        if prediction["disagreement"] > policy.disagreement_limit:
            reasons.append("The model disagrees with itself across dropout samples")
        if prediction["novelty"] > policy.novelty_limit:
            reasons.append("The image looks unlike the images the model was calibrated on")
        action = REFER if reasons else ACCEPT
        decision = Decision(action, reasons or ["All checks passed"], policy.version, status)
        if record:
            details = {k: v for k, v in prediction.items() if k != "site"}
            self.log.write(
                "decision", site=site, action=action, reasons=decision.reasons,
                policy_version=policy.version, **details,
            )
        return decision

    def record_case(self, site: str, policy_version: int, case, signals: dict) -> None:
        """Log one picture that the case agent examined, with every step it took."""
        self.log.write(
            "case", site=site, action=case.action, prediction=case.prediction,
            confidence=case.confidence, reasons=case.reasons, tools=case.tools_used,
            policy_version=policy_version, signals=signals, steps=case.trace(),
            priority=case_priority(case),
        )

    def recommend_recalibration(self, drift_status: dict) -> dict:
        """Turn an investigation result into a recommendation. A person still decides.

        drift_status: site, needs_change (bool), candidate_version (int or None), findings.
        """
        site, version = drift_status["site"], drift_status.get("candidate_version")
        if version is not None:
            action = RECALIBRATE
            text = f"Policy v{version} passed validation for Site {site} and awaits approval"
        elif drift_status["needs_change"]:
            action = INVESTIGATE
            text = f"Recalibration does not fix Site {site}. Keep the hold and consider retraining"
        else:
            action = NO_ACTION
            text = f"Labelled images show Site {site} is still reliable. A person may lift the hold"
        self.log.write(
            "recommendation", site=site, action=action, text=text, candidate_version=version,
            findings=drift_status.get("findings", {}),
        )
        return {"site": site, "action": action, "text": text, "candidate_version": version}

    # Human decisions ---------------------------------------------------------

    def decide_policy(self, version: int, approve: bool, person: str) -> dict:
        """Approve or reject a candidate. Approving a site policy also lifts that site's hold."""
        policy = self.store.decide(version, approve, person)
        self.log.write(
            "policy_decision", version=version, status=policy.status, scope=policy.scope,
            person=policy.decided_by,
        )
        if approve and policy.scope != "global":
            self.set_site_status(policy.scope, NORMAL, f"Policy v{version} approved by {person}")
        return {"version": version, "status": policy.status, "scope": policy.scope}

    def release_hold(self, site: str, person: str) -> None:
        if not person.strip():
            raise ValueError("The name of the person deciding is required")
        self.set_site_status(site, NORMAL, f"Hold lifted by {person.strip()}")
