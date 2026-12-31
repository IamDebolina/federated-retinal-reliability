"""The grading service. The API and the dashboard both use this one class."""

import base64
from collections import deque
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd

from agents.audit_agent import AuditAgent
from agents.case_agent import ALL_TOOLS, SECOND_OPINION, examine, load_settings
from agents.site_qc_agent import SiteQCAgent
from agents.tools import Look, Toolbox, enhance, heatmap
from common.config import CLASS_NAMES, DISCLAIMER, HELD_OUT_SITE, TRAIN_SITES, Config
from common.io import load_json, load_torch
from models.inference import Outputs
from preprocessing.image_cleaning import decode, standardize
from reliability.orchestrator import REFER, EventLog, ReliabilityOrchestrator, case_priority
from reliability.policy import Policy, PolicyStore
from reliability.scoring import score_table

SITES = [*TRAIN_SITES, HELD_OUT_SITE]
RECENT_LIMIT = 200  # drift is judged on the newest pictures
CHECK_EVERY = 25


class GradingService:
    def __init__(self, config: Config):
        if not config.path("final_model.pt").exists():
            raise FileNotFoundError(
                f"No trained model in {config.output_dir}. Run the Colab notebook first, or "
                "unzip dashboard_bundle.zip into that folder."
            )
        self.config = config
        self.model_info = load_torch(config.path("final_model.pt"))
        del self.model_info["state"]
        self.orchestrator = ReliabilityOrchestrator(
            PolicyStore(config.path("reliability", "policies", "x").parent),
            EventLog(config.path("reliability", "events.jsonl")),
            config.path("reliability", "site_status.json"),
        )
        self.toolbox = Toolbox.load(config, self.orchestrator.store)
        self.audit = AuditAgent(self.orchestrator, config)
        self.recent = {site: deque(maxlen=RECENT_LIMIT) for site in SITES}
        self.unchecked = dict.fromkeys(SITES, 0)

    @staticmethod
    def check_site(site: str) -> str:
        if site not in SITES:
            raise KeyError(f"Unknown site '{site}'. Use one of {', '.join(SITES)}")
        return site

    def examine(self, data: bytes, site: str) -> dict:
        """Run the whole agentic loop on one uploaded picture."""
        self.check_site(site)
        store = self.orchestrator.store
        policy, status = store.active(site), self.orchestrator.site_status(site)
        limits = policy.quality_limits
        settings = load_settings(store, policy)
        image = standardize(decode(data), self.model_info["stored_size"])
        look, better = self.toolbox.look(image), {}

        def enhanced_look() -> Look:
            better["image"] = enhance(image, self.toolbox.typical)
            better["look"] = self.toolbox.look(better["image"])
            return better["look"]

        tools = tuple(t for t in ALL_TOOLS if t != SECOND_OPINION or self.toolbox.peer)
        case = examine(look, enhanced_look, policy, settings, status, tools)
        signals = {"novelty": look.novelty, "disagreement": look.disagreement}
        self.orchestrator.record_case(site, policy.version, case, signals)
        audit_step = self._remember(site, look, policy)

        final = better.get("image", image)
        last = better.get("look", look)
        shown = heatmap(self.toolbox.model, final, self.toolbox.image_size, case.prediction)
        return {
            "prediction": case.prediction,
            "class_name": CLASS_NAMES[case.prediction],
            "probabilities": case.probabilities.round(4).tolist(),
            "confidence": case.confidence,
            **signals,
            "decision": case.action,
            "reasons": case.reasons,
            "quality_issues": SiteQCAgent(limits).issues(last.measurements) if limits else [],
            # The back of the eye is always more red than blue, so this catches many wrong photos.
            "wrong_colours": bool(look.measurements["red"] <= look.measurements["blue"]),
            "unfamiliar": bool(last.novelty > policy.novelty_limit),
            "priority": case_priority(case),
            "tools_used": case.tools_used,
            "steps": [*case.trace(), audit_step],
            "policy_version": policy.version,
            "site": site,
            "site_status_before": status,
            "site_status": self.orchestrator.site_status(site),
            "images": {
                "original": _jpeg(image),
                "enhanced": _jpeg(better["image"]) if better else "",
                "heatmap": _jpeg(shown),
            },
            "disclaimer": DISCLAIMER,
        }

    def _remember(self, site: str, look: Look, policy: Policy) -> dict:
        """The feedback part: the audit agent checks for drift after every few pictures.

        Its verdict changes the site's status, and that changes how the next picture is handled.
        """
        outputs = Outputs(
            look.logits[None], np.array([look.disagreement]), np.zeros((1, 1)),
            pd.DataFrame([{**look.measurements, "image_id": "", "site": site}]),
        )
        row = score_table(outputs, None, policy, novelty=np.array([look.novelty]))
        self.recent[site].append(row.iloc[0].to_dict())
        self.unchecked[site] += 1
        seen, needed = len(self.recent[site]), self.config.min_batch_for_drift
        step = {"agent": "Audit agent", "title": "Record and watch for drift", "outcome": "ok"}
        if seen < needed:
            text = f"Recorded. Drift is checked once {needed} pictures have come in ({seen} so far)"
        elif self.unchecked[site] < CHECK_EVERY and seen > needed:
            text = f"Recorded. Next drift check in {CHECK_EVERY - self.unchecked[site]} pictures"
        else:
            self.unchecked[site] = 0
            report = self.check_drift(site)
            after = report["assessment"]["status"]
            text = (
                f"Drift check: {report['severity'].replace('_', ' ')}. "
                f"Site {site} is now '{after}' for the next picture"
            )
            step["outcome"] = "ok" if after == "normal" else "problem"
        return {**step, "detail": text}

    def referrals(self, limit: int = 100) -> list[dict]:
        """Pictures waiting for a clinician, possible severe disease first."""
        waiting = [
            e for e in self.orchestrator.log.read(1000)
            if e["kind"] == "case" and e["action"] == REFER
        ]
        waiting.sort(key=lambda e: e["priority"] != "high")
        return [{k: v for k, v in e.items() if k != "steps"} for e in waiting[:limit]]

    def check_drift(self, site: str) -> dict:
        """Run the audit agent on the images this service has recently seen from a site."""
        self.check_site(site)
        columns = [*self.orchestrator.store.reference(site).columns]
        table = pd.DataFrame(list(self.recent[site]), columns=columns)
        return self.audit.review(site, table, f"site_{site}_live")

    def policies(self) -> list[dict]:
        return [asdict(policy) for policy in self.orchestrator.store.all()]

    def decide_policy(self, version: int, approve: bool, person: str) -> dict:
        return self.orchestrator.decide_policy(version, approve, person)

    def release_hold(self, site: str, person: str) -> dict:
        self.orchestrator.release_hold(self.check_site(site), person)
        return self.site_statuses()

    def site_statuses(self) -> dict:
        return {site: self.orchestrator.site_status(site) for site in SITES}

    def events(self, limit: int = 200) -> list[dict]:
        return self.orchestrator.log.read(limit)

    def training(self) -> dict:
        """Everything the federated training page shows."""
        path = self.config.path
        return {
            "history": {
                name: load_json(path(name, "history.json"), [])
                for name in ("baseline", "fedavg", "fedprox")
            },
            "selection": load_json(path("selection.json"), {"selected": None}),
            "loop": load_json(path("reliability", "loop.json"), {"settings": None}),
            "data": load_json(path("data_summary.json"), {"sites": {}}),
            "final": load_json(path("evaluation", "final.json"), {"models": {}}),
            "profile": self.model_info["details"].get("profile", "unknown"),
        }

    def monitoring(self) -> dict:
        """Calibration results and every saved drift report, newest names included."""
        folder = self.config.path("monitoring", "x").parent
        reports = [load_json(p) for p in sorted(folder.glob("site_*.json"))]
        return {
            "calibration": load_json(self.config.path("reliability", "calibration.json")),
            "reports": reports,
            "statuses": self.site_statuses(),
        }


def _jpeg(image: np.ndarray) -> str:
    _, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return base64.b64encode(data).decode()


def json_ready(value):
    """Replace NumPy values and NaN, which JSON cannot hold."""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
