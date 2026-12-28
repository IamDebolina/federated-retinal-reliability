"""The grading service. The API and the dashboard both use this one class."""

import base64
from collections import deque
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd

from agents.audit_agent import AuditAgent
from agents.site_qc_agent import SiteQCAgent
from common.config import CLASS_NAMES, DISCLAIMER, HELD_OUT_SITE, TRAIN_SITES, Config
from common.io import load_json
from models.efficientnet import load_model
from models.inference import run_images
from preprocessing.image_cleaning import decode, standardize
from preprocessing.image_quality import measure
from reliability.calibration import softmax
from reliability.orchestrator import EventLog, ReliabilityOrchestrator
from reliability.policy import PolicyStore
from reliability.scoring import score_table
from reliability.uncertainty import NoveltyDetector

SITES = [*TRAIN_SITES, HELD_OUT_SITE]
RECENT_LIMIT = 1000


class GradingService:
    def __init__(self, config: Config):
        if not config.path("final_model.pt").exists():
            raise FileNotFoundError(
                f"No trained model in {config.output_dir}. Run the notebook, or unzip "
                "dashboard_bundle.zip into that folder."
            )
        self.config = config
        self.model, self.model_info = load_model(config.path("final_model.pt"))
        self.detector = NoveltyDetector.load(config.path("reliability", "novelty.npz"))
        self.orchestrator = ReliabilityOrchestrator(
            PolicyStore(config.path("reliability", "policies", "x").parent),
            EventLog(config.path("reliability", "events.jsonl")),
            config.path("reliability", "site_status.json"),
        )
        self.audit = AuditAgent(self.orchestrator, config)
        self.recent = {site: deque(maxlen=RECENT_LIMIT) for site in SITES}

    @staticmethod
    def check_site(site: str) -> str:
        if site not in SITES:
            raise KeyError(f"Unknown site '{site}'. Use one of {', '.join(SITES)}")
        return site

    def predict(self, data: bytes, site: str) -> dict:
        """Grade one uploaded image and decide whether a clinician must look at it."""
        self.check_site(site)
        image = standardize(decode(data), self.model_info["stored_size"])
        measurements = measure(image)
        outputs = run_images(
            self.model, image[None], self.model_info["image_size"], self.config.mc_samples
        )
        policy = self.orchestrator.store.active(site)
        row = score_table(outputs, self.detector, policy).iloc[0].to_dict()
        issues = SiteQCAgent(policy.quality_limits).issues(measurements)
        self.recent[site].append({**row, **measurements, "quality_ok": not issues})
        signals = {k: float(row[k]) for k in ("confidence", "entropy", "disagreement", "novelty")}
        decision = self.orchestrator.decide_abstention(
            {"site": site, "prediction": int(row["prediction"]), **signals,
             "quality_issues": issues}
        )
        ok, preview = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        return {
            "prediction": int(row["prediction"]),
            "class_name": CLASS_NAMES[int(row["prediction"])],
            "probabilities": softmax(outputs.logits, policy.temperature)[0].round(4).tolist(),
            **signals,
            "decision": decision.action,
            "reasons": decision.reasons,
            "policy_version": decision.policy_version,
            "confidence_threshold": policy.confidence_threshold,
            "site": site,
            "site_status": decision.site_status,
            "measurements": measurements,
            "preview_jpeg": base64.b64encode(preview).decode() if ok else "",
            "disclaimer": DISCLAIMER,
        }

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
