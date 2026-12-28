"""Combine a model, its novelty detector and the active policies into one scorer."""

import numpy as np
import pandas as pd

from agents.site_qc_agent import SiteQCAgent
from models.inference import Outputs
from preprocessing.image_quality import IMAGE_FEATURES
from reliability.calibration import softmax
from reliability.policy import Policy
from reliability.uncertainty import NoveltyDetector, entropy

MODEL_FEATURES = ["confidence", "entropy", "disagreement", "novelty"]


def score_table(
    outputs: Outputs, detector: NoveltyDetector | None, policy: Policy, novelty=None
) -> pd.DataFrame:
    """One row per image: prediction, reliability signals and image measurements.

    Pass novelty when it was already computed; otherwise the detector works it out.
    """
    probabilities = softmax(outputs.logits, policy.temperature)
    table = pd.DataFrame(
        {
            "prediction": probabilities.argmax(1),
            "confidence": probabilities.max(1),
            "entropy": entropy(probabilities),
            "disagreement": outputs.disagreement,
            "novelty": detector.score(outputs.features) if novelty is None else novelty,
        }
    )
    if outputs.table is not None:
        for column in ("image_id", "site", *IMAGE_FEATURES):
            table[column] = outputs.table[column].to_numpy()
        if policy.quality_limits:
            quality = SiteQCAgent(policy.quality_limits)
            rows = table[IMAGE_FEATURES].to_dict("records")
            table["quality_ok"] = [not quality.issues(row) for row in rows]
    return table


def accepted_mask(table: pd.DataFrame, policy: Policy) -> np.ndarray:
    """The same accept rule the orchestrator uses, for a whole table."""
    accepted = policy.accepts(table["confidence"], table["disagreement"], table["novelty"])
    if "quality_ok" in table:
        accepted &= table["quality_ok"]
    return accepted.to_numpy(bool)
