"""Site QC agent: checks each site's images before anything else uses them."""

import numpy as np
import pandas as pd

from common.config import TRAIN_SITES, Config
from common.io import save_json

# Limits come from the training images themselves: the most extreme 0.5% on each side.
LOW, HIGH = 0.005, 0.995


class SiteQCAgent:
    def __init__(self, limits: dict[str, list[float]]):
        self.limits = limits

    @classmethod
    def fit(cls, table: pd.DataFrame) -> "SiteQCAgent":
        """Learn limits from training images only."""
        limits = {
            "brightness": [table["brightness"].quantile(LOW), table["brightness"].quantile(HIGH)],
            "contrast": [table["contrast"].quantile(LOW), np.inf],
            "sharpness": [table["sharpness"].quantile(LOW), np.inf],
        }
        return cls({k: [float(a), float(min(b, 1e12))] for k, (a, b) in limits.items()})

    def issues(self, measurements: dict) -> list[str]:
        """Plain-language problems with one image. Empty means the image is usable."""
        found = []
        if measurements["brightness"] < self.limits["brightness"][0]:
            found.append("too dark")
        if measurements["brightness"] > self.limits["brightness"][1]:
            found.append("too bright")
        if measurements["contrast"] < self.limits["contrast"][0]:
            found.append("very low contrast")
        if measurements["sharpness"] < self.limits["sharpness"][0]:
            found.append("blurred")
        return found

    def report(self, table: pd.DataFrame) -> dict:
        flagged = [self.issues(row) for row in table.to_dict("records")]
        kinds = pd.Series([issue for issues in flagged for issue in issues], dtype=str)
        return {
            "images": len(table),
            "flagged": sum(bool(issues) for issues in flagged),
            "issues": {k: int(v) for k, v in kinds.value_counts().items()},
        }


def run_site_qc(config: Config) -> dict:
    """Fit the limits on training images, save a report on each site and return the limits."""
    tables = {
        site: pd.read_csv(config.data_dir / f"site_{site}" / "manifest.csv")
        for site in TRAIN_SITES
    }
    everything = pd.concat(tables.values())
    agent = SiteQCAgent.fit(everything[everything["split"] == "train"])
    report = {site: agent.report(table) for site, table in tables.items()}
    save_json(config.path("reliability", "site_qc.json"), report)
    return agent.limits
