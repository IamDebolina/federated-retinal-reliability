"""Compare new images with reference images, without needing any labels."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from preprocessing.image_quality import IMAGE_FEATURES
from reliability.scoring import MODEL_FEATURES

FEATURES = [*IMAGE_FEATURES, *MODEL_FEATURES]
PSI_LIMIT = 0.25  # common rule of thumb for a large shift
P_LIMIT = 0.001
CRITICAL_SHARE = 0.3


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI over bins that each hold about 10% of the reference data."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    old = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=len(edges) + 1)
    new = np.bincount(np.searchsorted(edges, current, side="right"), minlength=len(edges) + 1)
    old = (old + 0.5) / (len(reference) + 0.5 * len(old))
    new = (new + 0.5) / (len(current) + 0.5 * len(new))
    return float(((new - old) * np.log(new / old)).sum())


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, min_batch: int) -> dict:
    """Test every feature and give an overall severity.

    A feature counts as drifted when the shift is both large (PSI) and unlikely to be chance
    (Kolmogorov-Smirnov test). Drift means the data changed; it does not prove that accuracy
    fell. Only labelled images can show that.
    """
    if len(current) < min_batch:
        return {"severity": "insufficient_data", "n": len(current), "features": []}
    rows = []
    for name in FEATURES:
        old, new = reference[name].to_numpy(float), current[name].to_numpy(float)
        psi, p_value = population_stability_index(old, new), float(ks_2samp(old, new).pvalue)
        rows.append(
            {
                "feature": name,
                "psi": psi,
                "p_value": p_value,
                "reference_mean": float(old.mean()),
                "current_mean": float(new.mean()),
                "drifted": psi > PSI_LIMIT and p_value < P_LIMIT,
            }
        )
    share = float(np.mean([row["drifted"] for row in rows]))
    severity = "critical" if share >= CRITICAL_SHARE else "warning" if share > 0 else "none"
    return {
        "severity": severity, "n": len(current), "n_reference": len(reference),
        "drifted_share": share, "features": rows,
    }
