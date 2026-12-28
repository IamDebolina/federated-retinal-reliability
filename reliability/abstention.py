"""Choose when the model may answer, from data and a stated error target."""

import numpy as np


def wilson_upper(errors: np.ndarray, n: np.ndarray, z: float = 1.645) -> np.ndarray:
    """Upper end of a one-sided 95% interval for an error rate."""
    rate = errors / n
    centre = rate + z**2 / (2 * n)
    spread = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2))
    return (centre + spread) / (1 + z**2 / n)


def choose_threshold(
    confidence: np.ndarray,
    correct: np.ndarray,
    eligible: np.ndarray,
    target_risk: float,
    min_accepted: int,
) -> dict:
    """Accept as many images as possible while the error rate stays under target_risk.

    The check uses the upper end of the interval, not the observed error, so a lucky small
    sample cannot set the threshold. Images that fail the other checks (eligible is False)
    are never accepted. If no threshold qualifies, target_met is False and the threshold
    with the lowest upper bound is returned for reporting only.
    """
    total = len(confidence)
    order = np.argsort(-confidence[eligible], kind="stable")
    ranked = confidence[eligible][order]
    if len(ranked) < min_accepted:
        raise ValueError(f"Only {len(ranked)} usable images; at least {min_accepted} are needed")
    counts = np.arange(1, len(ranked) + 1)
    errors = np.cumsum(~correct[eligible][order])
    upper = wilson_upper(errors, counts)
    # A threshold accepts every image with the same confidence, so only cut between values.
    allowed = np.append(ranked[1:] < ranked[:-1], True) & (counts >= min_accepted)
    passing = np.flatnonzero(allowed & (upper <= target_risk))
    met = len(passing) > 0
    if met:
        chosen = passing[-1]
    else:
        chosen = np.flatnonzero(allowed)[np.argmin(upper[allowed])]
    return {
        "threshold": float(ranked[chosen]),
        "target_met": met,
        "coverage": float(counts[chosen] / total),
        "observed_risk": float(errors[chosen] / counts[chosen]),
        "risk_upper_bound": float(upper[chosen]),
    }
