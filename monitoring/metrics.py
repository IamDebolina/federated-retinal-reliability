"""Grading, calibration and selective-prediction metrics."""

import numpy as np

EPS = 1e-12


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, classes: int = 5) -> np.ndarray:
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def quadratic_weighted_kappa(matrix: np.ndarray) -> float:
    """Agreement that punishes large grading mistakes more than small ones (1 is perfect)."""
    n, grades = matrix.sum(), np.arange(len(matrix))
    penalty = (grades[:, None] - grades[None, :]) ** 2
    expected = np.outer(matrix.sum(1), matrix.sum(0)) / n
    worst = (penalty * expected).sum()
    return float(1 - (penalty * matrix).sum() / worst) if worst > 0 else 0.0


def grading_metrics(matrix: np.ndarray) -> dict:
    """Accuracy, macro-F1 and QWK, plus detection of referable disease (grade 2 or higher)."""
    matrix = np.asarray(matrix)
    hits = np.diag(matrix)
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * hits[totals > 0] / totals[totals > 0]  # skip grades that never occur
    referable, healthy = matrix[2:].sum(), matrix[:2].sum()
    return {
        "n": int(matrix.sum()),
        "accuracy": float(hits.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "qwk": quadratic_weighted_kappa(matrix),
        "referable_sensitivity": float(matrix[2:, 2:].sum() / referable) if referable else None,
        "referable_specificity": float(matrix[:2, :2].sum() / healthy) if healthy else None,
        "confusion": matrix.tolist(),
    }


def reliability_bins(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> list[dict]:
    """Group predictions by confidence and compare confidence with real accuracy."""
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == labels
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        inside = index == b
        if inside.any():
            rows.append(
                {
                    "low": b / bins,
                    "high": (b + 1) / bins,
                    "count": int(inside.sum()),
                    "confidence": float(confidence[inside].mean()),
                    "accuracy": float(correct[inside].mean()),
                }
            )
    return rows


def calibration_metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    """ECE (15 bins), Brier score and negative log-likelihood. Lower is better for all."""
    n = len(labels)
    gaps = [
        r["count"] / n * abs(r["confidence"] - r["accuracy"])
        for r in reliability_bins(probabilities, labels, bins=15)
    ]
    truth = np.eye(probabilities.shape[1])[labels]
    return {
        "ece": float(sum(gaps)),
        "brier": float(((probabilities - truth) ** 2).sum(1).mean()),
        "nll": float(-np.log(probabilities[np.arange(n), labels] + EPS).mean()),
    }


def selective_metrics(accepted: np.ndarray, predictions: np.ndarray, labels: np.ndarray) -> dict:
    """What happens when only accepted predictions are used."""
    n, kept = len(labels), int(accepted.sum())
    wrong = predictions != labels
    missed = accepted & (labels >= 2) & (predictions < 2)
    return {
        "n": n,
        "accepted": kept,
        "coverage": kept / n,
        "referral_rate": 1 - kept / n,
        "selective_risk": float(wrong[accepted].mean()) if kept else None,
        "risk_without_abstention": float(wrong.mean()),
        "missed_referable": int(missed.sum()),
        "missed_referable_without_abstention": int(((labels >= 2) & (predictions < 2)).sum()),
    }


def risk_coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> list[dict]:
    """Error among the most confident x% of predictions, for every 5% step of x."""
    ordered = ~correct[np.argsort(-confidence, kind="stable")]
    n = len(ordered)
    counts = sorted({max(1, round(n * share / 100)) for share in range(5, 101, 5)})
    return [{"coverage": k / n, "risk": float(ordered[:k].mean())} for k in counts]


def bootstrap_interval(labels, predictions, metric, repeats: int = 500, seed: int = 0) -> list:
    """95% interval for a metric computed from a confusion matrix."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(labels), len(labels))
        values.append(metric(confusion_matrix(labels[chosen], predictions[chosen])))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]
