"""Metrics with 95% intervals. Both eyes of a patient are always resampled together."""

import numpy as np
import pandas as pd

RESAMPLES = 2000
METRICS = ("coverage", "selective_risk", "referral_rate")


def patient_weights(table: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """How often each image is drawn in each resample (resamples x images).

    Rows must be one arm of one set. The same seed gives every arm the same patients, which is
    what makes differences between arms paired. APTOS has no patient ids, so there each image
    counts as its own patient.
    """
    codes = pd.factorize(table["site"].astype(str) + "/" + table["patient_id"].astype(str))[0]
    groups = codes.max() + 1
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(groups, np.full(groups, 1 / groups), size=RESAMPLES)
    return draws[:, codes]


def wilson(errors: int, n: int, z: float = 1.96) -> tuple[float, float]:
    rate = errors / n
    centre = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    return np.divide(top, bottom, out=np.full(len(top), np.nan), where=bottom > 0)


def measure(accepted: np.ndarray, wrong: np.ndarray, weights: np.ndarray) -> dict:
    """Estimate and resampled values of every metric for one arm."""
    used, bad = weights @ accepted.astype(float), weights @ (accepted & wrong).astype(float)
    total = weights.sum(1)
    n, kept, errors = len(accepted), int(accepted.sum()), int((accepted & wrong).sum())
    coverage = used / total
    return {
        "n": n, "accepted": kept, "errors": errors,
        "coverage": (kept / n, coverage),
        "selective_risk": (errors / kept if kept else np.nan, _ratio(bad, used)),
        "referral_rate": (1 - kept / n, 1 - coverage),
    }


def interval(values: np.ndarray) -> tuple[float, float]:
    """Percentile interval; undefined when many resamples accept nothing."""
    if np.isnan(values).mean() > 0.05:
        return np.nan, np.nan
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def summarize(decisions: pd.DataFrame, reference: str = "full") -> pd.DataFrame:
    """One row per set, arm and metric, with the paired difference from the reference arm."""
    rows = []
    for name, inside in decisions.groupby("set", sort=False):
        arms = dict(list(inside.groupby("arm", sort=False)))
        ids = arms[reference]["image_id"].to_numpy()
        weights = patient_weights(arms[reference])
        results = {}
        for arm, table in arms.items():
            if not np.array_equal(table["image_id"].to_numpy(), ids):
                raise ValueError(f"{name}: the arms do not cover the same images")
            results[arm] = measure(
                table["accepted"].to_numpy(bool), table["wrong"].to_numpy(bool), weights
            )
        for arm, result in results.items():
            for metric in METRICS:
                value, draws = result[metric]
                low, high = interval(draws)
                method = "patient bootstrap"
                if metric == "selective_risk" and result["accepted"] and result["errors"] in (
                    0, result["accepted"]
                ):
                    # Resampling cannot show uncertainty when every outcome is the same.
                    low, high = wilson(result["errors"], result["accepted"])
                    method = "Wilson"
                other, other_draws = results[reference][metric]
                change_low, change_high = interval(draws - other_draws)
                rows.append(
                    {
                        "set": name, "arm": arm, "metric": metric, "n": result["n"],
                        "accepted": result["accepted"], "errors": result["errors"],
                        "value": value, "low": low, "high": high, "interval": method,
                        "minus_full": value - other,
                        "minus_full_low": change_low, "minus_full_high": change_high,
                    }
                )
    return pd.DataFrame(rows)


def risk_curve(table: pd.DataFrame, smallest: int = 30) -> pd.DataFrame:
    """Error among the most confident images at every coverage level, with a pointwise band.

    Coverage below `smallest` images is left out, because one error would move it by points.
    """
    ordered = table.sort_values("confidence", ascending=False, kind="stable")
    wrong = ordered["wrong"].to_numpy(float)
    n = len(ordered)
    grid = np.unique(np.linspace(min(smallest, n), n, 100).round().astype(int))
    weights = patient_weights(ordered)
    seen, bad = weights.cumsum(1), (weights * wrong).cumsum(1)
    levels, low, high = grid / n, [], []
    for level in levels:
        at = (seen >= level * seen[:, -1:]).argmax(1)  # the same coverage in every resample
        rates = _ratio(bad[np.arange(len(at)), at], seen[np.arange(len(at)), at])
        a, b = np.nanpercentile(rates, [2.5, 97.5])
        low.append(a)
        high.append(b)
    return pd.DataFrame(
        {"coverage": levels, "risk": wrong.cumsum()[grid - 1] / grid, "low": low, "high": high}
    )


def summarize_streams(streams: pd.DataFrame, reference: str = "agentic_loop") -> pd.DataFrame:
    """The camera-change experiment: values from the saved streams, intervals over patients."""
    counts = ["images", "used", "wrong"]
    totals = streams.groupby(["resample", "phase", "arm"])[counts].sum()
    coverage = (totals["used"] / totals["images"]).unstack(["phase", "arm"])
    risk = (totals["wrong"] / totals["used"].where(totals["used"] > 0)).unstack(["phase", "arm"])
    rows = []
    for metric, table in (
        ("coverage", coverage), ("selective_risk", risk), ("referral_rate", 1 - coverage)
    ):
        for phase, arm in table.columns:
            values, other = table[phase, arm], table[phase, reference]
            drawn = values.index >= 0
            low, high = interval(values[drawn].to_numpy())
            if metric == "selective_risk" and low == high:
                low = high = np.nan  # no error in any resample says little about uncertainty
            change = interval((values - other)[drawn].to_numpy())
            rows.append(
                {
                    "phase": phase, "arm": arm, "metric": metric,
                    "value": values[-1], "low": low, "high": high,
                    "minus_full": values[-1] - other[-1],
                    "minus_full_low": change[0], "minus_full_high": change[1],
                }
            )
    return pd.DataFrame(rows)
