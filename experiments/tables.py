"""The comparison tables, used by the report page and saved for a paper (CSV and LaTeX)."""

from pathlib import Path

import pandas as pd

from common.config import CLASS_NAMES, Config
from common.io import load_json

MODELS = {"baseline": "Central baseline", "fedavg": "FedAvg", "fedprox": "FedProx"}
TEST_SETS = {"internal_test": "Sites A, B, C test", "site_D": "Site D (held out)"}
ARMS = {
    "model_only": "Model only", "fixed_threshold": "Fixed threshold",
    "all_checks": "All checks, no monitoring", "orchestrator": "Monitoring, no loop",
    "agentic_loop": "Full agentic loop",
}


def percent(value) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def data_table(config: Config) -> pd.DataFrame:
    sites = load_json(config.path("data_summary.json"))["sites"]
    return pd.DataFrame(
        [
            {"Site": site, "Images": v["images"], **dict(zip(CLASS_NAMES, v["grades"]))}
            for site, v in sorted(sites.items())
        ]
    )


def grading_table(config: Config) -> pd.DataFrame:
    final = load_json(config.path("evaluation", "final.json"))
    rows = []
    for name, sets in final["models"].items():
        for key, label in TEST_SETS.items():
            m = sets[key]
            low, high = m["qwk_interval"]
            rows.append(
                {
                    "Model": MODELS[name] + (" (selected)" if name == final["selected"] else ""),
                    "Tested on": label, "Images": m["n"],
                    "QWK (95% CI)": f"{m['qwk']:.3f} ({low:.3f} to {high:.3f})",
                    "Macro-F1": f"{m['macro_f1']:.3f}", "Accuracy": percent(m["accuracy"]),
                    "Referable DR sensitivity": percent(m["referable_sensitivity"]),
                    "Referable DR specificity": percent(m["referable_specificity"]),
                }
            )
    return pd.DataFrame(rows)


def calibration_table(config: Config) -> pd.DataFrame:
    final = load_json(config.path("evaluation", "final.json"))
    rows = []
    for key, label in TEST_SETS.items():
        for stage, name in (("uncalibrated", "Before"), ("calibrated", "After")):
            m = final["reliability"][key][stage]
            rows.append(
                {"Tested on": label, "Temperature scaling": name, "ECE": f"{m['ece']:.3f}",
                 "Brier score": f"{m['brier']:.3f}", "NLL": f"{m['nll']:.3f}"}
            )
    return pd.DataFrame(rows)


def abstention_table(config: Config) -> pd.DataFrame:
    final = load_json(config.path("evaluation", "final.json"))
    met = load_json(config.path("reliability", "calibration.json"))["threshold"]["target_met"]
    confidence = "Confidence only" + ("" if met else " (best threshold, but it failed the limit)")
    rules = {"confidence_only": confidence, "full_rule": "All checks"}
    rows = []
    for key, label in TEST_SETS.items():
        results = final["reliability"][key]
        everything = results["full_rule"]
        rows.append(
            {"Tested on": label, "Rule": "No abstention", "Coverage": percent(1.0),
             "Referred": percent(0.0),
             "Error if used": percent(everything["risk_without_abstention"]),
             "Referable cases missed": everything["missed_referable_without_abstention"]}
        )
        for rule, name in rules.items():
            m = results[rule]
            rows.append(
                {"Tested on": label, "Rule": name, "Coverage": percent(m["coverage"]),
                 "Referred": percent(m["referral_rate"]),
                 "Error if used": percent(m["selective_risk"]),
                 "Referable cases missed": m["missed_referable"]}
            )
    return pd.DataFrame(rows)


def ablation_table(config: Config) -> pd.DataFrame:
    ablation = load_json(config.path("evaluation", "final.json"))["ablation"]
    names = {"normal": "Before the camera change", "changed": "After the camera change"}
    rows = []
    for phase, label in names.items():
        for row in (r for r in ablation["phases"] if r["phase"] == phase):
            rows.append(
                {
                    "Images": label, "Way of working": ARMS[row["arm"]],
                    "Handled by AI": percent(row["coverage"]),
                    "Error if used": percent(row["error_if_used"]),
                    "Wrong AI answers per 100 images":
                        f"{row['wrong_per_100']:.1f} (SD {row['wrong_per_100_sd']:.1f})",
                    "Referable cases missed per 100 images":
                        f"{row['missed_per_100']:.1f} (SD {row['missed_per_100_sd']:.1f})",
                }
            )
    return pd.DataFrame(rows)


LOOP_ARMS = {
    "no_loop": "No loop (one look)", "loop": "Agentic loop",
    "no_enhance": "Loop without enhancement", "no_views": "Loop without 8 angles",
    "no_second_opinion": "Loop without second model",
}


def loop_table(config: Config) -> pd.DataFrame:
    results = load_json(config.path("evaluation", "final.json"))["loop"]
    rows = []
    for key, label in TEST_SETS.items():
        for arm, name in LOOP_ARMS.items():
            m = results[key][arm]
            again = m["accepted_after_re_examination"]
            rows.append(
                {
                    "Tested on": label, "Way of working": name,
                    "Handled by AI": percent(m["coverage"]),
                    "Error if used": percent(m["selective_risk"]),
                    "Referable cases missed": m["missed_referable"],
                    "Re-examined": m["re_examined"],
                    "Then accepted": again,
                    "Of those, wrong": m["wrong_after_re_examination"],
                }
            )
    return pd.DataFrame(rows)


def drift_table(config: Config) -> pd.DataFrame:
    monitoring = load_json(config.path("monitoring", "summary.json"))
    site_d = load_json(config.path("evaluation", "final.json"))["site_D_drift"]
    change = monitoring["camera_change"]
    rows = [(f"Site {s}, unchanged", v["severity"], v["share"])
            for s, v in monitoring["normal"].items()]
    rows.append((f"Site {monitoring['shifted_site']}, simulated camera change",
                 change["severity"], change["share"]))
    rows.append(("Site D, first look", site_d["severity"], site_d["drifted_share"]))
    return pd.DataFrame(
        [{"Images": a, "Drift": b, "Measurements that moved": percent(c)} for a, b, c in rows]
    )


LIMIT_ARMS = {
    "confidence_only": "Confidence only", "no_loop": "All checks, no loop", "loop": "Agentic loop",
}


def limit_name(row: dict) -> str:
    return f"{row['limit']:.0%}" + (" (main)" if row["main"] else "")


def limit_result(row: dict, test_set: str, arm: str) -> dict:
    source = row["confidence_only"][test_set] if arm == "confidence_only" else None
    return source or row["loop"][test_set][arm]


def limits_table(config: Config) -> pd.DataFrame:
    rows = []
    for row in load_json(config.path("evaluation", "limits.json"))["limits"]:
        for key, label in TEST_SETS.items():
            for arm, name in LIMIT_ARMS.items():
                m = limit_result(row, key, arm)
                rows.append(
                    {
                        "Error limit": limit_name(row), "Tested on": label, "Way of working": name,
                        "Limit reachable on validation":
                            "Yes" if row["loop_met" if arm == "loop" else "policy_met"] else "No",
                        "Handled by AI": percent(m["coverage"]),
                        "Error if used": percent(m["selective_risk"]),
                        "Accepted": m["accepted"],
                        "Referable cases missed": m["missed_referable"],
                    }
                )
    return pd.DataFrame(rows)


def limits_shift_table(config: Config) -> pd.DataFrame:
    names = {"normal": "Before the camera change", "changed": "After the camera change"}
    rows = []
    for row in load_json(config.path("evaluation", "limits.json"))["limits"]:
        for phase, label in names.items():
            for m in (r for r in row["ablation"]["phases"] if r["phase"] == phase):
                rows.append(
                    {
                        "Error limit": limit_name(row), "Images": label,
                        "Way of working": ARMS[m["arm"]], "Handled by AI": percent(m["coverage"]),
                        "Error if used": percent(m["error_if_used"]),
                        "Wrong AI answers per 100 images": f"{m['wrong_per_100']:.1f}",
                    }
                )
    return pd.DataFrame(rows)


CAPTIONS = {
    "table1_data": (data_table, "Images per site and grade"),
    "table2_grading": (grading_table, "Central and federated grading results"),
    "table3_calibration": (calibration_table, "Calibration before and after temperature scaling"),
    "table4_abstention": (abstention_table, "Effect of abstention"),
    "table5_orchestrator": (ablation_table, "Handling a simulated camera change"),
    "table6_drift": (drift_table, "Drift monitoring"),
    "table7_agentic_loop": (loop_table, "Effect of the agentic loop and of each tool"),
    "table8_error_limits": (limits_table, "The same system with other error limits"),
    "table9_limits_camera_change": (
        limits_shift_table, "Handling a simulated camera change with other error limits",
    ),
}


def _latex(table: pd.DataFrame, caption: str, name: str) -> str:
    def clean(value) -> str:
        return str(value).replace("%", r"\%")

    lines = [
        r"\begin{table}[ht]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
        rf"\begin{{tabular}}{{{'l' * len(table.columns)}}}", r"\hline",
        " & ".join(map(clean, table.columns)) + r" \\", r"\hline",
        *(" & ".join(map(clean, row)) + r" \\" for row in table.itertuples(index=False)),
        r"\hline", r"\end{tabular}", r"\end{table}", "",
    ]
    return "\n".join(lines)


def save_tables(config: Config, folder: Path) -> dict[str, pd.DataFrame]:
    """Write every table as .csv and .tex and return them by name."""
    folder.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, (make, caption) in CAPTIONS.items():
        tables[name] = make(config)
        tables[name].to_csv(folder / f"{name}.csv", index=False)
        (folder / f"{name}.tex").write_text(
            _latex(tables[name], caption, name), encoding="utf-8"
        )
    return tables
