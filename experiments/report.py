"""Write report.html (one self-contained page) and the bundle for the laptop dashboard."""

import base64
import html
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common.config import DISCLAIMER, TRAIN_SITES, Config
from common.io import load_json
from experiments.plots import make_all
from experiments.tables import save_tables
from monitoring.simulate_shift import camera_change

STYLE = """
body{font:16px/1.55 system-ui,sans-serif;color:#191919;max-width:960px;
margin:40px auto;padding:0 20px}
h1{font-size:28px;margin-bottom:4px}h2{font-size:20px;margin-top:40px}
table{border-collapse:collapse;width:100%;margin:12px 0}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #e4e4e4;
font-variant-numeric:tabular-nums}
th{color:#666;font-weight:600;font-size:14px}img{max-width:100%}
.note{background:#fff6e0;border-radius:8px;padding:12px 16px}.muted{color:#666}
"""


def _table(table: pd.DataFrame) -> str:
    return table.to_html(index=False, border=0)


def write_report(config: Config) -> Path:
    """Save the paper figures and tables, and the page that shows them all."""
    final = load_json(config.path("evaluation", "final.json"))
    calibration = load_json(config.path("reliability", "calibration.json"))
    monitoring = load_json(config.path("monitoring", "summary.json"))
    paper = config.path("paper", "x").parent
    tables = save_tables(config, paper)
    figures = {
        name: base64.b64encode((paper / file).read_bytes()).decode()
        for name, file in make_all(config, paper).items()
    }

    def figure(name: str, text: str) -> str:
        return f'<img alt="{html.escape(text)}" src="data:image/png;base64,{figures[name]}">'

    notes = {
        "quick": "These scores come from a subset of the images, so they are preliminary. "
                 "Use the full profile for a paper.",
        "smoke": "This run used generated stand-in images. The scores mean nothing.",
    }
    note = f"<p class='note'>{notes[config.profile]}</p>" if config.profile in notes else ""
    threshold = calibration["threshold"]
    met = "meets" if threshold["target_met"] else "does NOT meet"
    refuse = "" if threshold["target_met"] else " The system therefore refers every image."
    settings = final["ablation"]["settings"]
    outcome = "No investigation was needed."
    if "investigation" in monitoring:
        text = monitoring["investigation"]["recommendation"]["text"]
        outcome = f"Outcome of the investigation: {text}."
    policy_note = (
        f"The recalibrated policy starts {settings['decision_delay'] + 1} batches after the alert, "
        "which imitates the time a person needs to approve it."
        if settings["recalibrated_policy"]
        else "No recalibrated policy passed validation, so the site stays on hold after an alert."
    )

    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width'>",
        f"<title>Federated retinal reliability report</title><style>{STYLE}</style>",
        "<h1>Federated retinal reliability report</h1>",
        f"<p class='muted'>Profile: {config.profile}. {DISCLAIMER}</p>{note}",
        "<p>Every figure and table below is also saved in the <b>paper</b> folder: figures as PNG "
        "and PDF, tables as CSV and LaTeX.</p>",
        "<h2>1. Data</h2><p>Sites A, B and C are simulated from EyePACS. Site D is APTOS 2019 and "
        "was not used for training or tuning.</p>",
        _table(tables["table1_data"]),
        "<h2>2. Central training compared with FedAvg and FedProx</h2>",
        _table(tables["table2_grading"]),
        figure("grading", "QWK of the three models"),
        figure("convergence", "Validation QWK and client drift by round"),
        figure("confusion", "Confusion matrices"),
        "<h2>3. Confidence before and after calibration</h2>",
        f"<p>Temperature: {calibration['temperature']:.2f}. Lower is better in this table. The "
        "diagrams use the policy split, not the test images.</p>",
        _table(tables["table3_calibration"]),
        figure("reliability_diagram", "Reliability diagrams"),
        "<h2>4. With and without abstention</h2>",
        f"<p>The confidence threshold is {threshold['threshold']:.1%}. On the policy split it "
        f"{met} the target of at most {config.target_risk:.0%} error among accepted "
        f"cases.{refuse}</p>",
        _table(tables["table4_abstention"]),
        figure("risk_coverage", "Risk-coverage curves"),
        "<h2>5. The agentic loop compared with one look</h2>",
        "<p>When a picture is unclear, the agent can enhance it, look from 8 angles and ask a "
        "second model, then decides again. Its limits were chosen on the policy split, never on "
        "these test images. Referred cases count as not handled by the AI.</p>",
        _table(tables["table7_agentic_loop"]),
        figure("agentic_loop", "Coverage and error with and without the loop"),
        "<h2>6. A camera change, handled in five ways</h2>",
        f"<p>The same images from Site {settings['site']} are handled in five ways. A simulated "
        f"camera change starts at batch {settings['change_at_batch']}. {policy_note} Fewer wrong "
        "AI answers can simply mean that more cases were referred, so always report both graphs "
        f"together. Values are averages of {settings['repeats']} streams drawn from the same "
        f"{settings['images_available']} test images; the spread does not include retraining.</p>",
        _table(tables["table5_orchestrator"]),
        figure("orchestrator", "Wrong AI answers and coverage per batch, five ways of working"),
        "<h2>7. The same system with other error limits</h2>",
        f"<p>{config.target_risk:.0%} is the main limit. The others were added after a first run "
        "on the quick profile, where no threshold met the main limit and every image was referred. "
        "The list was fixed before this comparison was run and every limit is shown. Thresholds "
        "come from validation images only. A limit that is not reachable there accepts "
        "nothing.</p>",
        _table(tables["table8_error_limits"]),
        figure("error_limits", "Coverage and error at each error limit"),
        "<h3>Camera change at each limit</h3>",
        _table(tables["table9_limits_camera_change"]),
        "<h2>8. Drift monitoring</h2>",
        _table(tables["table6_drift"]),
        f"<p>{html.escape(outcome)}</p>",
        "<p class='muted'>A measurement counts as moved when its PSI is above 0.25 and a "
        "Kolmogorov-Smirnov test gives p &lt; 0.001.</p>",
        figure("drift", "Drift per measurement"),
        "<h2>Limits to state in a paper</h2><ul>"
        "<li>The sites are simulated from public datasets. They are not real hospitals, and the "
        "camera change is simulated too.</li>"
        "<li>State that the other error limits were added after seeing a first quick run. Some "
        "test images of the full profile, including part of Site D, were also in that run.</li>"
        "<li>Each model was trained once. Repeating training with other seeds would show how much "
        "the differences vary.</li>"
        "<li>Federated training keeps images local, but model updates can still leak information. "
        "No secure aggregation or differential privacy is used.</li>"
        "<li>Calibration pools model outputs and labels from A, B and C on the server.</li>"
        "<li>In the quick profile, healthy cases are less common than in EyePACS, so confidence "
        "does not carry over to the natural class mix.</li></ul>",
    ]
    target = config.path("report.html")
    target.write_text("\n".join(parts), encoding="utf-8")
    return target


def save_samples(config: Config, per_site: int = 4) -> None:
    """Copy a few internal test images, plus versions with the simulated camera change."""
    folder = config.path("sample_images", "x").parent
    for site in TRAIN_SITES:
        table = pd.read_csv(config.data_dir / f"site_{site}" / "manifest.csv")
        chosen = table[table["split"] == "test"].drop_duplicates("grade").head(per_site)
        for row in chosen.itertuples():
            image = cv2.imread(str(config.data_dir / f"site_{site}" / row.path))
            name = f"site_{site}_true_grade_{row.grade}"
            cv2.imwrite(str(folder / f"{name}.jpg"), image)
            changed = camera_change(image[:, :, ::-1], np.random.default_rng(row.grade))
            cv2.imwrite(str(folder / f"{name}_changed_camera.jpg"), changed[:, :, ::-1])


def write_bundle(config: Config) -> Path:
    """Zip what the dashboard needs. Training checkpoints and datasets are left out."""
    target = config.path("dashboard_bundle.zip")
    keep = ("final_model.pt", "peer_model.pt", "report.html", "selection.json", "data_summary.json")
    folders = ("reliability", "monitoring", "evaluation", "paper", "sample_images")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(config.output_dir.rglob("*")):
            relative = path.relative_to(config.output_dir)
            wanted = str(relative) in keep or relative.parts[0] in folders
            history = relative.name == "history.json"
            if path.is_file() and (wanted or history):
                bundle.write(path, relative)
    return target
