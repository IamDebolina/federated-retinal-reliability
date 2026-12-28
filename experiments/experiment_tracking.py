"""Copy the finished runs into MLflow so they can be compared side by side."""

import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from common.config import Config
from common.io import load_json


def log_to_mlflow(config: Config) -> Path | None:
    """Write mlflow.db in the output folder. Returns None when MLflow is not installed."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed, so experiment tracking is skipped")
        return None
    final = load_json(config.path("evaluation", "final.json"))
    target = config.path("mlflow.db")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        # SQLite does not work reliably on a mounted Google Drive, so write locally and copy.
        database = Path(folder) / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{database}")
        experiment = mlflow.create_experiment("federated-retinal-reliability")
        settings = {k: v for k, v in asdict(config).items() if not k.endswith("_dir")}
        for name in ("baseline", "fedavg", "fedprox"):
            with mlflow.start_run(experiment_id=experiment, run_name=name):
                mlflow.log_params(settings)
                for row in load_json(config.path(name, "history.json")):
                    step = row.get("round", row.get("epoch"))
                    keys = ("qwk", "macro_f1", "accuracy")
                    mlflow.log_metrics({f"val_{k}": row[k] for k in keys}, step=step)
                for set_name, metrics in final["models"][name].items():
                    keys = ("qwk", "macro_f1", "accuracy")
                    mlflow.log_metrics({f"{set_name}_{k}": metrics[k] for k in keys})
        shutil.copyfile(database, target)
    return target
