"""Optional Evidently report: an interactive page that backs up the built-in drift check."""

import os
from pathlib import Path

import pandas as pd

from monitoring.drift_detection import FEATURES


def write_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, path: Path) -> bool:
    """Write the page and return True. Without Evidently, print why and return False."""
    os.environ.setdefault("DO_NOT_TRACK", "1")
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset
    except ImportError as error:
        print(f"Evidently is not available ({error}); the built-in drift check is unaffected")
        return False
    definition = DataDefinition(numerical_columns=FEATURES)
    old = Dataset.from_pandas(reference[FEATURES].reset_index(drop=True), definition)
    new = Dataset.from_pandas(current[FEATURES].reset_index(drop=True), definition)
    path.parent.mkdir(parents=True, exist_ok=True)
    Report([DataDriftPreset()]).run(new, old).save_html(str(path))
    return True
