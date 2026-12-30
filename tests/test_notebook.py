"""Runs notebooks/run_all.ipynb from top to bottom on generated images: pytest -m slow"""

import json
import os

import nbformat
import pytest
from nbclient import NotebookClient

from common.config import REPO_ROOT
from scripts.make_standin_data import make


@pytest.mark.slow
def test_run_all_twice(tmp_path, monkeypatch):
    make(tmp_path / "raw", patients=450, held_out=120, size=160)
    out = tmp_path / "out"
    for name, value in {
        "FRR_PROFILE": "smoke", "FRR_CODE_DIR": REPO_ROOT, "FRR_DATA_DIR": tmp_path / "data",
        "FRR_RAW_DIR": tmp_path / "raw", "FRR_OUTPUT_DIR": out,
    }.items():
        monkeypatch.setitem(os.environ, name, str(value))

    def run_all() -> str:
        notebook = nbformat.read(REPO_ROOT / "notebooks" / "run_all.ipynb", as_version=4)
        NotebookClient(notebook, timeout=900, kernel_name="python3").execute()
        return "".join(
            output.get("text", "") for cell in notebook.cells for output in cell.get("outputs", [])
        )

    run_all()
    for name in ("report.html", "dashboard_bundle.zip", "mlflow.db", "final_model.pt",
                 "paper/figure7_orchestrator.pdf", "paper/table5_orchestrator.tex",
                 "paper/figure8_agentic_loop.pdf", "paper/figure9_error_limits.pdf",
                 "paper/table9_limits_camera_change.csv", "evaluation/limits.json",
                 "peer_model.pt", "examined.html"):
        assert (out / name).stat().st_size > 0
    history = json.loads((out / "fedprox" / "history.json").read_text())
    assert [row["round"] for row in history] == [1, 2]
    assert run_all().count("already finished, skipping") == 9
