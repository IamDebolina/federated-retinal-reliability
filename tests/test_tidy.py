"""Tidying may only remove what a finished run no longer needs."""

import tidy
from common.config import Config
from pipeline import training_is_damaged
from tests.test_restart import save_training

KEPT = ("prepared_images.tar", "final_model.pt", "evaluation/limits.json", "notes from me.docx")


def finished_run(folder, rounds=3):
    config = Config(output_dir=folder, rounds=rounds)
    training = save_training(config, rounds)
    for name in ("baseline", "fedprox"):
        for file in training.iterdir():
            config.path(name, file.name).write_bytes(file.read_bytes())
    for name in (*KEPT, "report.html", "evaluation/final.json", "mlflow.db", "paper/table1.csv"):
        config.path(name).write_text("x")
    for name in ("baseline", "fedavg", "fedprox", "evaluate", "report"):
        config.path("done", name).write_text("1")
    return config


def files_in(folder):
    return {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}


def test_only_unneeded_files_of_a_finished_run_go(tmp_path):
    config = finished_run(tmp_path / "quick")
    finished_run(tmp_path / "full").path("done", "report").unlink()
    before, unfinished = files_in(tmp_path / "quick"), files_in(tmp_path / "full")
    files = tidy.show(tmp_path)
    assert files_in(tmp_path / "quick") == before  # showing removes nothing
    tidy.collect_results(tmp_path)
    tidy.remove(files)
    gone = {"baseline/last.pt", "fedavg/last.pt", "fedprox/last.pt", "mlflow.db"}
    assert before - files_in(tmp_path / "quick") == gone
    assert files_in(tmp_path / "full") == unfinished
    assert (tmp_path / "Results (quick)" / "figures and tables" / "table1.csv").exists()
    assert not (tmp_path / "Results (full)").exists()
    # The finished training still counts, so a rerun does not train again.
    assert not training_is_damaged(config, "fedavg", finished=True)
    (config.output_dir / "fedavg" / "best.pt").unlink()
    assert training_is_damaged(config, "fedavg", finished=True)
