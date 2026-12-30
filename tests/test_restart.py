"""What happens when Google Drive kept only part of an earlier run."""

import pytest
import torch

import pipeline
from common.config import Config
from common.io import save_json, save_torch
from preprocessing import dataset_split
from scripts.make_standin_data import make


@pytest.fixture
def config(tmp_path):
    return Config(
        eyepacs_images=None, max_grade0_share=None, site_d_images=None, stored_size=64,
        data_dir=tmp_path / "data", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out",
    )


@pytest.mark.parametrize("damage", ["cut in half", "images missing", "empty"])
def test_damaged_archive_is_made_again(config, damage):
    make(config.raw_dir, patients=60, held_out=30, size=100)
    pipeline.prepare(config)
    archive = config.path("prepared_images.tar")
    good = dataset_split.packed_summary(archive)
    if damage == "images missing":
        next((config.data_dir / "site_C" / "images").glob("*.jpg")).unlink()
        dataset_split.pack(config, archive)
    else:
        whole = archive.read_bytes()
        archive.write_bytes(whole[: len(whole) // 2] if damage == "cut in half" else b"")
    config.data_dir.rename(config.data_dir.with_name("old_runtime"))
    pipeline.prepare(config)
    assert dataset_split.packed_summary(archive) == good
    assert dataset_split._all_images_present(config)


def save_training(config, rounds):
    folder = config.path("fedavg", "x").parent
    save_torch(folder / "last.pt", {"state": {"w": torch.zeros(2)}, "round": rounds})
    save_torch(folder / "best.pt", {"state": {"w": torch.zeros(2)}})
    save_json(folder / "history.json", [{"round": n + 1} for n in range(rounds)])
    return folder


def test_training_files_are_checked(config):
    assert not pipeline.training_is_damaged(config, "fedavg", finished=False)
    assert pipeline.training_is_damaged(config, "fedavg", finished=True)
    folder = save_training(config, 3)
    assert not pipeline.training_is_damaged(config, "fedavg", finished=True)
    save_json(folder / "history.json", [{"round": 1}])
    assert pipeline.training_is_damaged(config, "fedavg", finished=False)
    for name in ("last.pt", "best.pt"):
        folder = save_training(config, 3)
        whole = (folder / name).read_bytes()
        (folder / name).write_bytes(whole[: len(whole) // 2])
        assert pipeline.training_is_damaged(config, "fedavg", finished=True)


def test_a_later_step_first_finishes_what_it_needs(config, monkeypatch):
    """A new Colab machine: only the reliability cell is run and FedProx was cut off."""
    save_training(config, 3)
    for stage in ("prepare", "baseline", "fedavg"):
        config.path("done", stage).write_text("1")
    ran = []

    def fake(stage):
        def run(c):
            ran.append(stage)
            if stage == "prepare":
                save_json(c.data_dir / "summary.json", {})
        return run

    for stage in ("prepare", "baseline", "fedavg", "fedprox", "reliability"):
        monkeypatch.setitem(pipeline.STAGES, stage, fake(stage))
    pipeline.run_stage(config, "reliability")
    assert ran == ["prepare", "fedprox", "reliability"]


def test_results_made_from_an_old_model_are_forgotten(config, monkeypatch):
    save_training(config, 3)
    for stage in ("baseline", "fedavg", "fedprox", "reliability", "evaluate", "report"):
        config.path("done", stage).write_text(str(pipeline.VERSIONS.get(stage, 1)))
    assert pipeline.files_are_missing(config, "reliability")
    (config.output_dir / "fedavg" / "best.pt").unlink()
    ran = []
    monkeypatch.setitem(pipeline.STAGES, "fedavg", lambda c: ran.append("fedavg"))
    save_json(config.data_dir / "summary.json", {})
    pipeline.run_stage(config, "fedavg")
    left = sorted(path.name for path in (config.output_dir / "done").iterdir())
    assert ran == ["fedavg"] and left == ["baseline", "fedavg", "fedprox"]
