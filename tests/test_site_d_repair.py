import pandas as pd
import pytest

import pipeline
from common.config import Config
from common.io import load_json, save_json
from preprocessing import dataset_split
from scripts.make_standin_data import make


def test_placeholder_labels_are_ignored(tmp_path):
    make(tmp_path, patients=5, held_out=20, size=100)
    table = dataset_split.read_aptos(tmp_path / "aptos")
    assert len(table) == 20 and table["grade"].nunique() > 1
    (tmp_path / "aptos" / "train.csv").unlink()
    with pytest.raises(FileNotFoundError, match="label file"):
        dataset_split.read_aptos(tmp_path / "aptos")


def test_only_a_bad_site_d_is_made_again(tmp_path):
    make(tmp_path / "raw", patients=100, held_out=30, size=100)
    config = Config(
        eyepacs_images=None, max_grade0_share=None, site_d_images=None, stored_size=64,
        data_dir=tmp_path / "data", raw_dir=tmp_path / "raw", output_dir=tmp_path / "out",
    )
    pipeline.prepare(config)
    good = load_json(config.data_dir / "summary.json")

    # Recreate what the first version left behind, in the working folder and in the archive.
    manifest = config.data_dir / "site_D" / "manifest.csv"
    pd.read_csv(manifest).assign(grade=0).to_csv(manifest, index=False)
    bad = load_json(config.data_dir / "summary.json")
    bad["sites"]["D"]["grades"] = [30, 0, 0, 0, 0]
    save_json(config.data_dir / "summary.json", bad)
    archive = config.path("prepared_images.tar")
    dataset_split.pack(config, archive)
    for stage in ("fedavg", "evaluate", "report"):
        config.path("done", stage).write_text("2")
    kept = config.data_dir / "site_A" / "manifest.csv"
    before = kept.stat().st_mtime_ns
    with pytest.raises(ValueError, match="Site D has only one grade"):
        dataset_split.check_grades(bad)

    pipeline.prepare(config)
    assert load_json(config.data_dir / "summary.json") == good
    assert dataset_split.packed_summary(archive) == good
    assert pd.read_csv(manifest)["grade"].nunique() > 1
    assert kept.stat().st_mtime_ns == before
    assert config.path("done", "fedavg").exists()
    assert not config.path("done", "evaluate").exists()
    assert not config.path("done", "report").exists()
