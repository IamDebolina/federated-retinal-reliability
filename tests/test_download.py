import kagglehub
import pytest
from kagglehub.config import is_colab_cache_disabled

from common.config import Config
from preprocessing import download


def test_downloads_go_to_our_folder_and_happen_once(tmp_path, monkeypatch):
    calls = []

    def fake(handle, output_dir, force_download):
        calls.append(handle)
        (tmp_path / "raw/eyepacs/trainLabels.csv").write_text("image,level\n")

    monkeypatch.setattr(kagglehub, "dataset_download", fake)
    monkeypatch.setattr(download, "MIN_FREE_GB", 0)
    config = Config(raw_dir=tmp_path / "raw")
    for _ in range(2):
        assert (download.download_eyepacs(config) / "trainLabels.csv").exists()
    assert calls == [download.EYEPACS_DATASET]
    assert is_colab_cache_disabled()


def test_a_refused_download_says_what_to_do(tmp_path, monkeypatch):
    def refuse(*_, **__):
        raise PermissionError("403")

    monkeypatch.setattr(kagglehub, "competition_download", refuse)
    monkeypatch.setattr(download, "MIN_FREE_GB", 0)
    config = Config(raw_dir=tmp_path / "raw")
    with pytest.raises(SystemExit, match="accept the rules"):
        download.download_aptos(config)
    assert not (tmp_path / "raw/aptos/.complete").exists()
