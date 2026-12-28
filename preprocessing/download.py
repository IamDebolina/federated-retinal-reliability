"""Fetch the two Kaggle datasets with the token in the KAGGLE_API_TOKEN variable."""

import os
import shutil
from pathlib import Path

from common.config import Config

# EyePACS already shrunk to at most 1024 pixels (several GB, not the 80+ GB original).
EYEPACS_DATASET = "tanlikesmath/diabetic-retinopathy-resized"
APTOS_COMPETITION = "aptos2019-blindness-detection"
MIN_FREE_GB = 25

# Inside Colab, kagglehub otherwise ignores output_dir and mounts the files somewhere else.
os.environ["DISABLE_COLAB_CACHE"] = "1"


def _fetch(name: str, page: str, target: Path, download) -> Path:
    done = target / ".complete"
    if done.exists():
        print(f"{name}: already downloaded")
        return target
    target.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(target).free / 1e9
    if free < MIN_FREE_GB:
        raise SystemExit(f"{name} needs about {MIN_FREE_GB} GB of disk; only {free:.0f} GB is free")
    print(f"{name}: downloading 8 to 10 GB (this can take several minutes)")
    try:
        download(str(target))
    except Exception as error:
        raise SystemExit(
            f"\nKaggle refused or interrupted the {name} download:\n  {error}\n\n"
            "Check these three things, then run this cell again:\n"
            f"  1. Open {page} while signed in to Kaggle and accept the rules if asked.\n"
            "  2. The Colab secret is named exactly KAGGLE_API_TOKEN.\n"
            "  3. The 'Notebook access' switch next to that secret is on.\n"
        ) from error
    done.touch()
    return target


def download_eyepacs(config: Config) -> Path:
    import kagglehub

    return _fetch(
        "EyePACS (resized)",
        f"https://www.kaggle.com/datasets/{EYEPACS_DATASET}",
        config.raw_dir / "eyepacs",
        lambda folder: kagglehub.dataset_download(
            EYEPACS_DATASET, output_dir=folder, force_download=True
        ),
    )


def download_aptos(config: Config) -> Path:
    import kagglehub

    return _fetch(
        "APTOS 2019",
        f"https://www.kaggle.com/c/{APTOS_COMPETITION}/rules",
        config.raw_dir / "aptos",
        lambda folder: kagglehub.competition_download(
            APTOS_COMPETITION, output_dir=folder, force_download=True
        ),
    )
