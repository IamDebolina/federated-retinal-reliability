"""Run settings. Values come from configs/<profile>.yaml, then environment variables."""

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
NUM_CLASSES = len(CLASS_NAMES)
TRAIN_SITES = ["A", "B", "C"]
HELD_OUT_SITE = "D"
SHIFTED_SITE = "B"  # the site whose camera change is simulated
DISCLAIMER = "Research prediction, not a diagnosis."

# Share of the patients of each grade that goes to Sites A, B and C. The rows differ on
# purpose, so the three simulated hospitals see different class mixes (non-IID data).
DEFAULT_SITE_MIX = {
    0: [0.45, 0.30, 0.25],
    1: [0.30, 0.40, 0.30],
    2: [0.25, 0.30, 0.45],
    3: [0.20, 0.35, 0.45],
    4: [0.25, 0.25, 0.50],
}

# What each split is for:
#   train   model training
#   val     choosing the best round and choosing between FedAvg and FedProx
#   calib   fitting the temperature and the unfamiliar-image detector
#   policy  choosing the abstention threshold
#   stream  labelled "after deployment" data for the drift and recalibration loop
#   test    final internal test
DEFAULT_SPLITS = {
    "train": 0.50, "val": 0.10, "calib": 0.10, "policy": 0.08, "stream": 0.15, "test": 0.07,
}


@dataclass
class Config:
    profile: str = "quick"
    seed: int = 42

    # Data
    eyepacs_images: int | None = 10000
    max_grade0_share: float | None = 0.5
    site_d_images: int | None = 1500
    stored_size: int = 256
    site_mix: dict = field(default_factory=lambda: dict(DEFAULT_SITE_MIX))
    splits: dict = field(default_factory=lambda: dict(DEFAULT_SPLITS))

    # Model and training
    image_size: int = 224
    batch_size: int = 64
    pretrained: bool = True
    lr: float = 3e-4
    weight_decay: float = 1e-4
    class_weight_power: float = 0.5
    baseline_epochs: int = 8
    rounds: int = 10
    local_epochs: int = 1
    proximal_mu: float = 0.01

    # Reliability
    mc_samples: int = 20
    target_risk: float = 0.15  # the main limit
    other_limits: tuple = (0.10, 0.20, 0.25, 0.30)  # also reported, see experiments/limits.py
    min_accepted: int = 50
    limit_quantile: float = 0.99
    min_batch_for_drift: int = 50

    # Paths (set from the environment, see load_config)
    data_dir: Path = REPO_ROOT / "datasets"
    raw_dir: Path = REPO_ROOT / "raw"
    output_dir: Path = REPO_ROOT / "outputs"

    def path(self, *parts: str) -> Path:
        """A path inside the output folder, with its parent folder created."""
        target = self.output_dir.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target


def load_config(profile: str | None = None) -> Config:
    """Read a profile. FRR_PROFILE, FRR_DATA_DIR, FRR_RAW_DIR and FRR_OUTPUT_DIR override."""
    profile = profile or os.environ.get("FRR_PROFILE", "quick")
    values = yaml.safe_load((REPO_ROOT / "configs" / f"{profile}.yaml").read_text("utf-8")) or {}
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown settings in configs/{profile}.yaml: {sorted(unknown)}")
    config = Config(**values)
    for name, variable in (
        ("data_dir", "FRR_DATA_DIR"), ("raw_dir", "FRR_RAW_DIR"), ("output_dir", "FRR_OUTPUT_DIR"),
    ):
        if os.environ.get(variable):
            setattr(config, name, Path(os.environ[variable]).expanduser().resolve())
    if abs(sum(config.splits.values()) - 1) > 1e-6:
        raise ValueError("The split shares must add up to 1")
    return config
