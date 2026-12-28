"""Run a trained model and collect everything the reliability layer needs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from models.efficientnet import features_of
from models.transforms import to_model_input
from preprocessing.site_data import SiteData
from reliability.uncertainty import dropout_disagreement


@dataclass
class Outputs:
    """Raw results for n images."""

    logits: np.ndarray  # n x 5, before calibration
    disagreement: np.ndarray  # n, how much the dropout samples disagree
    features: np.ndarray  # n x 1280
    table: pd.DataFrame | None = None  # manifest rows, when they came from a site

    @property
    def labels(self) -> np.ndarray:
        return self.table["grade"].to_numpy(np.int64)

    def subset(self, keep: np.ndarray) -> "Outputs":
        table = None if self.table is None else self.table[keep].reset_index(drop=True)
        return Outputs(self.logits[keep], self.disagreement[keep], self.features[keep], table)


def join(parts: list[Outputs]) -> Outputs:
    return Outputs(
        np.concatenate([p.logits for p in parts]),
        np.concatenate([p.disagreement for p in parts]),
        np.concatenate([p.features for p in parts]),
        pd.concat([p.table for p in parts], ignore_index=True),
    )


@torch.inference_mode()
def run_images(
    model: nn.Module, images: np.ndarray, image_size: int, samples: int = 20
) -> Outputs:
    """Run the model on standardized uint8 images (N x H x W x 3)."""
    device = next(model.parameters()).device
    inputs = to_model_input(images, image_size, device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        features = features_of(model, inputs)
    features = features.float()
    head = model.classifier[1]
    return Outputs(
        logits=head(features).cpu().numpy().astype(np.float64),
        disagreement=dropout_disagreement(features, head, model.classifier[0].p, samples),
        features=features.cpu().numpy(),
    )


def run_site(model: nn.Module, data: SiteData, image_size: int, samples: int = 20) -> Outputs:
    """Run the model on one split of one site."""
    parts = []
    for start in range(0, len(data), 64):
        positions = np.arange(start, min(start + 64, len(data)))
        part = run_images(model, data.batch(positions), image_size, samples)
        part.table = data.table.iloc[positions]
        parts.append(part)
    return join(parts)
