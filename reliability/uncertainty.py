"""Two uncertainty signals beyond confidence: model disagreement and unfamiliar images."""

import numpy as np
import torch
from torch import nn


def dropout_disagreement(
    features: torch.Tensor, head: nn.Linear, rate: float, samples: int, seed: int = 0
) -> np.ndarray:
    """Monte Carlo dropout on the final layer, summarized as mutual information.

    It is near zero when every dropout sample gives the same answer. The masks are fixed by
    the seed, so an image gets the same score alone or in a batch.
    """
    generator = torch.Generator().manual_seed(seed)
    masks = (torch.rand(samples, features.shape[1], generator=generator) >= rate).float()
    masks = (masks / (1 - rate)).to(features.device)
    mean, entropy = 0.0, 0.0
    for mask in masks:
        probabilities = torch.softmax(head(features * mask), dim=1)
        mean = mean + probabilities / samples
        entropy = entropy + _entropy(probabilities) / samples
    return (_entropy(mean) - entropy).clamp(min=0).double().cpu().numpy()


def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities * torch.log(probabilities + 1e-12)).sum(dim=1)


def entropy(probabilities: np.ndarray) -> np.ndarray:
    return -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1)


class NoveltyDetector:
    """Scores how far an image's features lie from the images the model was calibrated on."""

    def __init__(self, mean, components, scales, residual):
        self.mean, self.components = mean, components
        self.scales, self.residual = scales, float(residual)

    @classmethod
    def fit(cls, features: np.ndarray, components: int = 32) -> "NoveltyDetector":
        mean = features.mean(axis=0)
        centred = features - mean
        components = min(components, len(features) // 4)
        _, singular, directions = np.linalg.svd(centred, full_matrices=False)
        directions = directions[:components]
        scales = singular[:components] / np.sqrt(len(features) - 1)
        left_over = centred - centred @ directions.T @ directions
        return cls(mean, directions, scales, np.square(left_over).sum(axis=1).mean())

    def score(self, features: np.ndarray) -> np.ndarray:
        """About 2 for a typical image. Larger means less familiar."""
        centred = features - self.mean
        projected = centred @ self.components.T
        inside = np.square(projected / self.scales).mean(axis=1)
        left_over = centred - projected @ self.components
        return inside + np.square(left_over).sum(axis=1) / self.residual

    def save(self, path) -> None:
        np.savez(
            path, mean=self.mean, components=self.components,
            scales=self.scales, residual=self.residual,
        )

    @classmethod
    def load(cls, path) -> "NoveltyDetector":
        with np.load(path) as saved:
            return cls(**{name: saved[name] for name in saved.files})
