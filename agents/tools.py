"""The tools the case agent can use on a picture, and what each one returns."""

from contextlib import contextmanager
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from common.config import Config
from models.efficientnet import load_model
from models.inference import run_images
from models.transforms import to_model_input
from preprocessing.image_quality import measure
from preprocessing.site_data import SiteData
from reliability.policy import PolicyStore
from reliability.uncertainty import NoveltyDetector

VIEWS = 8


def enhance(image: np.ndarray, typical: dict[str, float]) -> np.ndarray:
    """Bring colours and sharpness back to what the model saw during calibration.

    typical holds the median red, green, blue and sharpness of the reference images.
    """
    now = measure(image)
    retina = image.max(axis=2) > 10
    gains = [
        np.clip(typical[c] / max(now[c], 1.0), 0.4, 2.5) for c in ("red", "green", "blue")
    ]
    result = np.clip(image.astype(np.float32) * np.array(gains, dtype=np.float32), 0, 255)
    if now["sharpness"] < 0.5 * typical["sharpness"]:
        soft = cv2.GaussianBlur(result, (0, 0), image.shape[0] / 128)
        result = np.clip(result + 0.8 * (result - soft), 0, 255)
    result[~retina] = image[~retina]
    return result.astype(np.uint8)


@torch.inference_mode()
def look_again(model: nn.Module, images: np.ndarray, image_size: int) -> np.ndarray:
    """Grade the same pictures from 8 angles (4 turns, each also mirrored): n x 8 x 5."""
    device = next(model.parameters()).device
    results = []
    for number in range(VIEWS):
        turned = np.rot90(images, number % 4, axes=(1, 2))
        if number >= 4:
            turned = turned[:, :, ::-1]
        inputs = to_model_input(turned, image_size, device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            results.append(model(inputs).float().cpu().numpy())
    return np.stack(results, axis=1).astype(np.float64)


@torch.inference_mode()
def heatmap(model: nn.Module, image: np.ndarray, image_size: int, grade: int) -> np.ndarray:
    """Where the model looked for this grade, drawn over the picture (a class activation map).

    It is a rough hint. It does not mark lesions.
    """
    device = next(model.parameters()).device
    maps = model.features(to_model_input(image[None], image_size, device))[0]
    weights = model.classifier[1].weight[grade]
    activation = torch.relu((weights[:, None, None] * maps).sum(0)).cpu().numpy()
    activation = activation / max(float(activation.max()), 1e-6)
    size = image.shape[0]
    activation = cv2.resize(activation.astype(np.float32), (size, size))
    colours = cv2.applyColorMap((activation * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    strength = 0.6 * activation[..., None]
    mixed = image * (1 - strength) + colours[:, :, ::-1] * strength
    mixed[image.max(axis=2) <= 10] = 0
    return mixed.astype(np.uint8)


@dataclass
class Look:
    """Everything known about one version of one picture. Costly parts are computed on demand."""

    logits: np.ndarray
    disagreement: float
    novelty: float
    measurements: dict
    _views: object = field(repr=False, default=None)
    _peer: object = field(repr=False, default=None)

    @property
    def view_logits(self) -> np.ndarray:
        return self._views() if callable(self._views) else self._views

    @property
    def peer_logits(self) -> np.ndarray:
        return self._peer() if callable(self._peer) else self._peer


_remembered: dict | None = None


@contextmanager
def remember_looks():
    """Keep what look_at_all finds, for experiments that reuse one model on the same pictures."""
    global _remembered
    _remembered = {}
    try:
        yield
    finally:
        _remembered = None


class Toolbox:
    """The main model, a second federated model for second opinions, and the detector."""

    def __init__(
        self, model: nn.Module, peer: nn.Module | None, detector: NoveltyDetector,
        typical: dict[str, float], image_size: int, samples: int,
    ):
        self.model, self.peer, self.detector = model, peer, detector
        self.typical, self.image_size, self.samples = typical, image_size, samples

    @classmethod
    def load(cls, config: Config, store: PolicyStore) -> "Toolbox":
        model, details = load_model(config.path("final_model.pt"))
        peer_file = config.path("peer_model.pt")
        peer = load_model(peer_file)[0] if peer_file.exists() else None
        reference = store.reference_table(1)
        typical = {c: float(reference[c].median()) for c in ("red", "green", "blue", "sharpness")}
        detector = NoveltyDetector.load(config.path("reliability", "novelty.npz"))
        return cls(model, peer, detector, typical, details["image_size"], config.mc_samples)

    def look(self, image: np.ndarray) -> Look:
        """Examine one picture now. The extra checks only run if the agent asks for them."""
        first = run_images(self.model, image[None], self.image_size, self.samples)
        return Look(
            first.logits[0], float(first.disagreement[0]),
            float(self.detector.score(first.features)[0]), measure(image),
            lambda: look_again(self.model, image[None], self.image_size)[0],
            lambda: self._ask_peer(image[None])[0],
        )

    def _ask_peer(self, images: np.ndarray) -> np.ndarray:
        return run_images(self.peer, images, self.image_size, 1).logits

    def look_at_all(self, data: SiteData) -> tuple[list[Look], list[Look]]:
        """Every check on every picture, before and after enhancement, for the experiments."""
        key = None
        if _remembered is not None:
            # The table holds the image names and measurements, so changed copies differ.
            key = pd.util.hash_pandas_object(data.table, index=False).to_numpy().tobytes()
            if key in _remembered:
                return _remembered[key]
        before, after = [], []
        for start in range(0, len(data), 64):
            images = data.batch(np.arange(start, min(start + 64, len(data))))
            before += self._look_at_batch(images)
            after += self._look_at_batch(np.stack([enhance(i, self.typical) for i in images]))
        if key is not None:
            _remembered[key] = before, after
        return before, after

    def _look_at_batch(self, images: np.ndarray) -> list[Look]:
        first = run_images(self.model, images, self.image_size, self.samples)
        novelty = self.detector.score(first.features)
        views, peer = look_again(self.model, images, self.image_size), self._ask_peer(images)
        return [
            Look(first.logits[i], float(first.disagreement[i]), float(novelty[i]),
                 measure(image), views[i], peer[i])
            for i, image in enumerate(images)
        ]
