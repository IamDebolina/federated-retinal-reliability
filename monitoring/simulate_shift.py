"""Imitate a site that changes its camera: darker, blurrier and with a colour cast."""

import cv2
import numpy as np

from preprocessing.image_quality import measure
from preprocessing.site_data import SiteData


def camera_change(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = image.shape[0]
    changed = cv2.GaussianBlur(image, (0, 0), size / 250).astype(np.float32)
    changed *= np.array([0.90, 0.72, 0.60], dtype=np.float32) * rng.uniform(0.85, 1.05)
    changed += rng.normal(0, 3, image.shape)
    changed[image.max(axis=2) <= 10] = 0
    return changed.clip(0, 255).astype(np.uint8)


def shift_site(data: SiteData, seed: int) -> SiteData:
    """A changed copy of a split, with its image measurements taken again."""
    rng = np.random.default_rng(seed)
    images = np.stack([camera_change(image, rng) for image in data.batch(np.arange(len(data)))])
    table = data.table.copy()
    for name, values in measure_all(images).items():
        table[name] = values
    table["row"] = np.arange(len(table))
    return SiteData(images, table)


def measure_all(images: np.ndarray) -> dict[str, list[float]]:
    rows = [measure(image) for image in images]
    return {name: [row[name] for row in rows] for name in rows[0]}
