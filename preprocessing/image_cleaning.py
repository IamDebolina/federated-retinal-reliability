"""Turn any retinal photo into the same kind of image: cropped, square, fixed size."""

from pathlib import Path

import cv2
import numpy as np


class ImageRejected(ValueError):
    """The file cannot be used as a retinal image."""


def decode(data: bytes) -> np.ndarray:
    """Decode image bytes to RGB."""
    image = None
    if data:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageRejected("The file is not a readable image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop_to_retina(image: np.ndarray, threshold: int = 10) -> np.ndarray:
    """Remove the black border around the retina."""
    mask = image.max(axis=2) > threshold
    rows = np.flatnonzero(mask.mean(axis=1) > 0.02)
    columns = np.flatnonzero(mask.mean(axis=0) > 0.02)
    if len(rows) < 32 or len(columns) < 32:
        raise ImageRejected("The image is almost completely black")
    return image[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]


def standardize(image: np.ndarray, size: int) -> np.ndarray:
    """Crop, pad to a square and resize to size x size (RGB, uint8)."""
    image = crop_to_retina(image)
    height, width = image.shape[:2]
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    image = cv2.copyMakeBorder(
        image, top, side - height - top, left, side - width - left, cv2.BORDER_CONSTANT
    )
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interpolation)


def standardize_file(path: Path, size: int) -> np.ndarray:
    return standardize(decode(Path(path).read_bytes()), size)
