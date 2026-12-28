"""Simple image measurements used for quality checks and for drift monitoring."""

import cv2
import numpy as np

IMAGE_FEATURES = ["brightness", "contrast", "sharpness", "red", "green", "blue", "coverage"]


def measure(image: np.ndarray) -> dict[str, float]:
    """Measure a standardized RGB image. Colours are averaged over the retina only."""
    retina = image.max(axis=2) > 10
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if not retina.any():
        return dict.fromkeys(IMAGE_FEATURES, 0.0)
    pixels = image[retina].astype(np.float32)
    # Shrink the mask so the sharp retina edge does not count as detail.
    inner = cv2.erode(retina.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    return {
        "brightness": float(gray[retina].mean()),
        "contrast": float(gray[retina].std()),
        "sharpness": float(laplacian[inner].var()) if inner.any() else 0.0,
        "red": float(pixels[:, 0].mean()),
        "green": float(pixels[:, 1].mean()),
        "blue": float(pixels[:, 2].mean()),
        "coverage": float(retina.mean()),
    }
