"""Draw fake retinal photos in the layout of the Kaggle downloads, to test the code.

They are not medical images. More bright spots simply means a higher grade.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def draw(grade: int, rng: np.random.Generator, size: int, tint=(60, 95, 190)) -> np.ndarray:
    """A BGR picture: dark background, coloured disc, vessels and grade-dependent spots."""
    height, width = size, int(size * 1.3)
    image = np.zeros((height, width, 3), np.uint8)
    centre, radius = (width // 2, height // 2), int(size * 0.46)
    colour = tuple(int(np.clip(c * rng.uniform(0.85, 1.15), 0, 255)) for c in tint)
    cv2.circle(image, centre, radius, colour, -1)
    disc = (centre[0] + int(radius * 0.5) * rng.choice([-1, 1]), centre[1])
    for _ in range(9):
        end = rng.normal(centre, radius * 0.6, 2).astype(int)
        cv2.line(image, disc, tuple(map(int, end)), (30, 40, 120), max(1, size // 100))
    cv2.circle(image, disc, radius // 7, (150, 210, 250), -1)
    for _ in range(grade * 9 + rng.integers(0, 3)):
        angle, distance = rng.uniform(0, 2 * np.pi), radius * np.sqrt(rng.uniform(0, 0.8))
        offset = distance * np.array([np.cos(angle), np.sin(angle)])
        spot = tuple(int(c + o) for c, o in zip(centre, offset))
        cv2.circle(image, spot, max(2, size // 40), (120, 240, 250), -1)
    noise = rng.normal(0, 4, image.shape)
    noisy = np.clip(image + noise * (image.max(axis=2, keepdims=True) > 10), 0, 255)
    return noisy.astype(np.uint8)


def make(folder: Path, patients: int, held_out: int, size: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    eyepacs = folder / "eyepacs" / "resized_train" / "resized_train"
    aptos = folder / "aptos" / "train_images"
    eyepacs.mkdir(parents=True, exist_ok=True)
    aptos.mkdir(parents=True, exist_ok=True)
    rows = []
    for patient in range(1, patients + 1):
        base = rng.choice(5, p=[0.4, 0.15, 0.2, 0.13, 0.12])
        for eye in ("left", "right"):
            grade = int(np.clip(base + rng.choice([-1, 0, 0, 0]), 0, 4))
            name = f"{patient}_{eye}"
            cv2.imwrite(str(eyepacs / f"{name}.jpeg"), draw(grade, rng, size))
            rows.append({"image": name, "level": grade})
    (eyepacs / "1_left.jpeg").write_bytes(b"this file is broken on purpose")
    pd.DataFrame(rows).to_csv(folder / "eyepacs" / "trainLabels.csv", index=False)
    rows = []
    for number in range(held_out):
        grade, name = int(rng.integers(0, 5)), f"standin{number:05d}"
        cv2.imwrite(str(aptos / f"{name}.png"), draw(grade, rng, size, (40, 110, 170)))
        rows.append({"id_code": name, "diagnosis": grade})
    pd.DataFrame(rows).to_csv(folder / "aptos" / "train.csv", index=False)
    # Like the real download: unlabelled test images with a placeholder grade of 0.
    unlabelled = folder / "aptos" / "test_images"
    unlabelled.mkdir(exist_ok=True)
    rows = []
    for number in range(10):
        name = f"unlabelled{number:03d}"
        cv2.imwrite(str(unlabelled / f"{name}.png"), draw(number % 5, rng, size))
        rows.append({"id_code": name, "diagnosis": 0})
    pd.DataFrame(rows).to_csv(folder / "aptos" / "sample_submission.csv", index=False)
    for dataset in ("eyepacs", "aptos"):
        (folder / dataset / ".complete").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--patients", type=int, default=450)
    parser.add_argument("--held-out", type=int, default=120)
    parser.add_argument("--size", type=int, default=160)
    options = parser.parse_args()
    make(options.folder, options.patients, options.held_out, options.size)
