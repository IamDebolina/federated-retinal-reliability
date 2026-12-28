"""Read one site's prepared images. A federated client only ever opens its own site."""

import numpy as np
import pandas as pd

from common.config import HELD_OUT_SITE, Config
from preprocessing.image_cleaning import decode


class SiteData:
    """The images, labels and measurements of one split of one site."""

    def __init__(self, images: np.ndarray, table: pd.DataFrame):
        self.images = images  # memory-mapped, uint8, N x H x W x 3
        self.table = table  # its "row" column points into images

    @property
    def labels(self) -> np.ndarray:
        return self.table["grade"].to_numpy(np.int64)

    def __len__(self) -> int:
        return len(self.table)

    def batch(self, positions: np.ndarray) -> np.ndarray:
        return self.images[self.table["row"].to_numpy()[positions]]


def _image_cache(folder, table: pd.DataFrame, size: int) -> np.ndarray:
    """Decode the JPEGs once into a file that every process can share."""
    path = folder / f"images_{size}_{len(table)}.npy"
    if not path.exists():
        temporary = path.with_name(path.name + ".tmp")
        shape = (len(table), size, size, 3)
        store = np.lib.format.open_memmap(temporary, "w+", np.uint8, shape)
        for row, name in enumerate(table["path"]):
            store[row] = decode((folder / name).read_bytes())
        store.flush()
        del store
        temporary.replace(path)
    return np.load(path, mmap_mode="r")


def load_site(config: Config, site: str, split: str, *, allow_held_out: bool = False) -> SiteData:
    """Load a split. Site D needs allow_held_out=True, which only final evaluation passes."""
    if site == HELD_OUT_SITE and not allow_held_out:
        raise PermissionError("Site D is held out. Only the final evaluation may read it.")
    folder = config.data_dir / f"site_{site}"
    types = {"image_id": str, "patient_id": str}
    table = pd.read_csv(folder / "manifest.csv", dtype=types)
    images = _image_cache(folder, table, config.stored_size)
    table["row"] = np.arange(len(table))
    chosen = table[table["split"] == split].reset_index(drop=True)
    if chosen.empty:
        raise ValueError(f"Site {site} has no images in split '{split}'")
    return SiteData(images, chosen)
