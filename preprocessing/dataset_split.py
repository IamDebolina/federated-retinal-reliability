"""Build the four site folders: A, B and C from EyePACS, D from APTOS (held out)."""

import hashlib
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common.config import HELD_OUT_SITE, NUM_CLASSES, TRAIN_SITES, Config
from common.io import save_json
from preprocessing.image_cleaning import ImageRejected, standardize_file
from preprocessing.image_quality import measure

IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def find_labels(folder: Path, columns: set[str]) -> pd.DataFrame:
    """Find the CSV that has these columns, whatever folder the archive put it in."""
    matches = []
    for path in sorted(folder.rglob("*.csv")):
        if columns <= set(pd.read_csv(path, nrows=1).columns):
            matches.append(path)
    if not matches:
        raise FileNotFoundError(f"No CSV with columns {sorted(columns)} under {folder}")
    # The EyePACS archive also has a label file for a cropped copy; use the complete one.
    matches.sort(key=lambda path: ("cropped" in path.name.lower(), str(path)))
    return pd.read_csv(matches[0])


def index_images(folder: Path) -> dict[str, Path]:
    """Map image name to path. Uncropped training copies win when there are several."""
    files = [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
    files.sort(key=lambda p: ("cropped" in str(p.parent).lower(), str(p)))
    index: dict[str, Path] = {}
    for path in files:
        index.setdefault(path.stem, path)
    return index


def read_eyepacs(folder: Path) -> pd.DataFrame:
    labels = find_labels(folder, {"image", "level"})
    table = pd.DataFrame({"image_id": labels["image"].astype(str), "grade": labels["level"]})
    # EyePACS names are <patient>_left and <patient>_right.
    table["patient_id"] = table["image_id"].str.rsplit("_", n=1).str[0]
    return _attach_paths(table, folder)


def read_aptos(folder: Path) -> pd.DataFrame:
    labels = find_labels(folder, {"id_code", "diagnosis"})
    table = pd.DataFrame({"image_id": labels["id_code"].astype(str), "grade": labels["diagnosis"]})
    table["patient_id"] = table["image_id"]  # APTOS does not publish patient ids
    return _attach_paths(table, folder)


def _attach_paths(table: pd.DataFrame, folder: Path) -> pd.DataFrame:
    index = index_images(folder)
    table["source"] = [str(index.get(name, "")) for name in table["image_id"]]
    found = table[table["source"] != ""].reset_index(drop=True)
    if found.empty:
        raise FileNotFoundError(f"The labels under {folder} do not match any image file")
    if not found["grade"].between(0, NUM_CLASSES - 1).all():
        raise ValueError("Found a grade outside 0-4")
    print(f"{folder.name}: {len(found)} labelled images found, {len(table) - len(found)} missing")
    return found


def sample_patients(table: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Keep about config.eyepacs_images images, always whole patients."""
    rng = np.random.default_rng(config.seed)
    patients = table.groupby("patient_id")["grade"].max()
    wanted = len(patients)
    if config.eyepacs_images:
        wanted = min(wanted, round(config.eyepacs_images * len(patients) / len(table)))
    healthy = rng.permutation(patients.index[patients == 0].to_numpy())
    affected = rng.permutation(patients.index[patients > 0].to_numpy())
    healthy_share = len(healthy) / len(patients)
    if config.max_grade0_share is not None:
        healthy_share = min(healthy_share, config.max_grade0_share)
    n_healthy = min(len(healthy), round(wanted * healthy_share))
    n_affected = min(len(affected), wanted - n_healthy)
    keep = set(healthy[:n_healthy]) | set(affected[:n_affected])
    return table[table["patient_id"].isin(keep)].reset_index(drop=True)


def _allocate(n: int, shares: list[float], rng: np.random.Generator) -> np.ndarray:
    """Give n shuffled items a group number, as close to the shares as possible."""
    exact = np.array(shares) / np.sum(shares) * n
    counts = np.floor(exact).astype(int)
    for group in np.argsort(-(exact - counts))[: n - counts.sum()]:
        counts[group] += 1
    return rng.permutation(np.repeat(np.arange(len(shares)), counts))


def assign_sites_and_splits(table: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Give each patient one site and one split, so both eyes always stay together."""
    rng = np.random.default_rng(config.seed + 1)
    patients = table.groupby("patient_id")["grade"].max()
    names, shares = list(config.splits), list(config.splits.values())
    site_of, split_of = {}, {}
    for grade in range(NUM_CLASSES):
        members = patients.index[patients == grade].to_numpy()
        sites = _allocate(len(members), config.site_mix[grade], rng)
        for number, site in enumerate(TRAIN_SITES):
            local = members[sites == number]
            splits = _allocate(len(local), shares, rng)
            for patient, split in zip(local, splits):
                site_of[patient], split_of[patient] = site, names[split]
    table = table.copy()
    table["site"] = table["patient_id"].map(site_of)
    table["split"] = table["patient_id"].map(split_of)
    return table


def _process(job: tuple[str, str, int]) -> dict:
    source, target, size = job
    try:
        image = standardize_file(Path(source), size)
    except (ImageRejected, OSError, cv2.error) as error:
        return {"error": str(error)}
    cv2.imwrite(target, cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"error": "", "digest": hashlib.md5(image.tobytes()).hexdigest(), **measure(image)}


def write_images(table: pd.DataFrame, config: Config) -> tuple[pd.DataFrame, dict]:
    """Standardize every image, then drop unreadable files and duplicates."""
    targets = []
    for row in table.itertuples():
        folder = config.data_dir / f"site_{row.site}" / "images"
        folder.mkdir(parents=True, exist_ok=True)
        targets.append(folder / f"{row.image_id}.jpg")
    jobs = [(s, str(t), config.stored_size) for s, t in zip(table["source"], targets)]
    results = []
    with ProcessPoolExecutor() as pool:
        for number, result in enumerate(pool.map(_process, jobs, chunksize=16), 1):
            results.append(result)
            if number % 1000 == 0 or number == len(jobs):
                print(f"  prepared {number}/{len(jobs)} images", flush=True)
    table = pd.concat([table.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    table["path"] = [f"images/{t.name}" for t in targets]

    unreadable = table["error"] != ""
    # The same picture with two different grades cannot be trusted, so drop every copy.
    grades = table[~unreadable].groupby("digest")["grade"].nunique()
    conflicting = table["digest"].isin(grades.index[grades > 1])
    repeated = table.duplicated("digest") & ~unreadable & ~conflicting
    summary = {
        "unreadable": int(unreadable.sum()),
        "conflicting_duplicates": int(conflicting.sum()),
        "repeated_duplicates": int(repeated.sum()),
    }
    keep = ~(unreadable | conflicting | repeated)
    for target, kept in zip(targets, keep):
        if not kept:
            target.unlink(missing_ok=True)
    return table[keep].drop(columns=["source", "error", "digest"]).reset_index(drop=True), summary


def build_sites(eyepacs: Path, aptos: Path, config: Config) -> dict:
    """Create datasets/site_A ... site_D and return a summary."""
    training = assign_sites_and_splits(sample_patients(read_eyepacs(eyepacs), config), config)
    held_out = read_aptos(aptos)
    if config.site_d_images and config.site_d_images < len(held_out):
        held_out = held_out.sample(config.site_d_images, random_state=config.seed)
    held_out = held_out.assign(site=HELD_OUT_SITE, split="held_out")

    summary = {"cleaning": {}, "sites": {}}
    for name, table in (("eyepacs", training), ("aptos", held_out)):
        print(f"Preparing {len(table)} {name} images")
        table, summary["cleaning"][name] = write_images(table, config)
        for site, rows in table.groupby("site"):
            rows.to_csv(config.data_dir / f"site_{site}" / "manifest.csv", index=False)
            counts = rows["grade"].value_counts()
            summary["sites"][site] = {
                "images": len(rows),
                "patients": int(rows["patient_id"].nunique()),
                "grades": [int(counts.get(g, 0)) for g in range(NUM_CLASSES)],
                "splits": {k: int(v) for k, v in rows["split"].value_counts().items()},
            }
    save_json(config.data_dir / "summary.json", summary)
    return summary


def pack(config: Config, archive: Path) -> None:
    """Save the prepared folders as one file, which Google Drive handles far better."""
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(".partial")
    with tarfile.open(temporary, "w") as tar:
        tar.add(config.data_dir / "summary.json", "summary.json")
        for site in (*TRAIN_SITES, HELD_OUT_SITE):
            folder = config.data_dir / f"site_{site}"
            tar.add(folder / "manifest.csv", f"site_{site}/manifest.csv")
            tar.add(folder / "images", f"site_{site}/images")
    temporary.replace(archive)


def unpack(config: Config, archive: Path) -> None:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(config.data_dir, filter="data")
