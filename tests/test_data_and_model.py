import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from common.config import Config
from models.efficientnet import build_model, features_of
from models.inference import run_images
from models.train import train_epochs
from models.transforms import to_model_input
from preprocessing.dataset_split import assign_sites_and_splits, build_sites, sample_patients
from preprocessing.image_cleaning import ImageRejected, decode, standardize
from preprocessing.site_data import SiteData, load_site
from scripts.make_standin_data import draw, make


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    make(folder / "raw", patients=120, held_out=20, size=120)
    # Make patient 2's eyes identical but with different grades, and patient 3's fully equal.
    images = folder / "raw/eyepacs/resized_train/resized_train"
    labels = pd.read_csv(folder / "raw/eyepacs/trainLabels.csv").set_index("image")
    for patient, grades in ((2, (0, 1)), (3, (1, 1))):
        left, right = (images / f"{patient}_{eye}.jpeg" for eye in ("left", "right"))
        right.write_bytes(left.read_bytes())
        labels.loc[[f"{patient}_left", f"{patient}_right"], "level"] = grades
    labels.reset_index().to_csv(folder / "raw/eyepacs/trainLabels.csv", index=False)
    config = Config(
        eyepacs_images=None, max_grade0_share=None, site_d_images=None, stored_size=64,
        image_size=64, batch_size=16, data_dir=folder / "sites",
    )
    summary = build_sites(folder / "raw/eyepacs", folder / "raw/aptos", config)
    return config, summary


def test_cleaning_removes_broken_and_duplicate_images(built):
    _, summary = built
    assert summary["cleaning"]["eyepacs"] == {
        "unreadable": 1, "conflicting_duplicates": 2, "repeated_duplicates": 1,
    }
    total = sum(summary["sites"][site]["images"] for site in "ABC")
    assert total == 240 - 4


def test_patients_never_cross_sites_or_splits(built):
    config, _ = built
    tables = [pd.read_csv(config.data_dir / f"site_{s}" / "manifest.csv") for s in "ABC"]
    table = pd.concat(tables)
    assert (table.groupby("patient_id")[["site", "split"]].nunique() == 1).all().all()


def test_site_d_is_locked(built):
    config, _ = built
    with pytest.raises(PermissionError):
        load_site(config, "D", "held_out")
    assert len(load_site(config, "D", "held_out", allow_held_out=True)) == 20


def test_loaded_pixels_belong_to_their_row(built):
    config, _ = built
    data = load_site(config, "B", "train")
    row = data.table.iloc[3]
    saved = cv2.imread(str(config.data_dir / "site_B" / row["path"]))[:, :, ::-1]
    assert np.array_equal(data.batch(np.array([3]))[0], saved)


def test_sampling_and_site_mix():
    patients = np.repeat(np.arange(4000), 2)
    grades = np.repeat(np.random.default_rng(0).choice(5, 4000, p=[0.7, 0.1, 0.1, 0.05, 0.05]), 2)
    table = pd.DataFrame({"image_id": np.arange(8000), "patient_id": patients, "grade": grades})
    config = Config(eyepacs_images=2000, max_grade0_share=0.5)
    sample = sample_patients(table, config)
    assert len(sample) == 2000 and (sample["grade"] == 0).mean() == pytest.approx(0.5)
    split = assign_sites_and_splits(sample, config)
    healthy = split[split["grade"] == 0]["site"].value_counts(normalize=True)
    assert healthy["A"] == pytest.approx(0.45, abs=0.01)
    shares = split["split"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.5, abs=0.02)


def test_standardize_crops_borders_and_rejects_bad_files():
    image = draw(2, np.random.default_rng(0), 200)[:, :, ::-1]
    padded = cv2.copyMakeBorder(image, 80, 10, 150, 20, cv2.BORDER_CONSTANT)
    first, second = standardize(image, 96), standardize(padded, 96)
    assert first.shape == (96, 96, 3) and np.array_equal(first, second)
    with pytest.raises(ImageRejected):
        decode(b"not an image")
    with pytest.raises(ImageRejected):
        standardize(np.zeros((100, 100, 3), np.uint8), 96)


def test_identity_transform_keeps_the_picture():
    pixels = np.random.default_rng(0).integers(0, 255, (2, 32, 32, 3), dtype=np.uint8)
    result = to_model_input(pixels, 32, torch.device("cpu"))
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    back = (result.permute(0, 2, 3, 1) * std + mean) * 255
    assert np.allclose(back.numpy(), pixels, atol=0.01)


def test_model_outputs_agree_alone_and_in_a_batch():
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    images = np.random.default_rng(0).integers(0, 255, (3, 64, 64, 3), dtype=np.uint8)
    batch, alone = run_images(model, images, 64), run_images(model, images[1:2], 64)
    assert batch.logits.shape == (3, 5) and batch.features.shape == (3, 1280)
    assert np.allclose(batch.logits[1], alone.logits[0], atol=1e-4)
    assert np.allclose(batch.disagreement[1], alone.disagreement[0], atol=1e-5)
    inputs = to_model_input(images, 64, torch.device("cpu"))
    with torch.inference_mode():
        assert torch.allclose(model.classifier[1](features_of(model, inputs)), model(inputs))


def test_fedprox_penalty_keeps_the_client_closer(built):
    config, _ = built
    data = load_site(config, "A", "train")
    small = SiteData(data.images, data.table.head(48))

    def distance(mu: float) -> float:
        torch.manual_seed(0)
        model = build_model(pretrained=False)
        before = [p.detach().clone() for p in model.parameters()]
        train_epochs(model, [small], config, torch.ones(5), 1e-3, 1, seed=0, proximal_mu=mu)
        return sum((a - b).pow(2).sum().item() for a, b in zip(model.parameters(), before))

    assert distance(100.0) < distance(0.0)
