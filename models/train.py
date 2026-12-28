"""Training and evaluation loops shared by the central baseline and the federated clients."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common.config import NUM_CLASSES, TRAIN_SITES, Config
from common.io import load_json, load_torch, save_json, save_torch
from models.efficientnet import build_model, cpu_state, pick_device, save_model
from models.transforms import to_model_input
from monitoring.metrics import grading_metrics
from preprocessing.site_data import SiteData, load_site


def class_weights(config: Config) -> torch.Tensor:
    """Give rare grades more weight. Sites only need to share their class counts for this."""
    counts = np.zeros(NUM_CLASSES)
    for site in TRAIN_SITES:
        counts += np.bincount(load_site(config, site, "train").labels, minlength=NUM_CLASSES)
    weights = (counts.sum() / np.maximum(counts, 1)) ** config.class_weight_power
    return torch.tensor(weights / np.average(weights, weights=counts), dtype=torch.float32)


def learning_rate(config: Config, step: int, total: int) -> float:
    """Cosine decay over epochs (baseline) or rounds (federated). Steps start at 1."""
    return config.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (step - 1) / max(total, 1))))


def train_epochs(
    model: nn.Module,
    sources: list[SiteData],
    config: Config,
    weights: torch.Tensor,
    lr: float,
    epochs: int,
    seed: int,
    proximal_mu: float = 0.0,
) -> float:
    """Train in place and return the mean classification loss.

    With proximal_mu > 0 this is the FedProx client objective: the loss gains
    (mu / 2) * ||w - w_global||^2, which keeps the local model near the global one.
    """
    device = pick_device()
    amp = device.type == "cuda"
    torch.manual_seed(seed)
    model.to(device).train()
    weights = weights.to(device)
    anchor = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else []
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    owners = np.concatenate([np.full(len(s), i) for i, s in enumerate(sources)])
    positions = np.concatenate([np.arange(len(s)) for s in sources])
    labels = np.concatenate([s.labels for s in sources])

    total, seen = 0.0, 0
    for _ in range(epochs):
        order = rng.permutation(len(labels))
        for start in range(0, len(order), config.batch_size):
            chosen = order[start : start + config.batch_size]
            if len(chosen) < 2:  # batch normalization needs at least two images
                continue
            chosen = chosen[np.argsort(owners[chosen], kind="stable")]
            pixels = np.concatenate(
                [
                    sources[owner].batch(positions[chosen[owners[chosen] == owner]])
                    for owner in np.unique(owners[chosen])
                ]
            )
            target = torch.from_numpy(labels[chosen]).to(device)
            images = to_model_input(pixels, config.image_size, device, generator)
            with torch.autocast(device.type, enabled=amp):
                loss = F.cross_entropy(model(images), target, weight=weights)
            objective = loss
            if anchor:
                distance = sum(
                    (p - start_value).pow(2).sum()
                    for p, start_value in zip(model.parameters(), anchor)
                )
                objective = loss + proximal_mu / 2 * distance
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(chosen)
            seen += len(chosen)
    average = total / max(seen, 1)
    if not np.isfinite(average):
        raise FloatingPointError("Training diverged: the loss is no longer a number")
    return average


@torch.inference_mode()
def confusion_and_loss(model: nn.Module, data: SiteData, config: Config) -> tuple:
    """Confusion matrix (rows are true grades) and mean loss on one split."""
    device = pick_device()
    model.to(device).eval()
    matrix, total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64), 0.0
    for start in range(0, len(data), config.batch_size):
        positions = np.arange(start, min(start + config.batch_size, len(data)))
        images = to_model_input(data.batch(positions), config.image_size, device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images)
        target = torch.from_numpy(data.labels[positions])
        logits = logits.float().cpu()
        total += F.cross_entropy(logits, target, reduction="sum").item()
        np.add.at(matrix, (target.numpy(), logits.argmax(1).numpy()), 1)
    return matrix, total / len(data)


def train_baseline(config: Config) -> dict:
    """Train on the pooled data of A, B and C. This is the non-federated reference model."""
    folder = config.path("baseline", "last.pt").parent
    train = [load_site(config, site, "train") for site in TRAIN_SITES]
    val = [load_site(config, site, "val") for site in TRAIN_SITES]
    weights = class_weights(config)
    model = build_model(config.pretrained)
    history, first = [], 1
    if (folder / "last.pt").exists():
        saved = load_torch(folder / "last.pt")
        model.load_state_dict(saved["state"])
        history = load_json(folder / "history.json")[: saved["epoch"]]
        first = saved["epoch"] + 1
        print(f"Resuming the baseline at epoch {first}")
    # The optimizer restarts each epoch, so a resumed run matches an uninterrupted one.
    for epoch in range(first, config.baseline_epochs + 1):
        lr = learning_rate(config, epoch, config.baseline_epochs)
        loss = train_epochs(model, train, config, weights, lr, 1, config.seed + epoch)
        results = [confusion_and_loss(model, data, config) for data in val]
        metrics = grading_metrics(sum(matrix for matrix, _ in results))
        history.append({"epoch": epoch, "train_loss": loss, **metrics})
        print(
            f"Baseline epoch {epoch}/{config.baseline_epochs}: loss {loss:.3f}, "
            f"validation QWK {metrics['qwk']:.3f}, macro-F1 {metrics['macro_f1']:.3f}",
            flush=True,
        )
        state = cpu_state(model)
        if metrics["qwk"] >= max(row["qwk"] for row in history):
            save_model(
                folder / "best.pt", state, config.image_size, config.stored_size,
                name="baseline", epoch=epoch,
            )
        save_json(folder / "history.json", history)
        save_torch(folder / "last.pt", {"state": state, "epoch": epoch})
    return max(history, key=lambda row: row["qwk"])
