"""EfficientNet-B0 with five output classes, starting from ImageNet weights."""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from common.config import NUM_CLASSES
from common.io import load_torch, save_torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(pretrained: bool) -> nn.Module:
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    return model


def features_of(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """The 1280 numbers the network computes just before its final layer."""
    return torch.flatten(model.avgpool(model.features(images)), 1)


def cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def save_model(path, state: dict, image_size: int, stored_size: int, **details) -> None:
    save_torch(
        path,
        {"state": state, "image_size": image_size, "stored_size": stored_size, "details": details},
    )


def load_model(path, device: torch.device | None = None) -> tuple[nn.Module, dict]:
    saved = load_torch(path)
    model = build_model(pretrained=False)
    model.load_state_dict(saved["state"])
    model.to(device or pick_device()).eval()
    return model, {key: value for key, value in saved.items() if key != "state"}
