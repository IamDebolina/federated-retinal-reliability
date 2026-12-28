"""Batch resizing, normalization and augmentation, done on the GPU when there is one."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from models.efficientnet import MEAN, STD


def to_model_input(
    batch: np.ndarray,
    image_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Turn uint8 images into network input. Passing a generator turns augmentation on."""
    images = torch.from_numpy(np.ascontiguousarray(batch)).to(device, non_blocking=True)
    images = images.permute(0, 3, 1, 2).float().div_(255)
    n = len(images)
    angle, scale, flip = torch.zeros(n), torch.ones(n), torch.ones(n)
    if generator is not None:
        angle = (torch.rand(n, generator=generator) * 2 - 1) * math.pi
        scale = 0.85 + 0.25 * torch.rand(n, generator=generator)
        flip = torch.where(torch.rand(n, generator=generator) < 0.5, -1.0, 1.0)
    cos, sin, zero = scale * torch.cos(angle), scale * torch.sin(angle), torch.zeros(n)
    matrix = torch.stack(
        [torch.stack([cos * flip, -sin, zero], 1), torch.stack([sin * flip, cos, zero], 1)], 1
    ).to(device)
    grid = F.affine_grid(matrix, (n, 3, image_size, image_size), align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", align_corners=False)
    if generator is not None:
        contrast = (0.8 + 0.4 * torch.rand(n, 1, 1, 1, generator=generator)).to(device)
        brightness = (0.8 + 0.4 * torch.rand(n, 1, 1, 1, generator=generator)).to(device)
        mean = images.mean(dim=(1, 2, 3), keepdim=True)
        images = (((images - mean) * contrast + mean) * brightness).clamp(0, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (images - torch.tensor(MEAN, device=device).view(1, 3, 1, 1)) / std
