"""Small convolution-based image filters implemented with PyTorch."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


_FILTERS = {
    "blur": torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
    )
    / 16.0,
    "sharpen": torch.tensor(
        [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]],
        dtype=torch.float32,
    ),
    "sobel_x": torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
    ),
    "sobel_y": torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
    ),
}


def _convolve_rgb(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Apply one 3x3 kernel independently to each RGB channel."""
    channels_first = image.permute(2, 0, 1).unsqueeze(0)
    weights = kernel.to(device=image.device).reshape(1, 1, 3, 3)
    weights = weights.repeat(3, 1, 1, 1)
    padded = functional.pad(channels_first, (1, 1, 1, 1), mode="replicate")
    filtered = functional.conv2d(padded, weights, groups=3)
    return filtered.squeeze(0).permute(1, 2, 0)


def apply_filter(image: torch.Tensor, name: str) -> torch.Tensor:
    """Return a filtered HxWx3 float tensor with values clamped to [0, 1]."""
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if image.device.type not in ("cpu", "cuda"):
        raise ValueError("image must be on the CPU or a CUDA device")

    if name == "blur":
        result = _convolve_rgb(image, _FILTERS["blur"])
    elif name == "sharpen":
        result = _convolve_rgb(image, _FILTERS["sharpen"])
    elif name == "edges":
        gradient_x = _convolve_rgb(image, _FILTERS["sobel_x"])
        gradient_y = _convolve_rgb(image, _FILTERS["sobel_y"])
        magnitude = torch.sqrt(gradient_x.square() + gradient_y.square())
        result = magnitude.mean(dim=2, keepdim=True).expand_as(image)
    else:
        raise ValueError(f"unknown filter {name!r}; choose blur, sharpen, or edges")

    return result.clamp(0.0, 1.0)
