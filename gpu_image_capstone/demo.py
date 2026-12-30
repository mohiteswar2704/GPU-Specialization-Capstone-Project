"""Run image filters and record output images and device timing."""

from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from gpu_image_capstone.filters import apply_filter


FILTER_NAMES = ("blur", "sharpen", "edges")


def make_sample_image(width: int, height: int) -> Image.Image:
    """Create a deterministic, self-contained RGB image for the demo."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    rgb = np.concatenate(
        (
            np.broadcast_to(x, (height, width, 1)),
            np.broadcast_to(y, (height, width, 1)),
            np.broadcast_to(1.0 - x, (height, width, 1)),
        ),
        axis=2,
    )
    image = Image.fromarray(np.uint8(np.clip(rgb * 255.0, 0, 255)))
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (width // 5, height // 4, width * 2 // 5, height * 3 // 4),
        fill=(245, 220, 40),
        outline=(255, 255, 255),
        width=max(1, width // 512),
    )
    radius = max(3, min(width, height) // 8)
    center = (width * 3 // 4, height // 2)
    draw.ellipse(
        (center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius),
        fill=(25, 30, 220),
        outline=(255, 255, 255),
        width=max(1, width // 512),
    )
    return image


def load_rgb(path: Path | None, width: int, height: int) -> Image.Image:
    if path is None:
        return make_sample_image(width, height)
    if not path.is_file():
        raise FileNotFoundError(f"input image does not exist: {path}")
    return Image.open(path).convert("RGB")


def to_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    values = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(values.copy()).to(device=device)


def save_tensor(image: torch.Tensor, path: Path) -> None:
    pixels = image.detach().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    Image.fromarray(pixels.cpu().numpy()).save(path)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(image: torch.Tensor, device: torch.device, iterations: int) -> dict[str, float]:
    timings: dict[str, float] = {}
    for name in FILTER_NAMES:
        apply_filter(image, name)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(iterations):
            apply_filter(image, name)
        synchronize(device)
        timings[name] = (time.perf_counter() - start) * 1000.0 / iterations
    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="input image; omit to use generated sample")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--width", type=int, default=1024, help="generated sample width")
    parser.add_argument("--height", type=int, default=768, help="generated sample height")
    parser.add_argument("--iterations", type=int, default=20, help="timed iterations per filter")
    args = parser.parse_args()

    if args.width < 3 or args.height < 3:
        parser.error("width and height must each be at least 3")
    if args.iterations < 1:
        parser.error("iterations must be at least 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but this PyTorch installation has no available CUDA device")
    selected_device = (
        torch.device("cuda")
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else torch.device("cpu")
    )

    source = load_rgb(args.input, args.width, args.height)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source.save(args.output_dir / "input.png")
    source_tensor = to_tensor(source, selected_device)

    for name in FILTER_NAMES:
        save_tensor(apply_filter(source_tensor, name), args.output_dir / f"{name}.png")

    cpu_tensor = to_tensor(source, torch.device("cpu"))
    cpu_timings = benchmark(cpu_tensor, torch.device("cpu"), args.iterations)
    selected_timings = (
        cpu_timings
        if selected_device.type == "cpu"
        else benchmark(source_tensor, selected_device, args.iterations)
    )

    gpu_name = (
        torch.cuda.get_device_name(selected_device)
        if selected_device.type == "cuda"
        else "not available"
    )
    csv_path = args.output_dir / "benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "filter",
                "device",
                "device_name",
                "torch_version",
                "cuda_runtime",
                "width",
                "height",
                "iterations",
                "mean_ms",
                "cpu_mean_ms",
            ),
        )
        writer.writeheader()
        for name in FILTER_NAMES:
            writer.writerow(
                {
                    "filter": name,
                    "device": selected_device.type,
                    "device_name": gpu_name if selected_device.type == "cuda" else platform.processor(),
                    "torch_version": torch.__version__,
                    "cuda_runtime": torch.version.cuda or "unavailable",
                    "width": source.width,
                    "height": source.height,
                    "iterations": args.iterations,
                    "mean_ms": f"{selected_timings[name]:.4f}",
                    "cpu_mean_ms": f"{cpu_timings[name]:.4f}",
                }
            )

    print(f"Processed {source.width}x{source.height} RGB image on {selected_device}.")
    if selected_device.type == "cuda":
        print(f"CUDA device: {gpu_name}")
    else:
        print("CUDA was not used; install a CUDA-enabled PyTorch build and use --device cuda.")
    print(f"Images and timings saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
