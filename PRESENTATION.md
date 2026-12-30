# CUDA Image Filter Studio — 5–10 minute demo

## Slide 1 — Goal (about 1 minute)

**On screen:** `outputs/input.png`

**Say:** This project explores how a GPU accelerates a common image-processing
task. A small filter kernel examines neighboring pixels, and the same operation
is needed at thousands or millions of image locations.

## Slide 2 — The filters (about 1–2 minutes)

**On screen:** `outputs/blur.png`, `outputs/sharpen.png`, and `outputs/edges.png`

**Say:** Gaussian blur smooths local variation. Sharpening emphasizes a pixel
relative to its neighbors. Sobel filtering estimates horizontal and vertical
gradients, then combines their magnitudes to show edges. The demo creates a
test pattern itself, so no external image license is needed.

## Slide 3 — How the GPU is used (about 1–2 minutes)

**On screen:** `gpu_image_capstone/filters.py`

**Say:** Images are represented as float tensors on the selected device. The
RGB operations use grouped `torch.nn.functional.conv2d`: each color channel
uses the same 3x3 filter independently. When the tensor is on CUDA, PyTorch
dispatches these convolutions to the NVIDIA GPU. The CPU path provides a
portable reference/demo, not a GPU result.

## Slide 4 — Run the demo (about 1–2 minutes)

**On screen:** terminal and the saved output images

```powershell
python -m gpu_image_capstone.demo --device cuda --input path\to\photo.jpg
```

**Say:** This command requires CUDA and intentionally reports an error if no
CUDA-enabled PyTorch device is available. `--device auto` selects CUDA when
available and otherwise runs on CPU.

## Slide 5 — Measurements (about 1–2 minutes)

**On screen:** `outputs/benchmark.csv`

**Say:** The CSV records device name, PyTorch and CUDA versions, image size,
iterations, and mean time for each filter. CPU and CUDA timings cover repeated
filter calls on tensors already on each device. File I/O and transfer time are
excluded, so the numbers describe filter execution rather than full
application latency. Results should be interpreted with the recorded hardware.

## Slide 6 — Wrap-up (about 1 minute)

**Say:** This exercise shows the mapping from neighborhood-based image
operations to GPU convolution. Next steps could include larger images,
multi-stage pipelines, and end-to-end measurements that include transfers.

**Important for submission:** run the demo on an NVIDIA CUDA machine before
claiming GPU execution. The checked-in `outputs/benchmark.csv` identifies the
local run's device honestly; it is CPU-only evidence until regenerated on CUDA.
