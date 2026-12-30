# CUDA Image Filter Studio

A compact GPU-computing capstone that demonstrates image convolution with three
useful filters: Gaussian blur, sharpening, and Sobel edge magnitude. It creates
an original geometric test image by default, saves the outputs, and records
timings and device metadata in a CSV file. You can also supply your own image.

## Why this project

The project makes a familiar image-processing task concrete: each output pixel
depends on a neighborhood, and the same small convolution can be applied across
all pixels and color channels. The implementation uses PyTorch's
`torch.nn.functional.conv2d` convolution operation, which dispatches to CUDA
when the input tensor is on an NVIDIA GPU. The RGB filters use grouped
convolution so each channel is processed independently; Sobel edge magnitude
combines horizontal and vertical gradients.

## Requirements and installation

- Python 3.10 or newer
- PyTorch 2.2 or newer
- NumPy and Pillow
- For GPU execution: an NVIDIA GPU with a supported driver and a
  **CUDA-enabled PyTorch build**

Create and activate a virtual environment, then install the general
dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The PyTorch wheel selected by pip may be CPU-only. For CUDA, install the wheel
matching the CUDA version supported by your system, following the official
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
For example, the CUDA 12.4 wheel index is:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Check that PyTorch can see the GPU before running:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## Run

From the project directory:

```powershell
python -m gpu_image_capstone.demo --device auto
```

`auto` chooses CUDA when it is available and otherwise uses CPU so the
demonstration remains runnable. To require a GPU (and fail clearly if one is
unavailable), use:

```powershell
python -m gpu_image_capstone.demo --device cuda --input path\to\photo.jpg --output-dir outputs
```

To run the generated image explicitly on CPU:

```powershell
python -m gpu_image_capstone.demo --device cpu --width 1024 --height 768 --iterations 20
```

The `outputs/` directory contains `input.png`, `blur.png`, `sharpen.png`,
`edges.png`, and `benchmark.csv`. The CSV includes the selected device,
PyTorch/CUDA versions, dimensions, and per-filter mean latency. It also
includes a CPU timing baseline. Timings cover repeated filter calls on
pre-existing device tensors, not file I/O or host-to-device transfers; compare
results only on the same machine and setup.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Evidence and demonstration

Run the demo on the target CUDA machine and include the generated output images
and `benchmark.csv` with the public repository. Keep the CSV unchanged so that
the recorded device and runtime identify the hardware used. This workspace may
be exercised in CPU fallback mode; that output is useful for validating the
pipeline but is **not proof of CUDA execution**. Do not describe CPU timings as
GPU performance.

Suggested 5–10 minute presentation:

1. State the problem and show the generated/input image.
2. Explain local convolution and the blur, sharpen, and Sobel kernels.
3. Show where image tensors are placed on CUDA and how PyTorch dispatches
   convolution to the GPU.
4. Run all filters and inspect the output images.
5. Explain the benchmark methodology, device metadata, and CPU/GPU comparison.
6. Discuss limitations: small filters, transfer overhead excluded, and
   performance depending on GPU, image dimensions, and PyTorch/CUDA versions.

## Repository contents

- `gpu_image_capstone/filters.py` — convolution-based filters
- `gpu_image_capstone/demo.py` — CLI, generated sample, output images, and CSV
- `tests/test_filters.py` — correctness and input-validation checks
- `outputs/` — generated run evidence
