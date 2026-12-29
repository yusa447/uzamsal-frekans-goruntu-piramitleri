# FET311 — Spatial Frequency and Multiscale Images

This repository contains a minimal, runnable version of **Spatial Frequency and Multiscale Images**, a project for the Digital Image Processing course at Istanbul Topkapı University.

## Quick Start (Existing `.venv` Environment)

```powershell
.\.venv\Scripts\python.exe demo.py
Invoke-Item .\outputs\comparison.png
Invoke-Item .\outputs\pyramids.png
Invoke-Item .\outputs\photo_comparison.png
Get-Content .\outputs\metrics.json
```

To run the demo with a different output directory or your own photo:

```powershell
.\.venv\Scripts\python.exe demo.py --output .\deneme_cikti --image .\ornek_foto.png
```

## Clean Setup

On a new computer, create a virtual environment with Python 3.12, install the dependencies, and run the demo:

```powershell
py -3.12 -m venv .venv-full
.\.venv-full\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-full\Scripts\python.exe demo.py
```

If Matplotlib is unavailable in an offline environment, the demo automatically renders PNG images with Pillow.

## Repository Contents

- `processing.py`: Direct and Gaussian-prefiltered downsampling (`downsample`), Gaussian and Laplacian pyramids (`pyramids`), reconstruction (`reconstruct`), and error and gradient calculations for 2D grayscale images.
- `demo.py`: Command-line tool that runs experiments on a checkerboard, `4×4` squares, thin `"FET 311"` lettering, a `63×65` multitone pattern, and a procedural architectural landscape. It generates images and metrics.
- `assets/sample_scene.png`: Original `160×256` grayscale procedural test scene, reproducible with `demo.py::procedural_scene()`.
- `outputs/`: Generated experiment images (`comparison.png`, `pyramids.png`, `photo_comparison.png`) and numerical measurements (`metrics.json`).
- `rapor.md`: Turkish report covering the research hypothesis, method, measured results, downsampling runtimes, and limitations.
- `sunum/FET311_Proje02_Sunum.pptx`: Turkish 16:9 PowerPoint presentation with a five-minute live demo plan and speaker notes.
- `requirements.txt`: Runtime dependencies only (`numpy`, `opencv-python`, `matplotlib`, `Pillow`).

Both downsampling methods start at the same `(row, column)` offset and take every second sample along both axes. The second method applies a 5×5 Gaussian filter to the full image before selecting samples. Dimensions are given as `height × width`.

In this course project, we explored how Gaussian filtering and Gaussian and Laplacian pyramids work in code, how images can be reconstructed from the filtered results, and how to evaluate reconstruction with mean squared error. The project helped me understand how filters work in image processing.
