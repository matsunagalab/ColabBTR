<h1 align="center">ColabBTR</h1>

<p align="center">
  <strong>Parameter-free blind tip reconstruction for AFM images.</strong><br>
  PyTorch &amp; Google Colab · Runs on CPU or GPU
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/matsunagalab/ColabBTR/blob/main/ColabBTR.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  &nbsp; <a href="docs/media/masked-btr.mp4">▶ Watch the video (with sound)</a>
  &nbsp; · &nbsp; <a href="https://matsunagalab.github.io/ColabBTR/media/gallery.html">Interactive comparison</a>
  &nbsp; · &nbsp; <a href="https://www.biorxiv.org/content/10.64898/2026.12.18.775404v1">Preprint</a>
</p>

[![Overview of masked blind tip reconstruction and morphological erosion on an AFM scan](docs/media/masked-btr.gif)](docs/media/masked-btr.mp4)

## Overview

An atomic force microscope (AFM) images a sample by tracing its surface with a physical probe tip. Because the tip has a finite width, its sides touch elevated features before the apex reaches them, making molecules and sharp structures appear wider than they actually are. This distortion is known as **tip broadening** (or the **tip convolution artifact**).

If the tip shape were known, we could reverse much of this broadening by **morphological erosion** to recover a sharper view of the sample surface. In practice, however, the exact geometry of each probe is unknown and can change during imaging. **Blind Tip Reconstruction (BTR)** addresses this by estimating the tip shape directly from the AFM image itself, and then eroding the image with the estimated tip.

On real scans, conventional BTR easily overfits experimental noise unless regularization parameters are carefully tuned. **ColabBTR** implements **masked BTR**, which hides subsets of pixels and optimizes the tip to predict those hidden heights from surrounding pixels (watch the [video above](docs/media/masked-btr.mp4) for the visual intuition). Because a pixel's noise never enters its own prediction, the tip does not fit independent noise—making tip reconstruction **parameter-free**, with automatic step-size scaling and early stopping. You only choose a tip window size.

![AFM scans before and after masked BTR and erosion on knotted DNA and DNA origami triangles](docs/media/results.png)

<sub>Examples on open AFM datasets adapted from <a href="https://doi.org/10.15131/shef.data.27143238.v1">Gamill et al.</a> (knotted DNA) and <a href="https://doi.org/10.5281/zenodo.14275812">Pothineni, Barner &amp; Keller</a> (DNA origami triangles), <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> (<a href="data/afm/">data details</a>).</sub>

## Try It Now

- **Run in Google Colab (no setup)** — [**Open `ColabBTR.ipynb`**](https://colab.research.google.com/github/matsunagalab/ColabBTR/blob/main/ColabBTR.ipynb) and select **Runtime → Run all** to test masked BTR on built-in AFM scans, or select **My .npy** in Step 1 to upload your own height array (`(H, W)` or `(frames, H, W)` in `nm`, fast-scan axis along columns, with exposed substrate for flattening).
- **Inspect interactively in a browser** — [**Open the interactive comparison**](https://matsunagalab.github.io/ColabBTR/media/gallery.html) to drag across the before/after scans and compare cross-sectional height profiles without running any code.

## Installation

Requires Python >= 3.9 and Git.

```bash
# Install as a Python library
python -m pip install git+https://github.com/matsunagalab/ColabBTR
```

To run the notebooks and bundled examples locally with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/matsunagalab/ColabBTR.git
cd ColabBTR
uv sync --group notebook
uv run jupyter notebook ColabBTR.ipynb
```

## Python Quick Start

```python
import numpy as np
import torch
from colabbtr.preprocess import flatten_frames
from colabbtr.morphology import masked_pixel_btr, ierosion

# 1. Load raw AFM height frames: shape (n_frames, H, W), fast-scan axis along columns (W)
with np.load("data/afm/knot.npz") as scan:
    raw = scan["raw_nm"][None]  # single frame -> (1, H, W) in nm

# 2. Subtract RANSAC substrate plane tilt and per-line median offsets
flat, substrate_masks, info = flatten_frames(raw)

# 3. Estimate the tip (parameter-free) and erode each frame to recover the surface
frames = torch.tensor(flat, dtype=torch.float32)  # use .to("cuda") or .to("mps") for GPU
tip, loss_history = masked_pixel_btr(frames, tip_size=(13, 13))
surfaces = torch.stack([ierosion(frame, tip) for frame in frames])
```

### Key API & Conventions

- **Array shapes & axes**:
  - `flatten_frames` and `masked_pixel_btr` take a 3D stack `(n_frames, H, W)` (wrap a single 2D scan `(H, W)` as `raw[None]`). All frames in the stack contribute to fitting a single shared tip.
  - The last axis (`W`, columns) is the **fast-scan direction**.
  - `ierosion(image, tip)` and `idilation(surface, tip)` operate on a **single 2D frame** `(H, W)` and a 2D `tip` `(kh, kw)`.
- **Units & preprocessing**:
  - `flatten_frames(frames, thr=None)` fits a plane by RANSAC to exposed substrate pixels and aligns scan lines so the substrate sits at `0`. Its default inlier threshold assumes heights in **`nm`** (pass `thr` explicitly for other units).
  - `masked_pixel_btr` scales its optimizer step size automatically from the image feature height, so `tip` and eroded `surfaces` preserve whatever height unit `frames` uses.
- **Tip shape & options**:
  - `tip_size=(kh, kw)` sets the tip grid dimensions in pixels (odd integers large enough to cover the probe footprint at your pixel pitch; rectangular tips are supported).
  - The returned `tip` is non-positive (`tip <= 0`) with its apex at `0.0`.
  - For noise correlated along the fast-scan line, pass `scan_mask=1` (or higher) to `masked_pixel_btr` so immediate horizontal neighbors of each masked pixel are also withheld.
  - Mask cycling is deterministic (two runs on the same input produce the exact same tip) and stops automatically when smoothed loss converges.
- **Device & dtype**:
  - Computations run on the device (`cpu`, `cuda`, `mps`) and floating-point dtype of `frames`, returning tensors on the same device.
- **Additional utilities in `colabbtr.morphology`**:
  - Differentiable BTR (2023 workflow): `differentiable_btr(images, tip_size, nepoch=100, lr=0.1, weight_decay=0.0)` and `cross_validate_lambda(images, tip_size, ...)`.
  - Synthetic AFM simulation from PDB structures: `load_pdb_ca`, `define_tip`, `surfing_supersampled`, and `afmize_supersampled`.

## Notebooks

| Notebook | Description |
| --- | --- |
| [**ColabBTR.ipynb**](ColabBTR.ipynb) | Parameter-free masked BTR and erosion on real AFM scans or your own `.npy` data. |
| [DifferentiableBTR.ipynb](DifferentiableBTR.ipynb) | Earlier differentiable BTR workflow (2023) with denoising, cross-validation, and export. |
| [dilation.ipynb](dilation.ipynb) | Simulate how an AFM tip images a protein structure from a PDB file. |
| [simulation_on_stage.ipynb](simulation_on_stage.ipynb) | Molecular dynamics of molecules on an AFM stage with OpenMM. |
| [development.ipynb](development.ipynb) | Interactive inspection of morphological dilation and erosion operations. |

<details>
<summary>Tests and synthetic benchmark</summary>

Synthetic ground-truth datasets are included in [`data/single_tip/`](data/single_tip/), [`data/double_tip/`](data/double_tip/), and [`data/mixed_tip/`](data/mixed_tip/). [`benchmarks/`](benchmarks/) evaluates tip reconstruction across structures, tip shapes, noise levels, and seeds.

```bash
uv run --group dev pytest tests/ -v
uv run --group dev python tests/visualize.py
uv run --group benchmark python benchmarks/prepare.py
uv run --group benchmark python benchmarks/evaluate.py --quick
uv run --group benchmark python benchmarks/evaluate.py
uv run --group benchmark python benchmarks/report.py
```

Outputs are written to `benchmark_results/`. Use a GPU for the full benchmark sweep.

</details>

## Citation & Credits

- **Masked BTR (preprint)** · Y. Matsunaga, S. Shiga, N. Kodera, R. Maejima, and K. Nakamura, "[Tuning-free blind tip reconstruction for noisy atomic force microscopy images](https://www.biorxiv.org/content/10.64898/2026.12.18.775404v1)," *bioRxiv* 2026.12.18.775404 (2026).
- **Differentiable BTR** · Y. Matsunaga, S. Fuchigami, T. Ogane, and S. Takada, "[End-to-end differentiable blind tip reconstruction for noisy atomic force microscopy images](https://doi.org/10.1038/s41598-022-27057-2)," *Scientific Reports* **13**, 129 (2023).
- **AFM datasets** · Adapted from [Gamill et al.](https://doi.org/10.15131/shef.data.27143238.v1) and [Pothineni, Barner & Keller](https://doi.org/10.5281/zenodo.14275812) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([details](data/afm/); [earlier DNA origami tiles](data/dna_origami/)).
- **Video audio** · Music by [Sascha Ende](https://ende.app/) (*Happy Beats / Business Moves, Vol. 10*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); sound effects by [Kenney](https://kenney.nl/) (CC0).

[MIT License](LICENSE) · [Issues & Questions](https://github.com/matsunagalab/ColabBTR/issues)
