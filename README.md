<h1 align="center">ColabBTR</h1>

<p align="center">
  <strong>Estimate the shape of an AFM tip from the scan itself.</strong><br>
  Masked blind tip reconstruction in PyTorch · Runs on a CPU
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/matsunagalab/ColabBTR/blob/main/ColabBTR.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the masked BTR demo in Google Colab"></a>
  &nbsp; <a href="docs/media/masked-btr.mp4">▶ Watch with sound · 19 s</a>
  &nbsp; · &nbsp; <a href="ColabBTR.ipynb">View the results</a>
</p>

[![Two specks below two DNA origami tiles become a fitting patch. Masked pixels move across it, a 3D tip estimate turns, and the scan and surface estimate appear side by side.](docs/media/masked-btr.gif)](docs/media/masked-btr.mp4)

## Two specks, one AFM tip

The two bright tiles are DNA origami. **Look down and to the left.** Those two tiny spots were scanned with the same probe. Can we use just that corner to estimate how the tip broadened the tiles?

[**Open the notebook**](https://colab.research.google.com/github/matsunagalab/ColabBTR/blob/main/ColabBTR.ipynb) and choose **Runtime → Run all**. Leave the defaults in place. The notebook loads three real atomic force microscopy (AFM) frames, fits the tip from a 56 × 56 pixel patch in each frame and applies it to the full scans. You can try it without uploading a file or choosing a regularization weight.

![Frame 31 and its surface estimate on the same height scale, with the fitted 9 × 9 tip on a separate scale](docs/media/results.png)

**Try this** · Follow the line through the lower tile in the notebook. Where do the edges move? Switch the frame selector to see whether the effect persists.

<sub>AFM data adapted from [George Heath, NanoLocz (Zenodo, v2)](https://doi.org/10.5281/zenodo.10670413) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Frames, units and extraction](data/dna_origami/README.md)</sub>

## Why hide pixels?

The width of an AFM feature depends on both the sample and the probe. To estimate the probe, **masked BTR** turns the scan into a prediction task.

1. **Hide** one pixel per 8 × 8 block. Move the mask until every pixel has had a turn.
2. **Predict** the hidden heights from the visible neighbors by eroding and then dilating with a trial tip.
3. **Score** only the hidden pixels. Subtract the mean residual, then use the mean squared error to update the tip heights.

The tip cannot use a hidden pixel's own measurement to predict it. The optimizer sets its initial step size from the image heights and stops when the smoothed loss stops improving or it reaches the epoch limit. You choose the tip window. There is no neural network or regularization sweep.

**Read the results as estimates.** The real probe shape is unknown. Erosion with the fitted tip estimates the surface consistent with the scan. Features the probe never reached remain uncertain. The fitting region, correlated scan noise and a changing tip can all affect the result.

## Use your own scan

In the [notebook](ColabBTR.ipynb), choose **My .npy** in step 1 and run all again. Supply raw heights in nm as a single image or a stack of shape `(frames, rows, columns)`. The fast scan runs along columns. The demo takes up to three frames and starts with a central patch. Check that the patch includes sharp features and the full frames have enough exposed substrate to flatten. Select **Download** in the last cell to take the tip, surfaces and loss history with you.

### Python quick start

```bash
git clone https://github.com/matsunagalab/ColabBTR.git
cd ColabBTR
uv sync --group notebook
uv run jupyter notebook ColabBTR.ipynb
```

From the repository root, the same fit takes a few lines.

```python
import numpy as np
import torch
from colabbtr.preprocess import flatten_frames
from colabbtr.morphology import masked_pixel_btr, ierosion

raw = np.load("data/dna_origami/height_nm.npy")
flat, _, _ = flatten_frames(raw)
frames = torch.tensor(flat, dtype=torch.float32)

# Fit on the two specks. Apply the tip to the entire first frame.
patches = frames[:, 164:220, 3:59].contiguous()
tip, loss = masked_pixel_btr(patches, tip_size=(9, 9))
surface = ierosion(frames[0], tip)
```

The tip apex is at zero. The tip and surface retain the input height units. The 9 × 9 window belongs to this example. Choose a window large enough for the probe footprint at your pixel pitch. For noise correlated along the fast scan, `scan_mask=1` also hides the immediate neighbors on that line.

<details>
<summary>Install just the library with pip</summary>

Python 3.9 or newer and Git are required.

```bash
python -m pip install git+https://github.com/matsunagalab/ColabBTR
```

The library install includes the morphology and preprocessing functions. Clone the repository for the notebooks and example files.

</details>

## Explore further

| Notebook | What you can do |
| --- | --- |
| [**ColabBTR**](ColabBTR.ipynb) | Run masked BTR on real DNA origami scans or your own NumPy data. |
| [Differentiable BTR](DifferentiableBTR.ipynb) | Use the 2023 workflow with file upload, optional denoising, cross-validation and export. |
| [Dilation](dilation.ipynb) | Simulate how an AFM tip images a protein structure. |
| [Simulation on stage](simulation_on_stage.ipynb) | Explore molecular dynamics on an AFM stage with OpenMM. |
| [Development](development.ipynb) | Inspect the underlying morphology operations. |

<details>
<summary>Check a known tip, run the tests or reproduce the synthetic benchmark</summary>

The [single-tip](data/single_tip/) and [double-tip](data/double_tip/) examples include simulated images, true surfaces and true tips. [Mixed-tip data](data/mixed_tip/) contains a subset of images. The separate [benchmark](benchmarks/) runs the reconstruction defined in [train.py](benchmarks/train.py) on 72 combinations of structures, tips, noise levels and seeds.

```bash
uv run --group dev pytest tests/ -v
uv run --group dev python tests/visualize.py
uv run --group benchmark python benchmarks/prepare.py
uv run --group benchmark python benchmarks/evaluate.py --quick
uv run --group benchmark python benchmarks/evaluate.py
uv run --group benchmark python benchmarks/report.py
```

The full sweep can take hours on CPU. Check GPU availability first and compare results only at the same supersampling factor. Outputs go to `benchmark_results/`.

</details>

## Credits

- **Earlier differentiable BTR method** · Y. Matsunaga, S. Fuchigami, T. Ogane and S. Takada. [End-to-end differentiable blind tip reconstruction for noisy atomic force microscopy images](https://doi.org/10.1038/s41598-022-27057-2). *Scientific Reports* **13**, 129 (2023).
- **Data and visualizations** · [George Heath, DNA Origami Raw AFM Data](https://doi.org/10.5281/zenodo.10670413), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected frames, converted units, flattened and cropped scans, and visualized masks and estimates.
- **Film** · Music by [Sascha Ende](https://ende.app/), *Happy Beats / Business Moves, Vol. 10* (excerpt and fade), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sound effects by [Kenney](https://kenney.nl/), CC0.

[MIT license for code](LICENSE) · [Ask a question or report an issue](https://github.com/matsunagalab/ColabBTR/issues)
