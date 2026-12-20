<h1 align="center">ColabBTR</h1>

<p align="center">
  <strong>Reduce tip broadening in AFM images with masked BTR and erosion.</strong><br>
  Masked blind tip reconstruction in PyTorch · Runs on a CPU or a GPU
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/matsunagalab/ColabBTR/blob/main/ColabBTR.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the masked BTR demo in Google Colab"></a>
  &nbsp; <a href="docs/media/masked-btr.mp4">▶ Watch with sound · 19 s</a>
  &nbsp; · &nbsp; <a href="ColabBTR.ipynb">View the results</a>
</p>

[![Reduce tip broadening. After masked BTR and erosion, the median apparent width in the marked region of a knotted DNA scan changes from 5.73 to 3.24 nm.](docs/media/masked-btr.gif)](docs/media/masked-btr.mp4)

## How much does the apparent width change?

In the example above, the apparent width of a DNA strand drops from **5.73 to 3.24 nm** in the marked region. The maximum height in the scan also drops, from **3.41 to 2.73 nm**.

An atomic force microscope (AFM) can make narrow features look wider because its tip has a finite width. To reduce this broadening, ColabBTR estimates the tip from the scan itself using **masked blind tip reconstruction (BTR)**. It then uses the fitted tip for **morphological erosion** to estimate the sample surface.

[**Open in Colab**](https://colab.research.google.com/github/matsunagalab/ColabBTR/blob/main/ColabBTR.ipynb) and choose **Runtime → Run all**. Compare the flattened scan (left) with the surface estimate (right) on the same height scale. Use the height profiles to compare widths and peak heights.

![Flattened scans and surface estimates for knotted DNA and DNA origami triangles. In both examples, the selected features are narrower and the maximum height is lower after erosion.](docs/media/results.png)

| Choose a scan in step 1 | Feature measured for width | Apparent width¹ | Maximum height |
| --- | --- | ---: | ---: |
| **Knotted DNA** | Diagonal strand left of center | 5.73 → 3.24 nm | 3.41 → 2.73 nm |
| **DNA origami triangles** | Left side of the triangle just right of center | 25.81 → 17.61 nm | 2.46 → 2.12 nm |

¹ Median horizontal width at half maximum in a [selected region](data/afm/#reading-the-profiles). An overly broad tip estimate can lower peaks. Narrowing alone cannot establish the true diameter or a gain in resolution.

**Try it without running code** · [Download the interactive comparison](https://github.com/matsunagalab/ColabBTR/raw/refs/heads/main/docs/media/gallery.html) and open the HTML file in a browser. Drag across the image to compare contours, then move the scan line to explore the height profiles.

<sub>AFM data adapted from [Gamill et al.](https://doi.org/10.15131/shef.data.27143238.v1) and [Pothineni, Barner & Keller](https://doi.org/10.5281/zenodo.14275812) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Sources and extraction](data/afm/) · [Third example with a DNA minicircle](data/afm/#dna-minicircle)</sub>

## Why hide pixels?

How can a scan tell us about the tip that made it? **Masked BTR** tests how well a candidate tip predicts measurements withheld from the scan.

1. **Hide** one pixel per 8 × 8 block. Move the mask until every pixel has had a turn.
2. **Predict** the hidden heights from the visible neighbors by eroding and then dilating with a trial tip.
3. **Score** only the hidden pixels. Subtract the mean residual, then use the mean squared error to update the tip heights.

The tip cannot use a hidden pixel's own measurement to predict it. The optimizer sets its initial step size from the image heights and stops when the smoothed loss stops improving or it reaches the epoch limit. You choose the tip window. There is no neural network or regularization sweep.

**Read the results as estimates.** The real probe shape is unknown. Erosion with the fitted tip estimates the surface consistent with the scan. Features the probe never reached remain uncertain. The fitting region, correlated scan noise and a changing tip can all affect the result.

## Use your own scan

In the [notebook](ColabBTR.ipynb), choose **My .npy** in step 1 and run all again. Supply raw heights in nm as a single image or a stack of shape `(frames, rows, columns)`. The fast scan runs along columns. Start with a small image that includes sharp features and enough exposed substrate for flattening. All frames contribute to the fit and must share one tip and pixel size. Select **Download** in the last cell to save your results.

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

with np.load("data/afm/knot.npz") as scan:
    raw = scan["raw_nm"][None]  # one frame
flat, _, _ = flatten_frames(raw)
frames = torch.tensor(flat, dtype=torch.float32)
tip, loss = masked_pixel_btr(frames, tip_size=(13, 13))
surface = ierosion(frames[0], tip)
```

The fit runs on the device that holds the frames. To use a GPU, move them there first: `frames = frames.to("cuda")`. The tip and the surface come back on the same device.

The tip apex is at zero. The tip and surface retain the input height units. The 13 × 13 window belongs to this example. Choose a window large enough for the probe footprint at your pixel pitch. For noise correlated along the fast scan, `scan_mask=1` also hides the immediate neighbors on that line.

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
| [**ColabBTR**](ColabBTR.ipynb) | Run masked BTR on knotted DNA, origami triangles or your own NumPy data. |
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
- **Data and visualizations** · [Knotted DNA](https://doi.org/10.15131/shef.data.27143238.v1) and [origami triangles](https://doi.org/10.5281/zenodo.14275812), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We cropped and flattened scans and visualized heights, masks and estimates. [Data credits](data/afm/) · [Earlier DNA tiles example data](data/dna_origami/)
- **Film** · Music by [Sascha Ende](https://ende.app/), *Happy Beats / Business Moves, Vol. 10* (excerpt and fade), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sound effects by [Kenney](https://kenney.nl/), CC0.

[MIT license for code](LICENSE) · [Ask a question or report an issue](https://github.com/matsunagalab/ColabBTR/issues)
