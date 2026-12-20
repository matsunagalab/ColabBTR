# Real AFM scans for masked BTR

Each file contains a single rectangular crop of measured heights in nm. The [notebook](../../ColabBTR.ipynb) reads the small extracts directly. The original archives and AFMReader are only needed to repeat the extraction.

## Knotted DNA

[Max Gamill et al., *DNA knots, catenanes, and replication intermediates via high-resolution AFM*](https://doi.org/10.15131/shef.data.27143238.v1), University of Sheffield (2025), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Archive `Under or over paper data.zip`
- Member `Under or over paper data/Example topostats data/20220606_5NTWIST_5ng_imagedin3mmnicl23.0_00029.spm`
- SHA-256 of the SPM file `c6a965955fb4a3af4b3e25d4de3c6c11568f9ee8c0798464b1ad60f03a1e2fb0`
- [knot.npz](knot.npz) · Height Sensor · 128 × 128 pixels · 0.5859375 nm/px · 13 × 13 tip

## DNA origami triangles

[Bhanu Pothineni, Jörg Barner & Adrian Keller, *High-speed atomic force microscopy images of DNA origami triangles adsorbing at mica surfaces*](https://doi.org/10.5281/zenodo.14275812), Zenodo (2024), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Archive `4nM.zip`
- Member `imaging-11.51.55.653/save-2023.11.07-11.53.07.799.jpk`
- SHA-256 of the JPK file `cd5280da40b2cb07c1b23282506c614a8be50e8de165a0024795fd6f098c76c1`
- [triangles.npz](triangles.npz) · height_trace · 96 × 96 pixels · 5 nm/px · 7 × 7 tip

## Check the extracts

Use AFMReader 0.0.8 with its default orientation. Place the two microscope files beside the extracts and run the following Python snippet. The slices use zero-based row and column indices, with the stop excluded.

```python
import numpy as np
from AFMReader.spm import load_spm
from AFMReader.jpk import load_jpk

knot = load_spm("20220606_5NTWIST_5ng_imagedin3mmnicl23.0_00029.spm", "Height Sensor")
triangles = load_jpk("save-2023.11.07-11.53.07.799.jpk", "height_trace")
np.testing.assert_array_equal(knot.image[270:398, 190:318], np.load("knot.npz")["raw_nm"])
np.testing.assert_array_equal(triangles.image[74:170, 36:132], np.load("triangles.npz")["raw_nm"])
```

We cropped the height arrays and added the sample label, crop origin, pixel pitch, tip window and display settings. The notebook removes tilt and scan-line offsets with `flatten_frames`, fits a separate tip to each entire crop with `masked_pixel_btr` and applies `ierosion` to the same flattened image. The figures, movie and [interactive viewer](https://matsunagalab.github.io/ColabBTR/media/gallery.html) visualize these measurements and estimates. Each pair shares a color scale, from −0.25 nm to 3.5 nm for the knot or 2.5 nm for the triangles. No added noise, simulated probe, sharpening filter or registration was used.

## Reading the profiles

| Scan | Rows | Columns | Median apparent FWHM (nm) | Maximum height in crop (nm) |
| --- | --- | --- | --- | --- |
| Knot | `58:69` | `30:66` | 5.73 → 3.24 | 3.41 → 2.73 |
| Triangles | `32:39` | `45:61` | 25.81 → 17.61 | 2.46 → 2.12 |

These illustrative intervals are relative to the cropped arrays. In each row we find the tallest peak inside the interval and linearly interpolate its two nearest half-height crossings relative to zero. We take the median horizontal distance across rows, separately for the scan and the eroded estimate. The [notebook](../../ColabBTR.ipynb) includes the calculation. CPU float32 results can vary slightly by environment.

The widths depend on sampling and orientation. In particular the triangles span only a few pixels across each edge. An overly broad tip apex can suppress peak heights. BTR leaves the absolute lateral tip position ambiguous, and these scans alone cannot determine true strand diameters, crossing order or reconstruction accuracy.

## DNA minicircle

Try a third scan using the public [TopoStats test image](https://github.com/AFM-SPM/TopoStats/blob/main/tests/resources/minicircle.spm). The image is hosted upstream. Use AFMReader 0.0.8 locally to prepare the file for **My .npy**.

```python
from pathlib import Path
from hashlib import sha256
from urllib.request import urlretrieve
import numpy as np
from AFMReader.spm import load_spm

url = "https://raw.githubusercontent.com/AFM-SPM/TopoStats/main/tests/resources/minicircle.spm"
urlretrieve(url, "minicircle.spm")
assert sha256(Path("minicircle.spm").read_bytes()).hexdigest() == "d662c5a4f18c8dc73572f33c3c999259ca1e1e5cc52d0e96d5d8af49ba1b63d5"
ring = load_spm("minicircle.spm", "Height Sensor")
np.save("my_scan.npy", ring.image[542:650, 801:909])
```

Upload `my_scan.npy` in Colab or save it beside the notebook locally. Keep the 11 × 11 tip window and follow the inside edge of the lower loop. The pixel pitch is 0.49400293 nm. The notebook displays horizontal positions in pixels for uploaded scans.
