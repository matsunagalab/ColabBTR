"""Extract the three demo frames from George Heath's original ARIS file."""
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np

source = Path(sys.argv[1])
if hashlib.md5(source.read_bytes()).hexdigest() != "6d5821fa17dbc2014d58256db5d568b5":
    raise ValueError("Expected 00T2_P3_0000.ARIS from Zenodo record 10670413")

with h5py.File(source, "r") as scan:
    channel = "Channels/HeightTrace/ImageDims"
    assert scan[f"DataSetInfo/Global/{channel}"].attrs["DataUnits"] == "m"
    heights = []
    for i in (31, 32, 33):
        # The scan size changes during this movie. Use the per-frame override.
        dims = scan[f"DataSetInfo/Frames/Frame {i}/{channel}"]
        np.testing.assert_allclose(dims.attrs["DimScaling"][:, 1] * 1e9, [300, 300])
        heights.append(scan[f"DataSet/Resolution 0/Frame {i}/HeightTrace/Image"][:])

frames = np.stack(heights) * np.float32(1e9)
assert frames.shape == (3, 256, 256) and np.isfinite(frames).all()
np.save(Path(__file__).with_name("height_nm.npy"), frames)
