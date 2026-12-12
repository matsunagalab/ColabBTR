# DNA origami · three AFM frames

George Heath (2023), [DNA Origami Raw AFM Data – NanoLocz](https://doi.org/10.5281/zenodo.10670413), version 2, Zenodo. The source and this extract are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please keep the data credit when sharing derived images.

The scan was acquired on a Cypher VRS1250 AFM. The file `height_nm.npy` contains three full **HeightTrace** frames from [00T2_P3_0000.ARIS](https://zenodo.org/records/10670413/files/00T2_P3_0000.ARIS?download=1) in acquisition order. We selected the zero-based frame keys 31, 32 and 33 and converted heights from metres to nanometres. No resampling, filtering or flattening went into the file.

| Property | Value |
| --- | --- |
| NumPy shape | `(3, 256, 256)`, float32, frames × rows × columns |
| Scan size | 300 × 300 nm from each frame's `ImageDims/DimScaling` override |
| Pixel pitch | 300 / 256 = 1.171875 nm along both axes |
| Original file MD5 | `6d5821fa17dbc2014d58256db5d568b5` |

The global scan size in this movie differs from the size in these frames. The extraction script checks the per-frame values. To recreate the extract, download the linked ARIS file, install NumPy and h5py, then run the following from the project root.

```sh
python data/dna_origami/extract.py /path/to/00T2_P3_0000.ARIS
```

The [notebook](../../ColabBTR.ipynb) fits the background plane and scan-line offsets to each full frame. Only rows `164:220` and columns `3:59` of the flattened frames enter the tip fit. The figures and film show the flattened scan, a highlighted crop, a rendered tip estimate and/or an eroded surface estimate. The scan and surface share a display range of −0.3 to 4.4 nm. The line profile uses the unclipped heights.
