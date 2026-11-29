"""Flattening of raw AFM frames before tip reconstruction.

1. Plane tilt: a plane is fitted by RANSAC to the substrate of each frame and subtracted.
2. Line offsets: for each scan line, the median of its substrate pixels is subtracted.

The substrate is whatever RANSAC keeps as inliers; molecules are outliers.
"""
import numpy as np


def ransac_plane(z, thr, n_iter=300, max_slope=0.2, rng=None):
    """
    Fit z = a*x + b*y + c to the largest set of pixels within thr of a plane
        Input: z (array of size (height, width))
               thr (float) inlier half-width, in the unit of z
               n_iter (int) number of random three-pixel planes
               max_slope (float) planes steeper than this (z unit per pixel) are rejected
               rng (numpy Generator)
        Output: plane (array like z), inlier mask (bool array like z), coefficients (a, b, c)
    """
    rng = rng or np.random.default_rng(0)
    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w]
    X = np.stack([xx.ravel(), yy.ravel(), np.ones(h * w)], 1).astype(float)
    zz = z.ravel()
    best = None
    for _ in range(n_iter):
        idx = rng.choice(h * w, 3, replace=False)
        try:
            coef = np.linalg.solve(X[idx], zz[idx])
        except np.linalg.LinAlgError:
            continue
        if abs(coef[0]) > max_slope or abs(coef[1]) > max_slope:
            continue
        inl = np.abs(X @ coef - zz) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        raise ValueError("RANSAC found no plane; check thr and max_slope")
    for _ in range(3):  # refine by least squares on the inliers
        coef, *_ = np.linalg.lstsq(X[best], zz[best], rcond=None)
        best = np.abs(X @ coef - zz) < thr
    return (X @ coef).reshape(h, w), best.reshape(h, w), coef


def flatten_frames(frames, thr=None, min_line=15, seed=0):
    """
    Remove the plane tilt and the line offsets of AFM frames
        Input: frames (array of size (nframe, height, width)); the fast-scan axis is the last one
               thr (float) inlier half-width. Default: twice a robust noise estimate from the
                   differences of horizontal neighbours, and at least 0.3 (nm)
               min_line (int) a scan line needs this many substrate pixels for its own offset;
                   otherwise it is aligned to the neighbouring lines
               seed (int)
        Output: flattened frames, substrate masks, info (list of dict, one per frame)
    """
    rng = np.random.default_rng(seed)
    frames = np.asarray(frames)
    out = np.empty(frames.shape, dtype=np.float64)
    masks = np.zeros(frames.shape, bool)
    info = []
    for t, z in enumerate(frames.astype(np.float64)):
        d = np.diff(z, axis=1)
        sig = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
        th = thr if thr is not None else max(2.0 * sig, 0.3)
        plane, inl, coef = ransac_plane(z, th, rng=rng)
        f = z - plane
        off = np.zeros(z.shape[0])
        n_ok = 0
        for r in range(z.shape[0]):
            if inl[r].sum() >= min_line:
                off[r] = np.median(f[r][inl[r]])
                n_ok += 1
        f = f - off[:, None]
        fixed = 0
        for r in range(z.shape[0]):
            if inl[r].sum() < min_line:
                nb = [q for q in (r - 1, r + 1) if 0 <= q < z.shape[0] and inl[q].sum() >= min_line]
                if not nb:
                    continue
                ok = np.all([inl[q] for q in nb], 0)
                ref = np.mean([f[q] for q in nb], 0)
                if ok.sum() >= min_line:
                    o = np.median((f[r] - ref)[ok])
                    f[r] -= o
                    off[r] += o
                    fixed += 1
                    inl[r] = ok & (np.abs(f[r] - ref) < th)
        out[t] = f
        masks[t] = inl
        info.append(dict(sigma=sig, thr=th, ax=coef[0], ay=coef[1], inlier=inl.mean(),
                         lines=n_ok + fixed, off_std=off.std()))
    return out, masks, info
