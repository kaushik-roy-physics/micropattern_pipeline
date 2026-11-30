"""
Small bright spots and large bright debris (MEASUREMENT.md Section 5.3).

Detection only. Whether spots are *removed* is decided downstream, per marker,
from the negative controls and a condition-dependence test, because a bright
spot can be a nonspecific antibody aggregate (remove) or real biology such as a
cNODAL vesicle (keep). To make that later decision possible without re-reading
images, every candidate is stored with its contribution to every compartment of
every nucleus it touches; a spot-free mean is then

    (sum − Σ spot sums) / (n − Σ spot voxels)

over the spots whose peak score clears the chosen threshold.

Detection, per channel:
  1. white top-hat in each plane (disk of radius ``spot_radius_um``), which keeps
     structures smaller than the disk and removes the smooth cytoplasm under them;
  2. a robust z-score against the top-hat values of tissue voxels (nuclei plus
     territories, inside the slab): ``(th − median) / (1.4826 · MAD)``;
  3. candidate voxels at z ≥ ``spot_k_min``, joined into 3-D connected components;
  4. components up to ``spot_max_um3`` are spots; larger ones are debris.

The candidate threshold is deliberately low (default 5): the final threshold is
set downstream from the negative wells (``spot_negative_rate``), and only
candidates above it are ever removed.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .backgrounds import robust_sd


def _disk(r: int) -> np.ndarray:
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (yy * yy + xx * xx) <= r * r


def tophat_score(img: np.ndarray, tissue: np.ndarray, radius_px: int) -> tuple[np.ndarray, dict]:
    """Per-voxel robust z-score of the in-plane white top-hat."""
    fp = _disk(max(1, radius_px))
    th = np.empty(img.shape, np.float32)
    for z in range(img.shape[0]):
        th[z] = ndi.white_tophat(img[z].astype(np.float32), footprint=fp)
    ref = th[tissue] if tissue.any() else th.ravel()
    if ref.size > 2_000_000:
        ref = ref[:: ref.size // 2_000_000]
    med, sd = float(np.median(ref)), robust_sd(ref)
    if not np.isfinite(sd) or sd <= 0:
        sd = float(np.std(ref)) or 1.0
    return (th - med) / sd, {"tophat_median": med, "tophat_robust_sd": sd}


def detect(img: np.ndarray, score: np.ndarray, k_min: float, max_vox: int,
           owner: np.ndarray) -> tuple[list, list, np.ndarray]:
    """Spots, debris objects, and a label map of the spots (0 elsewhere).

    *owner* maps each voxel to the nucleus whose nucleus-plus-territory contains
    it (0 outside every territory); a spot's owner is the label at its peak.
    """
    cand = score >= k_min
    lab, n = ndi.label(cand, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return [], [], np.zeros(img.shape, np.int32)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    idx = np.arange(1, n + 1)
    peak_pos = ndi.maximum_position(score, lab, idx)
    peak_score = ndi.maximum(score, lab, idx)
    peak_val = ndi.maximum(img, lab, idx)
    spots, debris = [], []
    is_spot = np.zeros(n + 1, bool)
    for i, (pos, ps, pv) in enumerate(zip(peak_pos, peak_score, peak_val), start=1):
        rec = {"id": i, "z": int(pos[0]), "y": int(pos[1]), "x": int(pos[2]),
               "n_vox": int(sizes[i]), "peak_score": float(ps), "peak_value": float(pv),
               "owner": int(owner[pos])}
        if sizes[i] <= max_vox:
            spots.append(rec)
            is_spot[i] = True
        else:
            debris.append(rec)
    spot_map = np.where(is_spot[lab], lab, 0).astype(np.int32)
    return spots, debris, spot_map


def contributions(spot_map: np.ndarray, img: np.ndarray, comp: np.ndarray, cname: str) -> list[dict]:
    """Voxel count and intensity sum of every spot inside every (compartment, label)."""
    vox = (spot_map > 0) & (comp > 0)
    if not vox.any():
        return []
    sid = spot_map[vox].astype(np.int64)
    cl = comp[vox].astype(np.int64)
    base = int(cl.max()) + 1
    uk, inv = np.unique(sid * base + cl, return_inverse=True)
    cnt = np.bincount(inv)
    sm = np.bincount(inv, weights=img[vox].astype(np.float64))
    return [{"id": int(k // base), "compartment": cname, "label": int(k % base),
             "n_vox": int(c), "sum": float(v)} for k, c, v in zip(uk, cnt, sm)]


__all__ = ["tophat_score", "detect", "contributions"]
