"""
Background estimators, the tissue slab, the field regime and cell-body masks.

The measurement model (``docs/MEASUREMENT.md`` Section 1) writes a voxel as

    I = o (camera) + h (optical floor, per plane) + t (tissue floor) + signal.

This module estimates ``o`` and ``o + h`` from the image itself; ``t`` needs a
biologically negative population and is estimated downstream from the plate map.
Each estimate records the estimator that produced it, because which one was
available is part of how a number should be read.

Offset ``o`` (per channel)
    1. dark frame (``measurement.background.dark_frame``, optional),
    2. 0.5th percentile of the empty planes outside the tissue slab (≥ 2 planes),
    3. 0.5th percentile of the whole image, flagged ``upper_bound`` when the field
       is confluent (every pixel may then be inside cells).

Floor ``o + h`` (per channel and plane)
    1. median of **cell-free** pixels: farther than ``free_distance_um`` from the
       (x, y) footprint of every nucleus, in connected regions of at least
       ``min_free_region_um2``, at least ``min_free_px`` of them. Not eligible in a
       confluent field, where such pixels still lie inside cells.
    2. median of the empty planes outside the slab (offset plus haze, no tissue),
    3. the offset.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

REGIMES = ("sparse", "mixed", "confluent")


# ---------------------------------------------------------------------------
# Tissue slab
# ---------------------------------------------------------------------------

def slab_from_masks(labels: np.ndarray, frac: float = 0.25) -> tuple[int, int]:
    """Contiguous planes from the first to the last whose nuclear coverage is at
    least *frac* of the best-covered plane. 2-D → (0, 0)."""
    if labels.shape[0] == 1:
        return 0, 0
    cover = (labels > 0).mean(axis=(1, 2))
    if cover.max() <= 0:
        return 0, labels.shape[0] - 1
    ok = np.nonzero(cover >= frac * cover.max())[0]
    return int(ok.min()), int(ok.max())


def slab_from_dapi(dapi: np.ndarray, frac: float = 0.15, margin: int = 2) -> tuple[int, int]:
    """Planes whose DAPI 99th percentile clears *frac* of the range between the
    darkest and brightest plane, plus *margin* planes each side (the rule used
    to trim empty planes before 3-D segmentation). For 2-D runs on z-stacks,
    where no 3-D masks exist."""
    p99 = np.percentile(dapi.reshape(dapi.shape[0], -1), 99, axis=1)
    lo, hi = p99.min(), p99.max()
    ok = np.nonzero(p99 >= lo + frac * (hi - lo))[0]
    if ok.size == 0:
        return 0, dapi.shape[0] - 1
    return max(0, int(ok.min()) - margin), min(dapi.shape[0] - 1, int(ok.max()) + margin)


def empty_planes(n_z: int, slab: tuple[int, int], gap: int = 2, dapi: np.ndarray | None = None,
                 max_rel_spread: float = 0.05) -> np.ndarray:
    """Planes that hold no tissue: outside the slab by more than *gap* planes and,
    when *dapi* is given, flat in the nuclear stain.

    No nucleus in a plane is not enough: axial blur carries tissue light several
    planes beyond the last nucleus. On a stack trimmed to a 2-plane margin
    (AW65, 1 µm steps) the planes just outside the nuclei still had a DAPI
    spread (99th − 1st percentile) of 8–35 % of the brightest plane's, and
    b-catenin 200 counts above the offset. A plane counts as empty only when its
    DAPI spread is at most *max_rel_spread* of the brightest plane's (truly empty
    planes of an untrimmed E3 stack: 0.7–4 %). The 1st percentile, not the
    median, is the low end, because in dense tissue the median itself can sit
    on a nucleus.
    """
    z = np.arange(n_z)
    out = z[(z < slab[0] - gap) | (z > slab[1] + gap)]
    if dapi is not None and out.size:
        sub = dapi[:, ::4, ::4].reshape(n_z, -1).astype(np.float64)
        spread = np.percentile(sub, 99, axis=1) - np.percentile(sub, 1, axis=1)
        top = spread.max()
        if top > 0:
            out = out[spread[out] <= max_rel_spread * top]
    return out


# ---------------------------------------------------------------------------
# Regime and cell-free pixels
# ---------------------------------------------------------------------------

def footprint_distance_um(labels: np.ndarray, slab: tuple[int, int], px_um: float) -> np.ndarray:
    """(Y, X) distance in µm to the nearest pixel covered by any nucleus in the slab."""
    fp = (labels[slab[0]:slab[1] + 1] > 0).any(axis=0)
    if not fp.any():
        return np.full(fp.shape, np.inf)
    return ndi.distance_transform_edt(~fp) * px_um


def classify_regime(dist_um: np.ndarray, near_um: float = 10.0,
                    sparse_min: float = 0.15, confluent_max: float = 0.02) -> tuple[str, float]:
    """Field regime from the share of pixels farther than *near_um* from any nucleus.

    Cut-offs are provisional (MEASUREMENT.md Section 5.2).
    """
    free = float(np.mean(dist_um > near_um))
    if free >= sparse_min:
        return "sparse", free
    if free < confluent_max:
        return "confluent", free
    return "mixed", free


def cell_free_mask(dist_um: np.ndarray, free_distance_um: float, min_region_px: int) -> np.ndarray:
    """Pixels farther than *free_distance_um* from every nucleus, in regions ≥ *min_region_px*."""
    m = dist_um > free_distance_um
    if not m.any() or min_region_px <= 1:
        return m
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_region_px
    keep[0] = False
    return keep[lab]


def robust_sd(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


# ---------------------------------------------------------------------------
# Offset and floor
# ---------------------------------------------------------------------------

def dark_frame_offsets(path, n_channels: int) -> dict[int, float] | None:
    """Per-channel median of a dark frame (C, Y, X) or one value for all (Y, X)."""
    if not path:
        return None
    import tifffile
    arr = np.asarray(tifffile.imread(path), np.float64)
    if arr.ndim == 3 and arr.shape[0] == n_channels:
        return {c: float(np.median(arr[c])) for c in range(n_channels)}
    v = float(np.median(arr))
    return {c: v for c in range(n_channels)}


def estimate_offset(img: np.ndarray, empty: np.ndarray, regime: str,
                    dark: float | None = None) -> dict:
    """Camera offset of one channel, with the estimator used."""
    if dark is not None:
        return {"value": float(dark), "estimator": "dark_frame", "upper_bound": False}
    if empty.size >= 2:
        return {"value": float(np.percentile(img[empty], 0.5)), "estimator": "empty_planes",
                "upper_bound": False}
    return {"value": float(np.percentile(img, 0.5)), "estimator": "image_p0.5",
            "upper_bound": regime == "confluent"}


def estimate_floor(img: np.ndarray, free: np.ndarray, empty: np.ndarray, offset: float,
                   regime: str, min_free_px: int) -> dict:
    """Floor ``o + h`` of one channel, per plane, with the estimator used per plane.

    Returns ``{"value": [per plane], "spread": [per plane], "estimator": [per plane],
    "n_px": [per plane]}``.
    """
    n_z = img.shape[0]
    vals, spreads, est, npx = [], [], [], []
    free_ok = regime != "confluent" and int(free.sum()) >= min_free_px
    empty_val = empty_sd = None
    if empty.size >= 2:
        e = img[empty]
        empty_val, empty_sd = float(np.median(e)), robust_sd(e[:, ::4, ::4])
    for z in range(n_z):
        if free_ok:
            px = img[z][free]
            vals.append(float(np.median(px)))
            spreads.append(robust_sd(px))
            est.append("cell_free")
            npx.append(int(px.size))
        elif empty_val is not None:
            vals.append(empty_val)
            spreads.append(empty_sd)
            est.append("empty_planes")
            npx.append(int(empty.size * img.shape[1] * img.shape[2]))
        else:
            vals.append(float(offset))
            spreads.append(float("nan"))
            est.append("offset")
            npx.append(0)
    return {"value": vals, "spread": spreads, "estimator": est, "n_px": npx}


# ---------------------------------------------------------------------------
# Cell-body mask
# ---------------------------------------------------------------------------

def body_mask(img: np.ndarray, free: np.ndarray, slab: tuple[int, int], regime: str,
              min_free_px: int, k: float, sigma_px: float = 1.0) -> tuple[np.ndarray, dict]:
    """Voxels clearly above the local free level in a cell-filling channel.

    Reference pixels are the cell-free pixels of each plane when the field
    allows it, otherwise the dimmest 2 % of the slab (confluent tissue, where
    the gaps between cells are the only near-free pixels). A voxel is body when
    its in-plane Gaussian-smoothed value exceeds ``median(ref) + k · robust SD(ref)``
    (the SD floored at one camera count, so a noise-free reference cannot put the
    threshold exactly on the floor).
    """
    sm = ndi.gaussian_filter(img.astype(np.float32), sigma=(0, sigma_px, sigma_px))
    out = np.zeros(img.shape, bool)
    info = {"reference": None, "threshold": []}
    use_free = regime != "confluent" and int(free.sum()) >= min_free_px
    if use_free:
        info["reference"] = "cell_free"
        for z in range(img.shape[0]):
            ref = img[z][free]
            thr = float(np.median(ref) + k * max(robust_sd(ref), 1.0))
            out[z] = sm[z] > thr
            info["threshold"].append(thr)
    else:
        info["reference"] = "dimmest_2pct_of_slab"
        slab_vals = img[slab[0]:slab[1] + 1]
        cut = np.percentile(slab_vals, 2)
        ref = slab_vals[slab_vals <= cut]
        thr = float(np.median(ref) + k * max(robust_sd(ref), 1.0))
        out = sm > thr
        info["threshold"] = [thr] * img.shape[0]
    return out, info


__all__ = ["REGIMES", "slab_from_masks", "slab_from_dapi", "empty_planes", "footprint_distance_um",
           "classify_regime", "cell_free_mask", "robust_sd", "dark_frame_offsets",
           "estimate_offset", "estimate_floor", "body_mask"]
