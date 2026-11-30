"""
Per-nucleus compartments: the voxel sets every channel is measured in.

Definitions are in ``docs/MEASUREMENT.md`` Section 3. Every operation here is
**in-plane**: a 3-D label volume is processed plane by plane, so a ring or a
territory never reaches a nucleus above or below its own, and erosions remove
the in-plane edge where nuclear and cytoplasmic light mix. A 2-D label image is
handled as a volume with one plane.

All functions take and return label volumes of shape (Z, Y, X): the value of a
voxel is the nucleus (label) it belongs to in that compartment, 0 elsewhere.
Statistics per label are computed by :func:`label_stats` with ``bincount``, so
no function loops over nuclei except :func:`cap_labels` and
:func:`stacked_fraction`, which loop over bounding boxes.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def as_volume(labels: np.ndarray) -> np.ndarray:
    """(Y, X) → (1, Y, X); (Z, Y, X) unchanged."""
    return labels[None] if labels.ndim == 2 else labels


def um_to_px(um: float, px_um: float) -> int:
    """Physical size → whole pixels (at least 0)."""
    return max(0, int(round(float(um) / float(px_um))))


# ---------------------------------------------------------------------------
# Nuclear compartments
# ---------------------------------------------------------------------------

def erode_inplane(labels: np.ndarray, e_px: int) -> np.ndarray:
    """Keep a voxel only if its whole (2e+1)² in-plane neighborhood is the same label.

    ``e_px = 0`` returns the labels unchanged. A nucleus too small to keep any
    voxel simply disappears from the result (its compartment value becomes NaN
    downstream); nothing is substituted silently.
    """
    if e_px <= 0:
        return labels.copy()
    fp = np.ones((1, 2 * e_px + 1, 2 * e_px + 1), bool)
    same = ndi.minimum_filter(labels, footprint=fp, mode="constant", cval=0) == \
        ndi.maximum_filter(labels, footprint=fp, mode="constant", cval=0)
    return np.where(same & (labels > 0), labels, 0)


def rim(labels: np.ndarray) -> np.ndarray:
    """The outermost one-pixel in-plane shell of every nucleus."""
    core1 = erode_inplane(labels, 1)
    return np.where((labels > 0) & (core1 == 0), labels, 0)


def label_z_extent(labels: np.ndarray, n_max: int) -> tuple[np.ndarray, np.ndarray]:
    """First and last plane of every label (index = label id; −1 when absent)."""
    zmin = np.full(n_max + 1, -1, np.int64)
    zmax = np.full(n_max + 1, -1, np.int64)
    for z in range(labels.shape[0]):
        present = np.unique(labels[z])
        present = present[present > 0]
        if present.size:
            first = zmin[present] < 0
            zmin[present[first]] = z
            zmax[present] = z
    return zmin, zmax


def drop_top_bottom(core: np.ndarray, labels: np.ndarray, min_planes: int = 5) -> np.ndarray:
    """``corezt``: *core* without the top and bottom plane of each nucleus.

    The planes are those of the nucleus itself (*labels*), not of the eroded
    core. Nuclei spanning fewer than *min_planes* planes get no corezt (it would
    leave fewer than three planes, and the readout would no longer be clear of
    the apical and basal membranes it exists to avoid).
    """
    n_max = int(labels.max())
    zmin, zmax = label_z_extent(labels, n_max)
    n_planes = np.where(zmin >= 0, zmax - zmin + 1, 0)
    out = core.copy()
    z_idx = np.arange(labels.shape[0])[:, None, None]
    lab = core
    ok = n_planes[lab] >= min_planes
    edge = (z_idx == zmin[lab]) | (z_idx == zmax[lab])
    out[(lab > 0) & (edge | ~ok)] = 0
    return out


# ---------------------------------------------------------------------------
# Compartments outside the nucleus (grown plane by plane)
# ---------------------------------------------------------------------------

def _expand(plane: np.ndarray, px: int) -> np.ndarray:
    from skimage.segmentation import expand_labels
    if px <= 0 or not plane.any():
        return plane
    return expand_labels(plane, px)


def ring(labels: np.ndarray, inner_px: int, outer_px: int) -> np.ndarray:
    """Band *inner_px*–*outer_px* outside every nucleus, split between neighbors.

    ``expand_labels`` stops where two growing labels meet, so no pixel is shared
    and a ring never enters another nucleus. Grown within each plane.
    """
    out = np.zeros_like(labels)
    for z in range(labels.shape[0]):
        plane = labels[z]
        if not plane.any():
            continue
        grown_out = _expand(plane, outer_px)
        grown_in = _expand(plane, inner_px) if inner_px > 0 else plane
        out[z] = np.where(grown_in == 0, grown_out, 0)
    return out


def territory(labels: np.ndarray, max_px: int) -> np.ndarray:
    """Each nucleus's in-plane Voronoi territory up to *max_px*, nucleus excluded.

    In confluent tissue growth stops at the midline between neighbors, so this
    is the cell's cytoplasmic share of the plane; in sparse cells it stops at
    *max_px*. Combined with a cell-body mask it gives the cytoplasm volume per
    cell, the quantity that separates per-cell content from concentration.
    """
    out = np.zeros_like(labels)
    for z in range(labels.shape[0]):
        plane = labels[z]
        if plane.any():
            grown = _expand(plane, max_px)
            out[z] = np.where(plane == 0, grown, 0)
    return out


def cap_labels(labels: np.ndarray, n_planes: int = 2) -> np.ndarray:
    """Voxels in the *n_planes* planes directly above and below each nucleus,
    inside its (x, y) footprint and outside every nucleus.

    Samples the apical and basal membrane over a flat nucleus: the axial
    leakage diagnostic of MEASUREMENT.md Section 8.2. Where two caps overlap,
    the later label wins (rare, and only a diagnostic).
    """
    out = np.zeros_like(labels)
    nz = labels.shape[0]
    for lab, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        sub = labels[sl] == lab
        fp = sub.any(axis=0)
        zs = np.nonzero(sub.any(axis=(1, 2)))[0] + sl[0].start
        z0, z1 = int(zs.min()), int(zs.max())
        for z in list(range(max(0, z0 - n_planes), z0)) + list(range(z1 + 1, min(nz, z1 + 1 + n_planes))):
            window = out[z, sl[1], sl[2]]
            free = (labels[z, sl[1], sl[2]] == 0) & fp
            window[free] = lab
    return out


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def stacked_fraction(labels: np.ndarray) -> np.ndarray:
    """Share of each nucleus's (x, y) footprint that another nucleus also covers
    (above or below). Index = label id. 0 for 2-D input."""
    n_max = int(labels.max())
    frac = np.zeros(n_max + 1)
    if labels.shape[0] == 1:
        return frac
    count = np.zeros(labels.shape[1:], np.int32)
    objs = ndi.find_objects(labels)
    fps = {}
    for lab, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        fp = (labels[sl] == lab).any(axis=0)
        fps[lab] = (sl, fp)
        count[sl[1], sl[2]] += fp
    for lab, (sl, fp) in fps.items():
        c = count[sl[1], sl[2]][fp]
        frac[lab] = float(np.mean(c >= 2)) if c.size else 0.0
    return frac


def touches_border(labels: np.ndarray) -> np.ndarray:
    """True for labels whose mask touches the image edge in x or y."""
    n_max = int(labels.max())
    flag = np.zeros(n_max + 1, bool)
    edge = np.concatenate([labels[:, 0, :].ravel(), labels[:, -1, :].ravel(),
                           labels[:, :, 0].ravel(), labels[:, :, -1].ravel()])
    flag[np.unique(edge[edge > 0])] = True
    return flag


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def label_stats(comp: np.ndarray, image: np.ndarray, n_max: int, ceiling: float | None = None,
                weights_image: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-label ``n`` (voxels), ``sum`` and ``mean`` of *image* over *comp*.

    Index = label id. With *ceiling*, ``nsat`` counts voxels at or above it. With
    *weights_image* (e.g. a flat-field-corrected copy), ``mean_alt`` is its mean
    over the same voxels.
    """
    flat = comp.ravel()
    sel = flat > 0
    lab = flat[sel]
    vals = image.ravel()[sel].astype(np.float64)
    n = np.bincount(lab, minlength=n_max + 1).astype(np.float64)
    s = np.bincount(lab, weights=vals, minlength=n_max + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"n": n, "sum": s, "mean": np.where(n > 0, s / np.maximum(n, 1), np.nan)}
        if ceiling is not None:
            out["nsat"] = np.bincount(lab, weights=(vals >= ceiling).astype(np.float64),
                                      minlength=n_max + 1)
        if weights_image is not None:
            alt = weights_image.ravel()[sel].astype(np.float64)
            sa = np.bincount(lab, weights=alt, minlength=n_max + 1)
            out["mean_alt"] = np.where(n > 0, sa / np.maximum(n, 1), np.nan)
    return out


__all__ = ["as_volume", "um_to_px", "erode_inplane", "rim", "label_z_extent", "drop_top_bottom",
           "ring", "territory", "cap_labels", "stacked_fraction", "touches_border", "label_stats"]
