"""
Measurement v3: every compartment of every channel, with background and spot
candidates, in one pass per image (MEASUREMENT.md Sections 3, 4, 5, 7, 9).

Runs inside the ``extract`` step, after the legacy per-nucleus medians, which
it never touches: ``per_nuclei_intensities.joblib`` stays bit-identical to
v2.0.1 / v1.0.1. Its own outputs, next to the masks:

``measurement_cells.parquet``
    One row per nucleus. Geometry (volume, planes, centroid, stacked fraction,
    height, neighbors, border flag) and, for every compartment ``<comp>`` and
    channel ``ch<c>``: ``<comp>__n`` (voxels), ``<comp>__ch<c>__mean``,
    ``<comp>__ch<c>__nsat`` (voxels at the detector ceiling), ``__mean_ff``
    (flat-field corrected, only with ``flatfield: apply``), ``whole__ch<c>__median``,
    and ``floor__ch<c>`` (the floor o + h averaged over the nucleus's planes).
    With ``flatfield: apply`` the floor of the corrected image is written too
    (``floor_ff__ch<c>``), so a corrected mean is background-subtracted with a
    corrected floor; the downstream audit then reads the corrected pair as the
    primary value and keeps the uncorrected pair beside it (Section 5.4).
``measurement_spots.parquet`` / ``measurement_spot_contrib.parquet``
    Spot candidates per channel and their voxel count and sum inside every
    (compartment, nucleus), so spot-free values can be computed for any threshold.
``measurement.json``
    Settings and their hash, pixel sizes, projection, slab, regime, offset and
    per-plane floor per channel with the estimator used, body-mask thresholds,
    capabilities switched on or off with the reason, debris, warnings, and the
    field's **distance profiles**: the mean of every channel in 1-pixel bands
    inside and outside the nuclei (MEASUREMENT.md Section 8.2, ring edges).
``measurement_ffqc.npz``
    A coarse illumination grid per channel (``all_ch<c>``: floor-subtracted
    field over its median; ``free_ch<c>``: the cell-free surface over its median),
    from which the plate audit estimates the flat field (Section 5.4) without
    reading any image again.

Nothing here decides how a marker is read. Choosing the compartment, space and
spot policy is the downstream audit's job (Phase 2/3).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

from . import backgrounds as bg
from . import compartments as cp
from . import spots as sp
from .utils import load_image_metadata, resolve_channel_path

logger = logging.getLogger(__name__)

CHECKPOINT = ".measured"
CELLS_NAME = "measurement_cells.parquet"
SPOTS_NAME = "measurement_spots.parquet"
CONTRIB_NAME = "measurement_spot_contrib.parquet"
META_NAME = "measurement.json"
FFQC_NAME = "measurement_ffqc.npz"
SCHEMA_VERSION = 2
# Bumped when `flatfield: apply` changes what it writes, so that only plates
# that actually apply a correction are re-measured (3.0.1: corrected floor,
# corrected spot detection; the corrected values are read downstream).
FLATFIELD_REVISION = 2
FFQC_GRID = 32                   # blocks per side of the flat-field QC grid
PROFILE_IN_PX, PROFILE_OUT_PX = 8, 16

DEFAULTS: dict = {
    "enabled": True,
    "projection": "auto",            # 2-D runs on z-stacks: auto/slab_mean | mip
    "flatfield": "qc",               # qc | apply | none   (qc: estimated downstream, never applied here)
    "flatfield_map": None,           # .npz with ch<c> arrays, or a (C, Y, X) .tif; required for apply
    "compartments": {
        "core_erosions_um": [0.65, 1.3, 2.0],
        "ring_inner_um": 1.3,
        "ring_outer_um": 3.9,
        "territory_max_um": 10.0,
        "corezt_min_planes": 5,
        "cap_planes": 2,
    },
    "body_channels": "auto",         # auto = every marker channel | [indices] | []
    "junction_channels": [],         # channels split into ringjunc / ringcyto (membranous stains)
    "body_k": 3.0,
    "background": {
        "dark_frame": None,
        "free_distance_um": 15.0,
        "min_free_px": 2000,
        "min_free_region_um2": 200.0,
        "regime_near_um": 10.0,
        "regime_sparse_min": 0.15,
        "regime_confluent_max": 0.02,
    },
    "artifacts": {
        "spot_radius_um": 2.6,
        "spot_k_min": 5.0,
        "spot_max_um3": 60.0,
    },
}

# Capability thresholds (MEASUREMENT.md Section 7)
NZ_SEG3D, NZ_STACKED, NZ_COREZT, NZ_CAP, DZ_CAP_UM = 3, 3, 5, 6, 1.3


def settings(cfg: dict) -> dict:
    """``measurement`` block of the (dataset-merged) config over the defaults."""
    out = copy.deepcopy(DEFAULTS)
    user = cfg.get("measurement") or {}
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def settings_hash(s: dict, channels: list[int], mode: str) -> str:
    blob: dict = {"s": s, "ch": channels, "mode": mode, "v": SCHEMA_VERSION}
    if str(s.get("flatfield", "qc")).lower() == "apply":
        blob["ff"] = FLATFIELD_REVISION
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:16]


def resolve_path(path, cfg: dict):
    """A config path, resolved against the folder the config came from.

    ``load_config`` stamps that folder on the config as ``_root``. Without this,
    a relative ``flatfield_map`` or ``dark_frame`` was looked up in the process's
    working directory, which is wherever the job happened to start.
    """
    if not path:
        return None
    p = Path(str(path)).expanduser()
    if p.is_absolute():
        return p
    root = (cfg or {}).get("_root")
    return (Path(root) / p) if root else p


def is_current(out_dir: Path, h: str) -> bool:
    out_dir = Path(out_dir)
    meta, cells, masks = out_dir / META_NAME, out_dir / CELLS_NAME, out_dir / "nuclear_masks.tif"
    if not ((out_dir / CHECKPOINT).exists() and meta.exists() and cells.exists()):
        return False
    try:
        if cells.stat().st_mtime < masks.stat().st_mtime:
            return False
        return json.loads(meta.read_text()).get("settings_hash") == h
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def _load_flatfield(path, n_channels: int, shape_yx) -> dict[int, np.ndarray] | None:
    if not path:
        return None
    p = Path(path)
    if p.suffix == ".npz":
        z = np.load(p)
        maps = {c: z[f"ch{c}"] for c in range(n_channels) if f"ch{c}" in z}
    else:
        arr = np.asarray(tifffile.imread(p), np.float64)
        maps = {c: arr[c] for c in range(min(n_channels, arr.shape[0]))}
    out = {}
    for c, m in maps.items():
        m = np.asarray(m, np.float64)
        f = ndi.zoom(m, (shape_yx[0] / m.shape[0], shape_yx[1] / m.shape[1]), order=1)
        f = f[: shape_yx[0], : shape_yx[1]]
        out[c] = (f / f.mean()).astype(np.float32)
    return out


def _channel_volumes(out_dir: Path, channels: list[int], mode: str, is_zstack: bool,
                     s: dict, dapi_index: int) -> tuple[dict, str, dict]:
    """Channel arrays as (Z, Y, X), the projection used, and stack-side info for 2-D."""
    extra: dict = {}
    if mode == "3d":
        vols = {c: cp.as_volume(tifffile.imread(out_dir / f"ch{c}.tif").astype(np.float32))
                for c in channels}
        return vols, "none (3-D)", extra
    stack_files = all((out_dir / f"ch{c}.tif").exists() for c in channels)
    want_mean = str(s.get("projection", "auto")).lower() in ("auto", "slab_mean")
    if is_zstack and stack_files and want_mean:
        stacks = {c: tifffile.imread(out_dir / f"ch{c}.tif").astype(np.float32) for c in channels}
        if all(a.ndim == 3 for a in stacks.values()):
            slab = bg.slab_from_dapi(stacks[dapi_index])
            empty = bg.empty_planes(stacks[dapi_index].shape[0], slab, dapi=stacks[dapi_index])
            vols = {c: a[slab[0]:slab[1] + 1].mean(axis=0)[None] for c, a in stacks.items()}
            extra = {"stack_slab": slab, "stack_empty": empty, "stacks": stacks}
            return vols, "slab_mean", extra
    vols = {c: cp.as_volume(tifffile.imread(resolve_channel_path(out_dir, c, "2d", is_zstack))
                            .astype(np.float32)) for c in channels}
    # A 2-D input file may be a projection exported by the microscope or one optical
    # section; the file cannot tell which, so it is recorded as given.
    return vols, ("mip" if is_zstack else "2d_input"), extra


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def measure(out_dir: Path, cfg: dict, mode: str, saturation_value: float | None = None,
            force: bool = False) -> bool:
    """Measure one image. Returns True when outputs were (re)written."""
    out_dir = Path(out_dir)
    s = settings(cfg)
    if not s.get("enabled", True):
        return False
    chan = cfg.get("channels", {})
    dapi_index = int(chan.get("dapi_index", 0))
    markers = [int(c) for c in chan.get("marker_channels", [])]
    channels = [dapi_index] + [c for c in markers if c != dapi_index]
    h = settings_hash(s, channels, mode)
    if not force and is_current(out_dir, h):
        logger.debug("measurement: %s current", out_dir.name)
        return False

    meta = load_image_metadata(out_dir)
    is_zstack = bool(meta.get("is_zstack", False))
    px = float(meta.get("pixel_size_x_um") or cfg.get("measurement", {}).get("pixel_size_um") or 0.65)
    dz = float(meta.get("pixel_size_z_um") or 1.0)
    labels = cp.as_volume(tifffile.imread(out_dir / "nuclear_masks.tif").astype(np.int32))
    n_max = int(labels.max())
    warnings: list[str] = []

    vols, projection, extra = _channel_volumes(out_dir, channels, mode, is_zstack, s, dapi_index)
    if any(v.shape != labels.shape for v in vols.values()):
        raise ValueError(f"{out_dir.name}: channel shape {next(iter(vols.values())).shape} "
                         f"does not match masks {labels.shape}")
    nz = labels.shape[0]
    is3d = nz > 1

    # ---- geometry --------------------------------------------------------
    present = np.unique(labels)
    present = present[present > 0]
    zmin, zmax = cp.label_z_extent(labels, n_max)
    n_planes = np.where(zmin >= 0, zmax - zmin + 1, 0)
    n_z = float(np.median(n_planes[present])) if present.size else 0.0
    slab = bg.slab_from_masks(labels) if is3d else (0, 0)
    empty = bg.empty_planes(nz, slab, dapi=vols[dapi_index]) if is3d else np.array([], int)

    cs = s["compartments"]
    caps = {
        "segmentation_3d": {"on": (not is3d) or n_z >= NZ_SEG3D, "needs": f"N_z >= {NZ_SEG3D}"},
        "stacked_fraction": {"on": is3d and n_z >= NZ_STACKED, "needs": f"3-D, N_z >= {NZ_STACKED}"},
        "corezt": {"on": is3d and n_z >= NZ_COREZT, "needs": f"3-D, N_z >= {NZ_COREZT}"},
        "cap": {"on": is3d and n_z >= NZ_CAP and dz <= DZ_CAP_UM,
                "needs": f"3-D, N_z >= {NZ_CAP}, dz <= {DZ_CAP_UM} um"},
        "empty_plane_background": {"on": empty.size >= 2 or len(extra.get("stack_empty", [])) >= 2,
                                   "needs": ">= 2 planes outside the slab"},
    }
    if is3d and n_z < NZ_SEG3D:
        warnings.append(f"nuclei span a median of {n_z:g} planes (< {NZ_SEG3D}); 3-D segmentation "
                        "is marginal at this z-step: consider 2-D on a slab projection")

    # ---- regime and backgrounds -----------------------------------------
    b = s["background"]
    dist = bg.footprint_distance_um(labels, slab, px)
    regime, free_frac = bg.classify_regime(dist, b["regime_near_um"], b["regime_sparse_min"],
                                           b["regime_confluent_max"])
    free = bg.cell_free_mask(dist, b["free_distance_um"],
                             int(round(b["min_free_region_um2"] / (px * px))))
    dark = bg.dark_frame_offsets(resolve_path(b.get("dark_frame"), cfg),
                                 int(meta.get("n_channels") or max(channels) + 1))

    # ---- flat field ------------------------------------------------------
    # Loaded before the backgrounds, because a corrected image needs a floor
    # measured on the corrected image: the floor is an optical and tissue haze
    # that the illumination shapes just as it shapes the signal (Section 5.4).
    ff_mode = str(s.get("flatfield", "qc")).lower()
    ff = ff_path = None
    if ff_mode == "apply":
        ff_path = resolve_path(s.get("flatfield_map"), cfg)
        if ff_path and not Path(ff_path).exists():
            warnings.append(f"flatfield: map not found at {ff_path}; no correction made")
            ff_path = None
        ff = _load_flatfield(ff_path, int(meta.get("n_channels") or max(channels) + 1),
                             labels.shape[1:])
        if ff is None:
            warnings.append("flatfield: apply but no usable flatfield_map; no correction made")

    bginfo, floor_z, alt = {}, {}, {}
    for c in channels:
        def floor_of(vol, _c=c):
            if projection == "slab_mean":
                fl_ = bg.estimate_floor(vol, free, np.array([], int), off["value"], regime,
                                        int(b["min_free_px"]))
                if fl_["estimator"][0] == "offset" and len(extra["stack_empty"]) >= 2:
                    # offset + haze of the empty planes; the mean projection keeps it additive
                    e = extra["stacks"][_c][extra["stack_empty"]]
                    fl_ = {"value": [float(np.median(e))], "spread": [bg.robust_sd(e[:, ::4, ::4])],
                           "estimator": ["empty_planes"], "n_px": [int(e.size)]}
                return fl_
            return bg.estimate_floor(vol, free, empty, off["value"], regime, int(b["min_free_px"]))

        if projection == "slab_mean":
            off = bg.estimate_offset(extra["stacks"][c], extra["stack_empty"], regime,
                                     dark and dark.get(c))
        else:
            off = bg.estimate_offset(vols[c], empty, regime, dark and dark.get(c))
        fl = floor_of(vols[c])
        bginfo[c] = {"offset": off, "floor": fl}
        floor_z[c] = np.asarray(fl["value"], np.float64)
        if ff and c in ff:
            o = off["value"]
            alt[c] = (o + (vols[c] - o) / ff[c][None]).astype(np.float32)
            bginfo[c]["floor_ff"] = floor_of(alt[c])

    # ---- spot candidates (marker channels) ------------------------------
    a = s["artifacts"]
    voxel_um3 = px * px * (dz if is3d else 1.0)
    max_vox = max(1, int(a["spot_max_um3"] / voxel_um3))
    terr = cp.territory(labels, cp.um_to_px(cs["territory_max_um"], px))
    owner = np.where(labels > 0, labels, terr)
    tissue = owner > 0
    if is3d:
        inslab = np.zeros(nz, bool)
        inslab[slab[0]:slab[1] + 1] = True
        tissue &= inslab[:, None, None]
    spot_rows, debris_rows, spot_maps, spot_qc = [], [], {}, {}
    for c in markers:
        # Detected on the corrected image when one exists: the score is a local
        # contrast in units of the channel's noise, so uncorrected images find
        # fewer spots where the illumination is dim and manufacture a radial
        # gradient in spot density (MEASUREMENT.md Section 5.4).
        img = alt.get(c, vols[c])
        score, q = sp.tophat_score(img, tissue, cp.um_to_px(a["spot_radius_um"], px))
        spots, debris, smap = sp.detect(img, score, float(a["spot_k_min"]), max_vox, owner)
        del score
        spot_maps[c] = smap
        spot_qc[c] = {**q, "n_spots": len(spots), "n_debris": len(debris),
                      "debris_fraction_of_tissue": float(sum(d["n_vox"] for d in debris) /
                                                         max(1, int(tissue.sum())))}
        spot_rows += [{"channel": c, **r} for r in spots]
        debris_rows += [{"channel": c, **r} for r in debris]

    # ---- body masks -----------------------------------------------------
    bc = s.get("body_channels", "auto")
    body_ch = markers if bc in ("auto", None) else [int(x) for x in (bc or [])]
    bodies, body_info = {}, {}
    for c in body_ch:
        if c in vols:
            bodies[c], body_info[c] = bg.body_mask(vols[c], free, slab, regime,
                                                   int(b["min_free_px"]), float(s["body_k"]))

    # ---- compartments, one at a time ------------------------------------
    ceiling = saturation_value
    cols: dict[str, np.ndarray] = {}
    contrib_rows: list[dict] = []

    def emit(name: str, comp: np.ndarray) -> None:
        first = True
        for c in channels:
            st = cp.label_stats(comp, vols[c], n_max, ceiling=ceiling,
                                weights_image=alt.get(c))
            if first:
                cols[f"{name}__n"] = st["n"]
                first = False
            cols[f"{name}__ch{c}__mean"] = st["mean"]
            if ceiling is not None:
                cols[f"{name}__ch{c}__nsat"] = st["nsat"]
            if "mean_alt" in st:
                cols[f"{name}__ch{c}__mean_ff"] = st["mean_alt"]
            if c in spot_maps:
                contrib_rows.extend(
                    {"channel": c, **r}
                    for r in sp.contributions(spot_maps[c], alt.get(c, vols[c]), comp, name))

    comps_done: list[str] = []
    emit("whole", labels); comps_done.append("whole")
    for c in channels:
        cols[f"whole__ch{c}__median"] = np.full(n_max + 1, np.nan)
        if present.size:
            cols[f"whole__ch{c}__median"][present] = ndi.median(vols[c], labels, present)
    emit("rim", cp.rim(labels)); comps_done.append("rim")
    eq_diam_px = _equiv_diam_px(labels, present, n_max)
    med_diam = float(np.median(eq_diam_px[present])) if present.size else 0.0
    core_names = {}
    skipped = []
    for e_um in cs["core_erosions_um"]:
        e_px = cp.um_to_px(e_um, px)
        name = f"core{float(e_um):g}"
        if med_diam - 2 * e_px < 3:
            skipped.append(name)
            continue
        core = cp.erode_inplane(labels, e_px)
        emit(name, core); comps_done.append(name)
        core_names[float(e_um)] = name
        if abs(float(e_um) - 1.3) < 1e-6 and caps["corezt"]["on"]:
            emit("corezt", cp.drop_top_bottom(core, labels, int(cs["corezt_min_planes"])))
            comps_done.append("corezt")
        del core
    if skipped:
        warnings.append(f"erosions {skipped} skipped: median nucleus {med_diam:.1f} px across "
                        "would leave < 3 px (MEASUREMENT.md Section 7)")
    if caps["corezt"]["on"] and "corezt" not in comps_done:
        core = cp.erode_inplane(labels, cp.um_to_px(1.3, px))
        emit("corezt", cp.drop_top_bottom(core, labels, int(cs["corezt_min_planes"])))
        comps_done.append("corezt")
        del core
    rg = cp.ring(labels, cp.um_to_px(cs["ring_inner_um"], px), cp.um_to_px(cs["ring_outer_um"], px))
    emit("ring", rg); comps_done.append("ring")
    emit("territory", terr); comps_done.append("territory")
    for c, body in bodies.items():
        emit(f"ringbody{c}", np.where(body, rg, 0)); comps_done.append(f"ringbody{c}")
        emit(f"territorybody{c}", np.where(body, terr, 0)); comps_done.append(f"territorybody{c}")
    junction_info = {}
    for c in [int(x) for x in (s.get("junction_channels") or [])]:
        if c not in vols:
            warnings.append(f"junction_channels: channel {c} not measured; skipped")
            continue
        base = np.where(bodies[c], rg, 0) if c in bodies else rg
        ridge, junction_info[c] = _ridges(vols[c], base > 0)
        emit(f"ringjunc{c}", np.where(ridge, base, 0)); comps_done.append(f"ringjunc{c}")
        emit(f"ringcyto{c}", np.where(ridge, 0, base)); comps_done.append(f"ringcyto{c}")
        del ridge, base
    del rg
    if caps["cap"]["on"]:
        emit("cap", cp.cap_labels(labels, int(cs["cap_planes"]))); comps_done.append("cap")

    # floor per nucleus, averaged over the planes of its voxels
    zi = np.broadcast_to(np.arange(nz)[:, None, None], labels.shape)
    lab_flat = labels.ravel()
    sel = lab_flat > 0
    nvox = np.bincount(lab_flat[sel], minlength=n_max + 1).astype(np.float64)
    for c in channels:
        for col, src in (("floor", bginfo[c]["floor"]), ("floor_ff", bginfo[c].get("floor_ff"))):
            if src is None:
                continue
            v = np.asarray(src["value"], np.float64)
            fz = v if v.size == nz else np.full(nz, v[0])
            w = fz[zi.ravel()[sel]]
            sums = np.bincount(lab_flat[sel], weights=w, minlength=n_max + 1)
            cols[f"{col}__ch{c}"] = np.where(nvox > 0, sums / np.maximum(nvox, 1), np.nan)

    # ---- field-level diagnostics: distance profiles and flat-field grid --
    # Profiles are a position-dependent readout (ring edges, radial patterns), so
    # they use the corrected image when there is one. The flat-field QC grid never
    # does: it exists to estimate the illumination, which a correction would erase.
    profiles = _distance_profiles(labels, {c: alt.get(c, v) for c, v in vols.items()},
                                  channels, slab, terr)
    _write_ffqc(out_dir / FFQC_NAME, vols, channels, slab, free, bginfo)

    # ---- geometry table -------------------------------------------------
    geo = _geometry(labels, present, n_max, px, dz, zmin, zmax, n_planes, slab, eq_diam_px)
    cells = pd.DataFrame({"label": present, **geo, **{k: v[present] for k, v in cols.items()}})
    cells.to_parquet(out_dir / CELLS_NAME, index=False)
    pd.DataFrame(spot_rows).to_parquet(out_dir / SPOTS_NAME, index=False)
    pd.DataFrame(contrib_rows).to_parquet(out_dir / CONTRIB_NAME, index=False)

    info = {
        "schema_version": SCHEMA_VERSION,
        "settings_hash": h,
        "settings": s,
        "mode": mode,
        "projection": projection,
        "pixel_size_um": px,
        "z_step_um": dz if is3d else None,
        "shape_zyx": list(labels.shape),
        "n_nuclei": int(present.size),
        "n_z_median_planes_per_nucleus": n_z,
        "median_nucleus_diameter_px": med_diam,
        "slab": list(slab) if is3d else (list(extra["stack_slab"]) if "stack_slab" in extra else None),
        "empty_planes": [int(z) for z in (empty if is3d else extra.get("stack_empty", []))],
        "regime": regime,
        "free_fraction": free_frac,
        "n_cell_free_px": int(free.sum()),
        "capabilities": caps,
        "compartments": comps_done,
        "channels": channels,
        "dapi_index": dapi_index,
        "marker_channels": markers,
        "background": {str(c): v for c, v in bginfo.items()},
        "body_masks": {str(c): v for c, v in body_info.items()},
        "spots": {str(c): v for c, v in spot_qc.items()},
        "debris": debris_rows,
        "flatfield": {"mode": ff_mode, "map": s.get("flatfield_map"),
                      "map_resolved": str(ff_path) if ff_path else None,
                      "applied": bool(alt), "channels": sorted(int(c) for c in alt),
                      "revision": FLATFIELD_REVISION if alt else None},
        "junctions": {str(c): v for c, v in junction_info.items()},
        "profiles": profiles,
        "saturation_value": ceiling,
        "warnings": warnings,
    }
    (out_dir / META_NAME).write_text(json.dumps(info, indent=1, default=_json_default))
    (out_dir / CHECKPOINT).touch()
    for w in warnings:
        logger.warning("measurement %s: %s", out_dir.name, w)
    logger.info("measurement [%s, %s, %s]: %s; %d nuclei, %d compartments, regime %s",
                mode, projection, f"N_z {n_z:g}" if is3d else "2-D", out_dir.name,
                present.size, len(comps_done), regime)
    return True


def _ridges(img: np.ndarray, within: np.ndarray) -> tuple[np.ndarray, dict]:
    """Membrane ridges: Sato filter (scales 1 and 2 px) per plane, one Otsu
    threshold over the *within* voxels of the whole stack (MEASUREMENT.md Section 3)."""
    from skimage.filters import sato, threshold_otsu
    resp = np.zeros(img.shape, np.float32)
    for z in range(img.shape[0]):
        if within[z].any():
            resp[z] = sato(img[z], sigmas=(1, 2), black_ridges=False)
    vals = resp[within]
    if vals.size < 50 or np.ptp(vals) <= 0:
        return np.zeros(img.shape, bool), {"threshold": None, "ridge_fraction": 0.0}
    thr = float(threshold_otsu(vals))
    ridge = (resp > thr) & within
    on, off = img[ridge], img[within & ~ridge]
    return ridge, {"threshold": thr, "ridge_fraction": float(ridge.sum() / within.sum()),
                   "ridge_over_off": float(np.mean(on) / np.mean(off)) if on.size and off.size
                   and np.mean(off) > 0 else None}


def _distance_profiles(labels, vols, channels, slab, terr) -> dict:
    """Mean of each channel in 1-px in-plane bands by signed distance from the
    nuclear edge: d = -k inside (k-th pixel in from the edge), d = +k outside,
    outside bands restricted to the cell territories. Planes of the slab only.

    Field-level, raw values (the floor is subtracted downstream). The inner
    edge of the ring is the end of the blur shoulder in this profile; with a
    membrane stain, the outer edge is its peak (Section 8.2)."""
    nz = labels.shape[0]
    z0, z1 = (slab if nz > 1 else (0, 0))
    nb = PROFILE_IN_PX + PROFILE_OUT_PX + 1
    sums = {c: np.zeros(nb) for c in channels}
    cnt = np.zeros(nb)
    for z in range(z0, z1 + 1):
        nuc = labels[z] > 0
        if not nuc.any():
            continue
        d_in = ndi.distance_transform_edt(nuc)
        d_out = ndi.distance_transform_edt(~nuc)
        band = np.full(nuc.shape, -1, np.int64)
        k_in = np.ceil(d_in).astype(np.int64)                # 1 = rim pixel
        ok_in = nuc & (k_in <= PROFILE_IN_PX)
        band[ok_in] = PROFILE_IN_PX - k_in[ok_in]            # rim → index PROFILE_IN_PX-1
        k_out = np.ceil(d_out).astype(np.int64)
        ok_out = (~nuc) & (terr[z] > 0) & (k_out <= PROFILE_OUT_PX)
        band[ok_out] = PROFILE_IN_PX + k_out[ok_out]         # first outside px → PROFILE_IN_PX+1
        sel = band >= 0
        b = band[sel]
        cnt += np.bincount(b, minlength=nb)[:nb]
        for c in channels:
            sums[c] += np.bincount(b, weights=vols[c][z][sel].astype(np.float64), minlength=nb)[:nb]
    dist = [int(i - PROFILE_IN_PX) for i in range(nb)]      # px; negative inside, 0 unused
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"distance_px": dist, "n_px": cnt.astype(int).tolist(),
                "mean": {str(c): np.where(cnt > 0, sums[c] / np.maximum(cnt, 1), np.nan).tolist()
                         for c in channels}}


def _write_ffqc(path: Path, vols, channels, slab, free, bginfo) -> None:
    """Coarse illumination grids for the plate-level flat-field QC (Section 5.4)."""
    nz = next(iter(vols.values())).shape[0]
    z0, z1 = (slab if nz > 1 else (0, 0))
    out = {}
    for c in channels:
        img = vols[c][z0:z1 + 1].mean(axis=0) if nz > 1 else vols[c][0]
        off = float(bginfo[c]["offset"]["value"])
        fl = float(np.median(bginfo[c]["floor"]["value"]))
        out[f"all_ch{c}"] = _block_stat(img - fl, None, np.mean)
        out[f"free_ch{c}"] = _block_stat(img - off, free, np.median)
    out["free_mask_fraction"] = np.array(float(free.mean()))
    np.savez_compressed(path, **out)


def _block_stat(img: np.ndarray, mask: np.ndarray | None, stat) -> np.ndarray:
    """FFQC_GRID x FFQC_GRID block statistics, divided by their overall median.
    With *mask*, only masked pixels count; blocks with < 20 of them are NaN.
    The all-pixel grid uses block means (a block median of a sparse field is the
    floor, i.e. 0 after subtraction); the cell-free grid uses medians."""
    g = FFQC_GRID
    ys = np.linspace(0, img.shape[0], g + 1).astype(int)
    xs = np.linspace(0, img.shape[1], g + 1).astype(int)
    out = np.full((g, g), np.nan, np.float32)
    for i in range(g):
        for j in range(g):
            blk = img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if mask is not None:
                blk = blk[mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]]
                if blk.size < 20:
                    continue
            out[i, j] = stat(blk)
    med = np.nanmedian(out) if np.isfinite(out).any() else np.nan
    return (out / med).astype(np.float32) if np.isfinite(med) and med > 0 else out * np.nan


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _equiv_diam_px(labels, present, n_max) -> np.ndarray:
    """Equivalent diameter of each nucleus's largest in-plane cross-section, in pixels."""
    best = np.zeros(n_max + 1)
    for z in range(labels.shape[0]):
        a = np.bincount(labels[z].ravel(), minlength=n_max + 1).astype(float)
        a[0] = 0
        best = np.maximum(best, a)
    return 2 * np.sqrt(best / np.pi)


def _geometry(labels, present, n_max, px, dz, zmin, zmax, n_planes, slab, eq_diam_px) -> dict:
    from scipy.spatial import cKDTree
    nz = labels.shape[0]
    idx = np.nonzero(labels)
    lab = labels[idx]
    cnt = np.bincount(lab, minlength=n_max + 1).astype(float)
    cen = [np.bincount(lab, weights=c.astype(float), minlength=n_max + 1) / np.maximum(cnt, 1)
           for c in idx]
    cz, cy, cx = cen
    vox_um3 = px * px * (dz if nz > 1 else 1.0)
    stacked = cp.stacked_fraction(labels)
    border = cp.touches_border(labels)
    pts = np.column_stack([cz[present] * (dz if nz > 1 else 0.0), cy[present] * px, cx[present] * px])
    nn = np.full(present.size, np.nan)
    n15 = np.zeros(present.size, int)
    if present.size >= 2:
        tree = cKDTree(pts)
        d, _ = tree.query(pts, k=2)
        nn = d[:, 1]
        n15 = np.array([len(x) - 1 for x in tree.query_ball_point(pts, 15.0)])
    return {
        "n_vox": cnt[present].astype(int),
        "volume_um3": cnt[present] * vox_um3,
        "n_planes": n_planes[present],
        "z_first": zmin[present],
        "z_last": zmax[present],
        "cz": cz[present] if nz > 1 else np.full(present.size, np.nan),
        "cy": cy[present],
        "cx": cx[present],
        "diameter_um": eq_diam_px[present] * px,
        "stacked_fraction": stacked[present],
        "height_um": (cz[present] - slab[0]) * dz if nz > 1 else np.full(present.size, np.nan),
        "nn_distance_um": nn,
        "n_neighbors_15um": n15,
        "touches_border": border[present],
    }


__all__ = ["DEFAULTS", "settings", "measure", "is_current", "CHECKPOINT", "CELLS_NAME",
           "SPOTS_NAME", "CONTRIB_NAME", "META_NAME", "FFQC_NAME", "SCHEMA_VERSION"]
