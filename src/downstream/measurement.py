"""
Measurement v3 at plate level: assemble the per-image measurements, audit every
choice the measurement model leaves open, resolve each marker's readout, and say
what the alternatives would have changed (``docs/MEASUREMENT.md`` Sections 4-6,
8, 10).

Three layers, each usable on its own:

**Assembly** (:class:`Collector`), called by each pipeline's ``assemble`` step.
Reads ``measurement_cells.parquet`` / ``measurement.json`` / the spot tables of
every image, aligns them to the legacy label order, and adds

* to ``cells.parquet``: geometry (``n_planes``, ``volume_um3``,
  ``stacked_fraction``, ``height_um``, ``n_neighbors_15um``, ``touches_border``),
  the field regime, voxel counts per compartment, and the nuclear stain in each
  nuclear compartment (``dapi_m_<comp>``, ``dapi_floor``);
* to ``intensities.parquet``, per (nucleus × marker): ``floor`` (o + h over the
  nucleus's planes), ``m_<comp>`` (compartment means, raw), the marker-specific
  voxel counts, and the saturated fractions ``sat_nuc`` / ``sat_ring``;
* plate tables: ``measurement_fields.parquet`` (one row per field × channel:
  offset, floor, estimators, regime, capabilities, profiles),
  ``measurement_spots.parquet`` and ``measurement_spot_contrib.parquet``.

**Audit** (:func:`audit`), the ``measurement`` step. Per marker and projection:
stain class, compartment (erosion plateau), tissue floor *t* from the negatives,
spot rule, nuclear-stain rule, body channel, cross-channel nonspecific
components, flat-field QC, regime and background tables, covariate slopes, ring
edge diagnostics. Decisions go to ``measurement_decisions.json`` (with the
evidence) and are frozen in ``measurement_frozen.yaml`` beside the config.

**Resolution.** The audited value of every marker is written back into
``intensities.parquet`` as ordinary space columns (``bgsub``, ``above_neg``,
``dapi_field``, ``dapi_cell``; signaling markers refill ``nuc_bgsub`` /
``nc_ratio``), and ``measurement_resolved.json`` tells
:meth:`downstream.data.Data.space_for` which one each marker is read in. Every
later step (thresholds, aggregation, figures) is unchanged: it reads a column.

Preset ``legacy_v2`` switches all of it off and removes the resolution file, so
the analysis reads exactly what 2.0.1 / 1.0.1 read.

This file is shared verbatim by both pipelines (``tools/check_shared.sh``).
"""

from __future__ import annotations

import copy
import json
import logging
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

RESOLVED_NAME = "measurement_resolved.json"
DECISIONS_NAME = "measurement_decisions.json"
FROZEN_NAME = "measurement_frozen.yaml"
FIELDS_NAME = "measurement_fields.parquet"
SPOTS_NAME = "measurement_spots.parquet"
CONTRIB_NAME = "measurement_spot_contrib.parquet"
FLATFIELD_NAME = "flatfield_estimate.npz"

# per-image file names (image_processing.measurement; repeated to keep the
# downstream package importable without the image stack)
_IMG_CELLS, _IMG_META = "measurement_cells.parquet", "measurement.json"
_IMG_SPOTS, _IMG_CONTRIB = "measurement_spots.parquet", "measurement_spot_contrib.parquet"
_IMG_FFQC = "measurement_ffqc.npz"

NUCLEAR_COMPS = ("whole", "core0.65", "core1.3", "core2", "corezt")
CELL_COMPS = ("whole", "rim", "core0.65", "core1.3", "core2", "corezt", "ring", "territory", "cap")
MARKER_COMPS = ("ringbody", "territorybody", "ringjunc", "ringcyto")
ALL_COMPS = NUCLEAR_COMPS[:1] + ("rim",) + NUCLEAR_COMPS[1:] + ("ring", "ringbody", "territory",
                                                               "territorybody", "cap",
                                                               "ringjunc", "ringcyto")
GEOMETRY = ("n_planes", "volume_um3", "diameter_um", "stacked_fraction", "height_um",
            "nn_distance_um", "n_neighbors_15um", "touches_border")
FIELD_COLUMNS = ("regime", "free_fraction")

# space columns written by the resolver
BGSUB, ABOVE_NEG, DAPI_FIELD, DAPI_CELL, NC = "bgsub", "above_neg", "dapi_field", "dapi_cell", "nc"
V3 = "v3"
V3_SPACES = (BGSUB, ABOVE_NEG, DAPI_FIELD, DAPI_CELL, NC, V3)
# The same primary value without the flat-field correction, written only for
# images that were corrected: "corrected is the headline, uncorrected alongside"
# (MEASUREMENT.md Section 5.4). NaN everywhere else.
V3_UNC = "v3_unc"
SPACE_TEXT = {
    BGSUB: "{comp} mean − background (o + h)",
    ABOVE_NEG: "{comp} mean − background − negative-control floor t",
    DAPI_FIELD: "{comp} mean − background, × plate / field nuclear-stain median",
    DAPI_CELL: "({comp} − background) ÷ (nuclear stain − background) × plate median",
    NC: "N:C = (core − background) / (cytoplasm ring in cell bodies − background)",
}

# stain classes (Section 6)
NUCLEAR, SHUTTLING, POOL, SECRETED, MEMBRANE = ("nuclear", "shuttling", "nuclear_pool",
                                                "secreted", "membrane")
CLASSES = (NUCLEAR, SHUTTLING, POOL, SECRETED, MEMBRANE)
# name keys (downstream.signaling.catalog.name_key form); fate TFs need no entry:
# an unlisted marker is classified from its data, and nuclear is the fallback.
CLASS_CATALOG = {
    SHUTTLING: ("smad23", "smad2", "smad3", "smad4", "smad1", "smad15", "smad158", "yap1",
                "yap", "taz", "wwtr1", "yaptaz"),
    POOL: ("bcat", "bcatenin", "ctnnb1", "activebcatenin", "activebcat", "nonphosphobcatenin"),
    SECRETED: ("nodal", "cnodal", "lefty", "lefty1", "lefty2", "lefty12", "clefty", "clefty1",
               "clefty2", "clefty12", "cer1", "cerberus", "gdf3", "wnt3", "wnt3a", "bmp4",
               "dkk1", "nog", "noggin", "chrd", "chordin"),
    MEMBRANE: ("ncad", "ncadherin", "cdh2", "ecad", "ecadherin", "cdh1", "pcad", "cdh3",
               "zo1", "tjp1", "epcam", "podxl"),
}

DEFAULTS: dict = {
    "preset": "v3",                   # v3 | legacy_v2 (reproduces 2.0.1 / 1.0.1)
    "flatfield_vignetting_min": 0.85,
    "negative_match": "plate",        # plate | row | stain_set
    "distance_bin_um": 25.0,          # spatial assays: t per bin of distance from the colony edge
    "blank_margin": 50.0,
    "spot_negative_rate": 0.001,
    "spot_default_k": 8.0,
    "spot_fold_max": 1.5,
    "debris_max_fraction": 0.05,
    "saturation_max_fraction": 0.01,
    "exclude_border": True,           # nuclei touching the image edge get no v3 value
    "body_channel": None,             # marker whose cell-body mask defines ringbody; None = own
    "audit": {
        "enabled": True,
        "dapi_slope_threshold": 0.5,
        "plateau_tolerance": 0.03,
        "covariates": True,           # within-field covariate slopes (diagnostic + sensitivity)
        "min_cells": 100,
        "n_perm": 2000,
        "alpha": 0.05,
        "seed": 0,
    },
    "markers": {},
    "frozen": {},
}


def settings(cfg: dict) -> dict:
    """``downstream.measurement`` over the defaults."""
    out = copy.deepcopy(DEFAULTS)
    user = (cfg or {}).get("measurement") or {}
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    preset = str(out.get("preset") or "v3").lower()
    if preset not in ("v3", "legacy_v2"):
        raise ValueError(f"downstream.measurement.preset must be v3 or legacy_v2, got {preset!r}")
    out["preset"] = preset
    return out


def is_legacy(cfg: dict) -> bool:
    return settings(cfg)["preset"] == "legacy_v2"


def name_key(name: str) -> str:
    from .signaling.catalog import name_key as nk
    return nk(str(name))


# ---------------------------------------------------------------------------
# 1. Assembly
# ---------------------------------------------------------------------------

class Collector:
    """Gathers the per-image measurements while ``assemble`` walks the images.

    Usage inside the image loop::

        v3 = measurement.Collector(cfg)
        ...
        cell_cols, chan_cols = v3.add(field_id, dataset, result_dir, res_path,
                                      labels, uid, ch2marker, dapi_index)
        ...
        v3.write(out_dir)

    ``cell_cols`` is a dict of per-nucleus arrays for the cells table;
    ``chan_cols[ch]`` a dict of per-nucleus arrays for that channel's rows of the
    intensities table. Both are empty when the image has no v3 measurement,
    which keeps old extractions assembling (with a warning, once).
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg or {}
        self.s = settings(self.cfg)
        self.fields: list[dict] = []
        self.spots: list[pd.DataFrame] = []
        self.contrib: list[pd.DataFrame] = []
        self.n_with = self.n_without = 0

    def add(self, field_id: int, dataset: str, result_dir: str, res_path: Path, labels,
            uid: np.ndarray, ch2marker: dict, dapi_index: int) -> tuple[dict, dict]:
        res_path = Path(res_path)
        n = len(uid)
        cpath, mpath = res_path / _IMG_CELLS, res_path / _IMG_META
        if not (cpath.exists() and mpath.exists()):
            self.n_without += 1
            return {}, {}
        try:
            tab = pd.read_parquet(cpath)
            meta = json.loads(mpath.read_text())
        except Exception:                                # noqa: BLE001
            logger.exception("unreadable v3 measurement in %s: skipped", res_path)
            self.n_without += 1
            return {}, {}
        self.n_with += 1
        labels = np.asarray(labels if labels is not None else np.arange(1, n + 1)).ravel()[:n]
        pos = pd.Index(tab["label"].to_numpy()).get_indexer(labels)
        found = pos >= 0

        def take(col, dtype=np.float32):
            out = np.full(n, np.nan, dtype)
            if col in tab.columns:
                out[found] = tab[col].to_numpy(dtype)[pos[found]]
            return out

        # Flat field: when the extract step corrected this image, the corrected
        # mean is the primary value and the uncorrected one is kept beside it
        # (suffix _unc), per the decision in MEASUREMENT.md Section 5.4. Images
        # measured before 3.0.1 carry corrected means but no corrected floor;
        # their uncorrected floor is used, which is right to within the map's
        # mean (1 by construction).
        ffmeta = meta.get("flatfield") or {}
        ff_on = bool(ffmeta.get("applied")) and f"whole__ch{dapi_index}__mean_ff" in tab.columns
        ff_channels = {int(c) for c in (ffmeta.get("channels") or [])}

        def mean_of(comp_ch: str, ch: int):
            """(primary, uncorrected) mean for ``<comp>__ch<c>``."""
            raw = take(f"{comp_ch}__mean")
            if not (ff_on and ch in ff_channels) or f"{comp_ch}__mean_ff" not in tab.columns:
                return raw, None
            return take(f"{comp_ch}__mean_ff"), raw

        def floor_of(ch: int):
            raw = take(f"floor__ch{ch}")
            if not (ff_on and ch in ff_channels):
                return raw, None
            if f"floor_ff__ch{ch}" in tab.columns:
                return take(f"floor_ff__ch{ch}"), raw
            return raw, raw

        cell_cols = {g: take(g) for g in GEOMETRY}
        cell_cols["touches_border"] = np.nan_to_num(cell_cols["touches_border"]).astype(bool)
        for comp in CELL_COMPS:
            cell_cols[f"n_{comp}"] = take(f"{comp}__n")
        cell_cols["dapi_floor"] = floor_of(dapi_index)[0]
        for comp in NUCLEAR_COMPS:
            cell_cols[f"dapi_m_{comp}"] = mean_of(f"{comp}__ch{dapi_index}", dapi_index)[0]
        cell_cols["regime"] = np.full(n, meta.get("regime", ""), object)
        cell_cols["free_fraction"] = np.full(n, float(meta.get("free_fraction", np.nan)), np.float32)

        body_ch = self._body_channel(ch2marker)
        chan_cols: dict[int, dict] = {}
        for ch in ch2marker:
            if f"whole__ch{ch}__mean" not in tab.columns:
                continue
            fl, fl_unc = floor_of(int(ch))
            cols = {"floor": fl}
            if fl_unc is not None:
                cols["floor_unc"] = fl_unc
            cols["flatfield_applied"] = np.full(n, bool(ff_on and int(ch) in ff_channels))
            b = body_ch if body_ch is not None else ch
            for comp, src in ([(c_, f"{c_}__ch{ch}") for c_ in CELL_COMPS] +
                              [("ringbody", f"ringbody{b}__ch{ch}"),
                               ("territorybody", f"territorybody{b}__ch{ch}"),
                               ("ringjunc", f"ringjunc{ch}__ch{ch}"),
                               ("ringcyto", f"ringcyto{ch}__ch{ch}")]):
                m, m_unc = mean_of(src, int(ch))
                cols[f"m_{comp}"] = m
                if m_unc is not None:
                    cols[f"m_{comp}_unc"] = m_unc
                if comp not in CELL_COMPS:
                    cols[f"n_{comp}"] = take(f"{src.rsplit('__ch', 1)[0]}__n")
            cols["body_channel"] = np.full(n, b, np.float32)
            with np.errstate(invalid="ignore", divide="ignore"):
                cols["sat_nuc"] = take(f"whole__ch{ch}__nsat") / take("whole__n")
                cols["sat_ring"] = take(f"ring__ch{ch}__nsat") / take("ring__n")
            chan_cols[int(ch)] = cols

        # field × channel table
        caps = meta.get("capabilities") or {}
        prof = meta.get("profiles") or {}
        tissue_vox = float(np.nansum(take("whole__n")) + np.nansum(take("territory__n")))
        names = {**{int(k): v for k, v in ch2marker.items()}, int(dapi_index): "DAPI"}
        for ch_s, b in (meta.get("background") or {}).items():
            ch = int(ch_s)
            spot = (meta.get("spots") or {}).get(ch_s) or {}
            junc = (meta.get("junctions") or {}).get(ch_s) or {}
            body = (meta.get("body_masks") or {}).get(ch_s) or {}
            fl = b.get("floor") or {}
            self.fields.append({
                "field_id": field_id, "dataset": dataset, "result_dir": result_dir,
                "channel": ch, "marker": names.get(ch, f"ch{ch}"),
                "projection": meta.get("projection"), "regime": meta.get("regime"),
                "free_fraction": meta.get("free_fraction"),
                "n_cell_free_px": meta.get("n_cell_free_px"),
                "n_nuclei": meta.get("n_nuclei"),
                "n_z": meta.get("n_z_median_planes_per_nucleus"),
                "z_step_um": meta.get("z_step_um"), "pixel_size_um": meta.get("pixel_size_um"),
                "flatfield_applied": bool(ff_on and ch in ff_channels),
                "corezt_on": bool((caps.get("corezt") or {}).get("on")),
                "cap_on": bool((caps.get("cap") or {}).get("on")),
                "offset": (b.get("offset") or {}).get("value"),
                "offset_estimator": (b.get("offset") or {}).get("estimator"),
                "offset_upper_bound": bool((b.get("offset") or {}).get("upper_bound", False)),
                "floor_median": float(np.median(fl.get("value") or [np.nan])),
                "floor_spread": float(np.median(fl.get("spread") or [np.nan])),
                "floor_estimators": ";".join(sorted(set(map(str, fl.get("estimator") or [])))),
                "body_reference": body.get("reference"),
                "tophat_median": spot.get("tophat_median"),
                "tophat_robust_sd": spot.get("tophat_robust_sd"),
                "n_spot_candidates": spot.get("n_spots"),
                "debris_fraction": spot.get("debris_fraction_of_tissue"),
                "tissue_vox": tissue_vox,
                "ridge_fraction": junc.get("ridge_fraction"),
                "ridge_over_off": junc.get("ridge_over_off"),
                "profile_px": json.dumps(prof.get("distance_px")) if prof else None,
                "profile_mean": json.dumps((prof.get("mean") or {}).get(ch_s)) if prof else None,
                "shape_y": (meta.get("shape_zyx") or [None, None, None])[1],
                "shape_x": (meta.get("shape_zyx") or [None, None, None])[2],
                "warnings": " | ".join(meta.get("warnings") or []),
            })

        # spots and their contributions, keyed to cell_uid
        lab2uid = pd.Series(np.asarray(uid), index=labels)
        sp_path, ct_path = res_path / _IMG_SPOTS, res_path / _IMG_CONTRIB
        if sp_path.exists():
            try:
                sp = pd.read_parquet(sp_path)
                ct = pd.read_parquet(ct_path) if ct_path.exists() else pd.DataFrame()
            except Exception:                            # noqa: BLE001
                sp, ct = pd.DataFrame(), pd.DataFrame()
            if len(sp):
                sp = sp[sp["channel"].isin(list(ch2marker))].copy()
                sp["field_id"] = field_id
                sp["marker"] = sp["channel"].map(ch2marker)
                sp["cell_uid"] = lab2uid.reindex(sp["owner"].to_numpy()).to_numpy()
                self.spots.append(sp[["field_id", "marker", "channel", "id", "cell_uid",
                                      "peak_score", "n_vox", "peak_value"]])
                if len(ct):
                    ct = ct[ct["channel"].isin(list(ch2marker))]
                    score = sp.set_index(["channel", "id"])["peak_score"]
                    ct = ct.assign(
                        field_id=field_id, marker=ct["channel"].map(ch2marker),
                        cell_uid=lab2uid.reindex(ct["label"].to_numpy()).to_numpy(),
                        peak_score=score.reindex(pd.MultiIndex.from_arrays(
                            [ct["channel"], ct["id"]])).to_numpy())
                    self.contrib.append(ct[["field_id", "marker", "cell_uid", "compartment",
                                            "id", "peak_score", "n_vox", "sum"]])
        return cell_cols, chan_cols

    def _body_channel(self, ch2marker: dict) -> int | None:
        name = self.s.get("body_channel")
        if not name:
            return None
        for ch, m in ch2marker.items():
            if str(m).strip().lower() == str(name).strip().lower():
                return int(ch)
        return None

    def write(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        if self.n_without and not self.n_with:
            logger.warning("assemble: no image has a v3 measurement (measurement_cells.parquet). "
                           "Re-run 'process' (extract) with measurement.enabled: true to get the "
                           "v3 readouts; until then every marker is read as in v2.")
        elif self.n_without:
            logger.warning("assemble: %d image(s) lack a v3 measurement and carry NaN in the v3 "
                           "columns; re-run extract for them.", self.n_without)
        for name in (FIELDS_NAME, SPOTS_NAME, CONTRIB_NAME):
            (out_dir / name).unlink(missing_ok=True)
        if self.fields:
            pd.DataFrame(self.fields).to_parquet(out_dir / FIELDS_NAME, index=False)
        if self.spots:
            pd.concat(self.spots, ignore_index=True).to_parquet(out_dir / SPOTS_NAME, index=False)
        if self.contrib:
            pd.concat(self.contrib, ignore_index=True).to_parquet(out_dir / CONTRIB_NAME,
                                                                  index=False)


# ---------------------------------------------------------------------------
# 2. Small statistics
# ---------------------------------------------------------------------------

def robust_sd(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def perm_test_groups(values, groups, n_perm: int = 2000, seed: int = 0) -> float:
    """Permutation p of the between-group variance of *values* (one value per
    unit, e.g. a field median) across *groups*. NaN with < 2 groups of ≥ 1."""
    v = np.asarray(values, float)
    g = pd.Series(groups).astype(str).to_numpy()
    ok = np.isfinite(v)
    v, g = v[ok], g[ok]
    codes, uniq = pd.factorize(g)
    if len(uniq) < 2 or v.size < 3:
        return np.nan

    def stat(c):
        means = np.bincount(c, weights=v) / np.bincount(c)
        sizes = np.bincount(c)
        return float(np.sum(sizes * (means - v.mean()) ** 2))

    obs = stat(codes)
    rng = np.random.default_rng(seed)
    hits = sum(stat(rng.permutation(codes)) >= obs - 1e-12 for _ in range(n_perm))
    return float((hits + 1) / (n_perm + 1))


def pooled_within_slope(y, x, group) -> tuple[float, int]:
    """Slope of y on x after removing each group's mean (pooled within-group OLS)."""
    df = pd.DataFrame({"y": y, "x": x, "g": group}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 10:
        return np.nan, len(df)
    df["xc"] = df["x"] - df.groupby("g")["x"].transform("mean")
    df["yc"] = df["y"] - df.groupby("g")["y"].transform("mean")
    sxx = float((df["xc"] ** 2).sum())
    return (float((df["xc"] * df["yc"]).sum() / sxx) if sxx > 0 else np.nan), len(df)


def hill_ec50(dose, response) -> float:
    """EC50 of a 4-parameter Hill fit to (dose, response) medians; NaN if it fails.
    Zero doses anchor the bottom and are left out of the log-dose fit."""
    from scipy.optimize import curve_fit
    d = np.asarray(dose, float)
    r = np.asarray(response, float)
    ok = np.isfinite(d) & np.isfinite(r)
    d, r = d[ok], r[ok]
    pos = d > 0
    if pos.sum() < 4 or np.ptp(r) <= 0:
        return np.nan
    bottom0 = float(np.median(r[~pos])) if (~pos).any() else float(r.min())

    def f(x, b, t, lec, h):
        return b + (t - b) / (1 + 10 ** ((lec - np.log10(x)) * h))

    try:
        p, _ = curve_fit(f, d[pos], r[pos],
                         p0=[bottom0, float(r.max()), float(np.median(np.log10(d[pos]))), 1.0],
                         maxfev=20000)
        ec = 10 ** p[2]
        lo, hi = d[pos].min() / 100, d[pos].max() * 100
        return float(ec) if lo < ec < hi and p[3] > 0 else np.nan
    except Exception:                                     # noqa: BLE001
        return np.nan


# ---------------------------------------------------------------------------
# 3. The audit
# ---------------------------------------------------------------------------

class Audit:
    """Everything the ``measurement`` step decides, for one assembled analysis."""

    def __init__(self, data, cfg: dict, out_dir: Path, controls=None, datasets=None,
                 experiment_root: Path | None = None):
        from .aggregate import condition_columns, condition_label
        from .controls import Controls
        self.data = data
        self.cfg = cfg or {}
        self.s = settings(self.cfg)
        self.a = self.s["audit"]
        self.out = Path(out_dir)
        self.datasets = datasets or []
        self.root = Path(experiment_root) if experiment_root else None
        self.controls = controls if controls is not None else Controls(data.cells, self.cfg)
        cells = data.cells
        self.cond_cols = [c for c in condition_columns(cells, self.cfg.get("conditions") or {})
                          if c in cells.columns]
        self.cond = (condition_label(cells, self.cond_cols).astype(str).to_numpy()
                     if self.cond_cols else np.full(len(cells), "all", object))
        self.decisions: dict[str, dict] = {}
        self.rows: list[dict] = []                     # flat decision table
        self.notes: list[str] = []
        self.frozen = self._load_frozen()
        self.fields = (pd.read_parquet(self.out / FIELDS_NAME)
                       if (self.out / FIELDS_NAME).exists() else pd.DataFrame())
        self.spots = (pd.read_parquet(self.out / SPOTS_NAME)
                      if (self.out / SPOTS_NAME).exists() else pd.DataFrame())
        self.contrib = (pd.read_parquet(self.out / CONTRIB_NAME)
                        if (self.out / CONTRIB_NAME).exists() else pd.DataFrame())

    # -- helpers ------------------------------------------------------------

    def _load_frozen(self) -> dict:
        frozen = dict(self.s.get("frozen") or {})
        if not frozen and self.root is not None and (self.root / FROZEN_NAME).exists():
            import yaml
            try:
                raw = yaml.safe_load((self.root / FROZEN_NAME).read_text()) or {}
                frozen = dict(raw.get("units") or {})
            except Exception:                            # noqa: BLE001
                logger.exception("unreadable %s: decisions re-made", FROZEN_NAME)
        return frozen

    def unit_key(self, seg_mode, marker) -> str:
        return f"{seg_mode}|{marker}"

    def explicit(self, marker: str) -> dict:
        return dict((self.s.get("markers") or {}).get(str(marker)) or {})

    def cell_col(self, col: str, uid) -> np.ndarray:
        return self.data.cells[col].to_numpy()[np.asarray(uid)]

    # -- classification -----------------------------------------------------

    def classify(self, marker: str, block: pd.DataFrame) -> tuple[str, str]:
        exp = self.explicit(marker).get("class")
        if exp:
            if exp not in CLASSES:
                raise ValueError(f"measurement.markers.{marker}.class must be one of {CLASSES}")
            return exp, "config"
        from .signaling.catalog import classify as sig_classify, NC as SIG_NC, NUCLEAR as SIG_NUC
        m = sig_classify(str(marker), self.cfg)
        if m is not None:
            return (SHUTTLING if m.readout == SIG_NC else POOL if m.readout == SIG_NUC
                    else NUCLEAR), "signaling catalog"
        key = name_key(marker)
        for cls, keys in CLASS_CATALOG.items():
            if key in keys:
                return cls, "class catalog"
        # from the data: where is the light above the floor in the brightest cells?
        core = (block["m_core1.3"] - block["floor"]).to_numpy(float)
        ring = (block["m_ring"] - block["floor"]).to_numpy(float)
        ok = np.isfinite(core) & np.isfinite(ring)
        if ok.sum() < 50:
            return NUCLEAR, "default (too few cells to classify)"
        top = core[ok] >= np.quantile(core[ok], 0.9)
        c, r = np.median(core[ok][top]), np.median(ring[ok][top])
        ratio = r / c if c > 0 else np.inf
        if ratio > 1.0:
            return SECRETED, f"data: ring/core {ratio:.2f} > 1 in the brightest decile"
        return NUCLEAR, f"data: ring/core {ratio:.2f} ≤ 1 in the brightest decile"

    # -- per-marker pieces ----------------------------------------------------

    def analysable(self, block: pd.DataFrame) -> np.ndarray:
        uid = block["cell_uid"].to_numpy()
        tb = (self.cell_col("touches_border", uid) if "touches_border" in self.data.cells
              else np.zeros(len(uid)))
        ok = ~(pd.Series(tb).fillna(False).astype(bool).to_numpy())
        sat = block["sat_nuc"].to_numpy(float)
        ok &= ~(sat > float(self.s["saturation_max_fraction"]))
        return ok

    def plateau(self, block: pd.DataFrame, neg: np.ndarray, cls: str) -> tuple[str, dict]:
        """Erosion depth: the smallest after which the next step changes the
        value by < tolerance (median over the brighter half of conditions)."""
        tol = float(self.a["plateau_tolerance"])
        cand = [c for c in ("whole", "core0.65", "core1.3", "core2")
                if f"m_{c}" in block and block[f"m_{c}"].notna().mean() > 0.5]
        uid = block["cell_uid"].to_numpy()
        cond = self.cond[uid]
        ok = self.analysable(block) & ~neg
        med = {}
        for c in cand:
            v = (block[f"m_{c}"] - block["floor"]).to_numpy(float)
            med[c] = pd.Series(v[ok]).groupby(cond[ok]).median()
        evidence = {"candidates": cand, "change": {}}
        if not cand:
            return "whole", evidence
        base = med[cand[0]]
        bright = base[base >= base.median()].index if len(base) else []
        choice = cand[-1]
        for a_, b_ in zip(cand[:-1], cand[1:]):
            ra = med[a_].reindex(bright)
            rb = med[b_].reindex(bright)
            with np.errstate(invalid="ignore", divide="ignore"):
                ch = float(np.nanmedian(np.abs(rb / ra - 1))) if len(bright) else np.nan
            evidence["change"][f"{a_}->{b_}"] = ch
            if np.isfinite(ch) and ch < tol:
                choice = a_
                break
        evidence["medians"] = {c: {str(k): float(v) for k, v in med[c].items()} for c in cand}
        # rim / core: the leakage the erosion is there to remove
        if "m_rim" in block:
            rim = (block["m_rim"] - block["floor"]).to_numpy(float)
            core = (block[f"m_{choice}"] - block["floor"]).to_numpy(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                rr = pd.Series(rim[ok]).groupby(cond[ok]).median().reindex(bright) / \
                    pd.Series(core[ok]).groupby(cond[ok]).median().reindex(bright)
            evidence["rim_over_core"] = float(np.nanmedian(rr)) if len(rr) else np.nan
        if cls == POOL and "m_corezt" in block and block["m_corezt"].notna().mean() > 0.5:
            evidence["pool_rule"] = "nuclear_pool: corezt (apical/basal planes dropped)"
            return "corezt", evidence
        return choice, evidence

    def tissue_floor(self, block: pd.DataFrame, value: np.ndarray, neg: np.ndarray,
                     marker: str) -> tuple[np.ndarray, pd.DataFrame, str]:
        """Per-cell t (NaN where no negative covers the cell), the t table, and
        the source. Keys: seg_mode, stain_set, plate (and row / distance bin)."""
        uid = block["cell_uid"].to_numpy()
        cells = self.data.cells
        source = "negative control (" + self.controls.source_for(marker) + ")"
        ref = neg.copy()
        if not ref.any():
            for flag, label in (("secondary_only", "secondary-only wells"),
                                ("unstained", "unstained wells")):
                if flag in cells.columns:
                    f = cells[flag].astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy()[uid]
                    if f.any():
                        ref, source = f, label
                        break
        if not ref.any():
            return np.full(len(block), np.nan), pd.DataFrame(), "none"
        keys = [k for k in ("seg_mode", "stain_set", "plate_id") if k in cells.columns]
        match = str(self.s.get("negative_match", "plate"))
        if match == "row" and "row" in cells.columns:
            keys.append("row")
        elif match == "stain_set":
            keys = [k for k in keys if k != "plate_id"]
        kdf = pd.DataFrame({k: cells[k].astype(str).to_numpy()[uid] for k in keys})
        binw = float(self.s.get("distance_bin_um") or 0)
        spatial = "dist_edge_um" in cells.columns and binw > 0
        if spatial:
            d = cells["dist_edge_um"].to_numpy(float)[uid]
            kdf["dist_bin"] = np.where(np.isfinite(d), np.floor(d / binw) * binw, np.nan)
        ok = self.analysable(block) & np.isfinite(value)
        t = np.full(len(block), np.nan)
        rows = []
        coarse = keys
        gk = kdf[coarse].agg("|".join, axis=1).to_numpy() if coarse else np.full(len(block), "all")
        tab_c = pd.Series(value[ref & ok]).groupby(gk[ref & ok]).agg(["median", "size"])
        # pooled fallback (seg_mode only) when a key has no negative
        pool = pd.Series(value[ref & ok]).groupby(
            kdf["seg_mode"].to_numpy()[ref & ok] if "seg_mode" in kdf else np.zeros((ref & ok).sum())
        ).median()
        for k in np.unique(gk):
            sel = gk == k
            if k in tab_c.index and tab_c.loc[k, "size"] >= 20:
                t[sel] = tab_c.loc[k, "median"]
                rows.append({"key": k, "bin": None, "t": float(tab_c.loc[k, "median"]),
                             "n_neg": int(tab_c.loc[k, "size"]), "level": "key"})
            else:
                sm = kdf["seg_mode"].to_numpy()[sel][0] if "seg_mode" in kdf else 0
                if sm in pool.index:
                    t[sel] = pool.loc[sm]
                    rows.append({"key": k, "bin": None, "t": float(pool.loc[sm]),
                                 "n_neg": 0, "level": "pooled over plates/stain sets"})
        if spatial:
            for k in np.unique(gk):
                sel_k = gk == k
                bins = kdf["dist_bin"].to_numpy()
                for bv in np.unique(bins[sel_k & np.isfinite(bins)]):
                    sel = sel_k & (bins == bv)
                    r = sel & ref & ok
                    if r.sum() >= 50:
                        t[sel] = float(np.median(value[r]))
                        rows.append({"key": k, "bin": float(bv), "t": float(np.median(value[r])),
                                     "n_neg": int(r.sum()), "level": "distance bin"})
            source += f", per {binw:g} µm of distance from the colony edge"
        return t, pd.DataFrame(rows), source

    # spots -------------------------------------------------------------------

    def spot_rule(self, marker: str, seg_mode: str, block: pd.DataFrame, neg: np.ndarray,
                  comp: str) -> dict:
        exp = self.explicit(marker).get("spots")
        frozen = self.frozen.get(self.unit_key(seg_mode, marker), {})
        out = {"policy": "keep", "k": np.nan, "reason": "", "p": np.nan, "fold": np.nan,
               "source": "audit"}
        if not len(self.spots):
            out["reason"] = "no spot candidates measured"
            return out
        uid = block["cell_uid"].to_numpy()
        fids = np.unique(self.cell_col("field_id", uid))
        sp = self.spots[(self.spots["marker"].astype(str) == marker) &
                        self.spots["field_id"].isin(fids)]
        fl = self.fields[(self.fields["marker"].astype(str) == marker) &
                         self.fields["field_id"].isin(fids)] if len(self.fields) else pd.DataFrame()
        field_of = self.cell_col("field_id", uid)
        neg_fields = pd.Series(neg).groupby(field_of).mean()
        neg_fields = set(neg_fields[neg_fields > 0.5].index)
        # 1. calibrate k on the negatives
        rate = float(self.s["spot_negative_rate"])
        if neg_fields and len(fl):
            tv = float(fl[fl["field_id"].isin(neg_fields)]["tissue_vox"].sum())
            sn = sp[sp["field_id"].isin(neg_fields)]
            grid = np.arange(5.0, 60.01, 0.5)
            frac = np.array([sn.loc[sn["peak_score"] >= k, "n_vox"].sum() / max(tv, 1) for k in grid])
            ok = np.nonzero(frac <= rate)[0]
            out["k"] = float(grid[ok[0]]) if ok.size else float(grid[-1])
            out["calibration"] = {"k": grid.tolist(), "flagged_fraction": frac.tolist()}
            out["k_source"] = f"{rate:g} of negative-tissue voxels"
        else:
            out["k"] = float(self.s["spot_default_k"])
            out["k_source"] = "default (no negative control)"
        if "spot_k" in frozen and not exp:
            out["k"], out["k_source"] = float(frozen["spot_k"]), "frozen"
        k = out["k"]
        # 2. density per field vs condition
        sk = sp[(sp["peak_score"] >= k) & sp["cell_uid"].notna()]
        n_cells = pd.Series(1, index=field_of).groupby(level=0).sum()
        dens = (sk.groupby("field_id").size().reindex(n_cells.index).fillna(0) / n_cells)
        fcond = pd.Series(self.cond[uid]).groupby(field_of).first().reindex(dens.index)
        out["density_by_condition"] = {str(c): float(v) for c, v in
                                       dens.groupby(fcond.to_numpy()).median().items()}
        out["p"] = perm_test_groups(dens.to_numpy(), fcond.to_numpy(), int(self.a["n_perm"]),
                                    int(self.a["seed"]))
        med = dens.groupby(fcond.to_numpy()).median()
        if neg_fields:
            nd = float(dens[dens.index.isin(neg_fields)].median())
            mx = float(med.max())
            out["fold"] = (mx / nd) if nd > 0 else (np.inf if mx > 0 else 1.0)
        else:
            out["fold"] = float(med.max() / med.min()) if len(med) and med.min() > 0 else np.inf
        # 3. decide
        indep = (np.isfinite(out["p"]) and out["p"] >= float(self.a["alpha"])
                 and out["fold"] < float(self.s["spot_fold_max"]))
        out["policy"] = "remove" if indep else "keep"
        out["reason"] = (f"spot density does not depend on condition (p = {out['p']:.3g}, "
                         f"largest/negative {out['fold']:.2f} < {self.s['spot_fold_max']})"
                         if indep else
                         f"spot density depends on condition (p = {out['p']:.3g}, "
                         f"largest/negative {out['fold']:.2f}): spots kept, spots per cell "
                         "reported as a readout")
        if not np.isfinite(out["p"]):
            out["policy"], out["reason"] = "keep", "too few fields or conditions to test: kept"
        if exp:
            out["policy"], out["source"] = str(exp), "config"
        elif "spots" in frozen:
            out["policy"], out["source"] = str(frozen["spots"]), "frozen"
        return out

    def spot_free(self, block: pd.DataFrame, marker: str, comp: str, k: float) -> np.ndarray:
        """Compartment mean with the spots (peak score ≥ k) removed, exactly:
        (n·mean − Σ spot sum) / (n − Σ spot voxels)."""
        mean = block[f"m_{comp}"].to_numpy(float)
        if not len(self.contrib) or not np.isfinite(k):
            return mean
        ncol = f"n_{comp}"
        n = (block[ncol].to_numpy(float) if ncol in block
             else self.cell_col(ncol, block["cell_uid"].to_numpy()).astype(float))
        ct = self.contrib[(self.contrib["marker"].astype(str) == marker) &
                          (self.contrib["peak_score"] >= k)]
        uidb = block["cell_uid"].to_numpy()
        if comp in MARKER_COMPS:
            # ringbody<b> / ringjunc<c>: the compartment of the channel this row used
            bch = (block["body_channel"].to_numpy(float) if comp in ("ringbody", "territorybody")
                   else block["channel"].to_numpy(float))
            want = pd.Series([f"{comp}{int(b)}" if np.isfinite(b) else "" for b in bch], index=uidb)
            ct = ct[ct["compartment"].astype(str).str.startswith(comp)]
            ct = ct[ct["compartment"].astype(str).to_numpy() ==
                    want.reindex(ct["cell_uid"].to_numpy()).to_numpy()]
        else:
            ct = ct[ct["compartment"].astype(str) == comp]
        if not len(ct):
            return mean
        agg = ct.groupby("cell_uid")[["n_vox", "sum"]].sum()
        pos = pd.Index(agg.index).get_indexer(uidb)
        hit = pos >= 0
        out = mean.copy()
        nv = agg["n_vox"].to_numpy(float)[pos[hit]]
        sm = agg["sum"].to_numpy(float)[pos[hit]]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[hit] = np.where(n[hit] - nv > 0, (n[hit] * mean[hit] - sm) / (n[hit] - nv), np.nan)
        return out

    def spots_per_cell(self, block: pd.DataFrame, marker: str, k: float) -> np.ndarray:
        if not len(self.spots) or not np.isfinite(k):
            return np.full(len(block), np.nan)
        sp = self.spots[(self.spots["marker"].astype(str) == marker) &
                        (self.spots["peak_score"] >= k) & self.spots["cell_uid"].notna()]
        cnt = sp.groupby("cell_uid").size()
        return cnt.reindex(block["cell_uid"].to_numpy()).fillna(0).to_numpy(float)

    def floor_checks(self) -> pd.DataFrame:
        """Plate-level check of the per-field floors (MEASUREMENT.md Section 4).

        A mixed field's cell-free pixels can still be tissue: on the AW65 lateral
        mesoderm (b-catenin in all cytoplasm, stacks trimmed to the tissue) mixed
        fields read 848 counts against 590 in sparse fields and an offset of 545.
        Reference fields are those whose floor cannot be inside tissue: empty planes,
        or cell-free pixels of a sparse field. A mixed field whose cell-free floor
        exceeds the reference haze by more than 5 robust SD of the reference fields
        and by more than 25 % of the haze gets its own offset plus the reference
        haze instead. Returns one row per field × channel replaced, with the shift."""
        f = self.fields
        need = {"floor_estimators", "regime", "floor_median", "offset", "projection"}
        if not len(f) or not need <= set(f.columns):
            return pd.DataFrame()
        rows = []
        for (proj, ch), part in f.groupby(["projection", "channel"], dropna=False):
            est = part["floor_estimators"].astype(str)
            ref = part[est.str.contains("empty_planes") |
                       ((part["regime"] == "sparse") & est.str.contains("cell_free"))]
            cand = part[(part["regime"] == "mixed") & est.str.contains("cell_free")]
            if len(ref) < 3 or not len(cand):
                continue
            haze = ref["floor_median"].astype(float) - ref["offset"].astype(float)
            h0, sd = float(np.median(haze)), robust_sd(haze)
            for _, r in cand.iterrows():
                h = float(r["floor_median"]) - float(r["offset"])
                if h - h0 > max(5 * (sd if np.isfinite(sd) else 0), 0.25 * max(h0, 1.0)):
                    rows.append({"field_id": int(r["field_id"]), "channel": int(ch),
                                 "marker": r["marker"], "projection": proj,
                                 "floor_cell_free": float(r["floor_median"]),
                                 "floor_used": float(r["offset"]) + h0,
                                 "shift": float(r["offset"]) + h0 - float(r["floor_median"]),
                                 "reference_fields": len(ref), "reference_haze": h0})
        return pd.DataFrame(rows)

    def debris_fields(self, marker: str, uid) -> set:
        """Fields left out for debris: above ``debris_max_fraction`` AND an outlier
        (robust z > 3.5) among fields of the same condition.

        A fixed cut alone is condition-dependent: a bright nuclear stain forms large
        top-hat objects that the extract step counts as debris (SMAD2/3 at 1 ng/mL
        Activin: 11 % of tissue, against 5 % in the negative), so the cut would drop
        the top dose. Debris is an accident of one field, so it is judged against the
        field's own condition, like any field QC."""
        if not len(self.fields) or "debris_fraction" not in self.fields:
            return set()
        ff = self.fields[self.fields["marker"].astype(str) == marker][["field_id", "debris_fraction"]]
        fids = np.unique(self.cell_col("field_id", uid))
        ff = ff[ff["field_id"].isin(fids)].drop_duplicates("field_id").set_index("field_id")
        if not len(ff):
            return set()
        fcond = pd.Series(self.cond[uid]).groupby(self.cell_col("field_id", uid)).first()
        x = ff["debris_fraction"].astype(float)
        g = fcond.reindex(x.index).to_numpy()
        med = x.groupby(g).transform("median")
        mad = x.groupby(g).transform(lambda v: robust_sd(v) if len(v) > 2 else np.nan)
        z = (x - med) / np.maximum(mad.fillna(0.005), 0.005)    # SD floored at 0.5 % of tissue
        bad = (x > float(self.s["debris_max_fraction"])) & (z > 3.5)
        return set(int(f) for f in x.index[bad.fillna(False).to_numpy()])

    # nuclear stain ------------------------------------------------------------

    def dapi_rule(self, block: pd.DataFrame, value: np.ndarray, comp: str, neg: np.ndarray,
                  marker: str, seg_mode: str) -> dict:
        uid = block["cell_uid"].to_numpy()
        dcomp = comp if comp in NUCLEAR_COMPS else "whole"
        D = self.cell_col(f"dapi_m_{dcomp}", uid).astype(float) - \
            self.cell_col("dapi_floor", uid).astype(float)
        field = self.cell_col("field_id", uid)
        cond = self.cond[uid]
        ok = self.analysable(block) & np.isfinite(D) & np.isfinite(value)
        # mitotic / apoptotic: bright, small nuclei
        nv = self.cell_col("n_whole", uid).astype(float)
        dfr = pd.DataFrame({"D": D, "n": nv, "f": field})
        fmed = dfr.groupby("f")["D"].transform("median").to_numpy()
        fsd = dfr.groupby("f")["D"].transform(lambda x: robust_sd(x)).to_numpy()
        nmed = dfr.groupby("f")["n"].transform("median").to_numpy()
        mitotic = (D > fmed + 3 * fsd) & (nv < 0.5 * nmed)
        ok &= ~mitotic
        out = {"n_mitotic_excluded": int(mitotic.sum()), "compartment_dapi": dcomp}
        lm = np.log(np.where(value > 0, value, np.nan))
        ld = np.log(np.where(D > 0, D, np.nan))
        minc = int(self.a["min_cells"])
        bw = {}
        sel = ok & neg & np.isfinite(lm) & np.isfinite(ld)
        if sel.sum() >= minc:
            bw["negative"] = pooled_within_slope(lm[sel], ld[sel], field[sel])[0]
        # the positive condition with the lowest cell-to-cell spread
        best, best_sd = None, np.inf
        for c in np.unique(cond[ok & ~neg]):
            s_ = ok & ~neg & (cond == c)
            if s_.sum() < minc or np.mean(value[s_] > 0) < 0.9:
                continue
            sd = robust_sd(lm[s_])
            if sd < best_sd:
                best, best_sd = c, sd
        if best is not None:
            s_ = ok & (cond == best) & np.isfinite(lm) & np.isfinite(ld)
            bw["positive"] = pooled_within_slope(lm[s_], ld[s_], field[s_])[0]
            out["positive_reference"] = str(best)
        out["beta_w"] = {k: float(v) for k, v in bw.items()}
        # field level
        fm = pd.DataFrame({"lm": lm, "ld": ld, "f": field, "c": cond})[ok].groupby("f").agg(
            lm=("lm", "median"), ld=("ld", "median"), c=("c", "first")).dropna()
        out["beta_f"] = pooled_within_slope(fm["lm"], fm["ld"], fm["c"])[0] if len(fm) >= 6 else np.nan
        dfield = pd.DataFrame({"D": D, "f": field, "c": cond})[ok].groupby("f").agg(
            D=("D", "median"), c=("c", "first"))
        out["p_dapi_condition"] = perm_test_groups(dfield["D"], dfield["c"], int(self.a["n_perm"]),
                                                   int(self.a["seed"]))
        thr = float(self.a["dapi_slope_threshold"])
        vals = [v for v in out["beta_w"].values() if np.isfinite(v)]
        if vals and all(v > thr for v in vals):
            space, why = DAPI_CELL, f"within-field slope β_w {', '.join(f'{v:.2f}' for v in vals)} > {thr}"
        elif (np.isfinite(out["beta_f"]) and out["beta_f"] > thr and
              np.isfinite(out["p_dapi_condition"]) and out["p_dapi_condition"] >= float(self.a["alpha"])):
            space, why = DAPI_FIELD, (f"field slope β_f {out['beta_f']:.2f} > {thr} and field "
                                      f"DAPI independent of condition (p = {out['p_dapi_condition']:.3g})")
        else:
            parts = [f"β_w {', '.join(f'{v:.2f}' for v in vals) or 'n/a'}",
                     f"β_f {out['beta_f']:.2f}" if np.isfinite(out["beta_f"]) else "β_f n/a"]
            if np.isfinite(out["p_dapi_condition"]) and out["p_dapi_condition"] < float(self.a["alpha"]):
                parts.append(f"field DAPI depends on condition (p = {out['p_dapi_condition']:.3g})")
            space, why = BGSUB, "no correction: " + "; ".join(parts)
        out["space"], out["reason"] = space, why
        # corrected values (always computed: sensitivity)
        dmed = float(np.nanmedian(D[ok])) if ok.any() else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            out["_dapi_cell"] = np.where(D > 0, value / D * dmed, np.nan)
            fmedD = pd.Series(np.where(ok, D, np.nan)).groupby(field).transform("median").to_numpy()
            out["_dapi_field"] = value * float(np.nanmedian(dfield["D"])) / fmedD
        out["_dapi"] = D
        return out

    # cross-channel nonspecific components --------------------------------------

    def cross_channel(self, wide_ring: pd.DataFrame, marker: str, neg: pd.Series) -> list[dict]:
        rows = []
        if marker not in wide_ring.columns:
            return rows
        sub = wide_ring[neg.reindex(wide_ring.index).fillna(False).to_numpy()]
        for other in wide_ring.columns:
            if other == marker:
                continue
            d = sub[[marker, other]].dropna()
            if len(d) < int(self.a["min_cells"]):
                continue
            x, y = d[other].to_numpy(float), d[marker].to_numpy(float)
            r = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else np.nan
            k = float(np.cov(x, y)[0, 1] / np.var(x)) if np.var(x) > 0 else np.nan
            rows.append({"marker": marker, "other": other, "slope_k": k, "r": r, "n": len(d),
                         "component": bool(np.isfinite(r) and r > 0.3 and k > 0)})
        return rows

    # covariates ------------------------------------------------------------------

    def covariates(self, block: pd.DataFrame, value: np.ndarray) -> tuple[dict, np.ndarray]:
        uid = block["cell_uid"].to_numpy()
        cov = {}
        for c in ("height_um", "volume_um3", "n_neighbors_15um", "stacked_fraction"):
            if c in self.data.cells:
                x = self.cell_col(c, uid).astype(float)
                if c == "volume_um3":
                    x = np.log(np.where(x > 0, x, np.nan))
                if np.nanstd(x) > 0:
                    cov[c] = x
        field = self.cell_col("field_id", uid)
        ok = self.analysable(block) & np.isfinite(value)
        for x in cov.values():
            ok &= np.isfinite(x)
        if not cov or ok.sum() < 50:
            return {}, value
        X = np.column_stack([pd.Series(x[ok]).groupby(field[ok]).transform(lambda s: s - s.mean())
                             for x in cov.values()])
        y = pd.Series(value[ok]).groupby(field[ok]).transform(lambda s: s - s.mean()).to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        sd_y = float(np.std(y)) or 1.0
        slopes = {k: {"slope": float(b), "per_sd_of_covariate_in_sd_of_value":
                      float(b * np.std(X[:, i]) / sd_y)} for i, (k, b) in enumerate(zip(cov, beta))}
        adj = value.copy()
        Xall = np.column_stack([pd.Series(x).groupby(field).transform(lambda s: s - s.mean())
                                for x in cov.values()])
        good = np.all(np.isfinite(Xall), axis=1) & np.isfinite(value)
        adj[good] = value[good] - Xall[good] @ beta
        return slopes, adj

    # ring edges from the field profiles ---------------------------------------------

    def ring_edges(self, marker: str, fids) -> dict:
        if not len(self.fields) or "profile_mean" not in self.fields:
            return {}
        fl = self.fields[(self.fields["marker"].astype(str) == marker) &
                         self.fields["field_id"].isin(fids) & self.fields["profile_mean"].notna()]
        if not len(fl):
            return {}
        d = np.array(json.loads(fl["profile_px"].iloc[0]))
        prof = np.array([np.array(json.loads(p), float) - f for p, f in
                         zip(fl["profile_mean"], fl["floor_median"])])
        m = np.nanmedian(prof, axis=0)
        px = float(np.nanmedian(fl["pixel_size_um"].astype(float)))
        out = {"distance_px": d.tolist(), "median_profile": m.tolist(), "pixel_size_um": px}
        outside = d > 0
        mo = m[outside]
        if np.isfinite(mo).sum() >= 4:
            # inner edge: where the outward slope has decayed to 10 % of its value at the edge
            slope = np.abs(np.diff(m))
            edge = int(np.argmax(slope[(d[:-1] >= -2) & (d[:-1] <= 1)]))
            s_edge = slope[(d[:-1] >= -2) & (d[:-1] <= 1)][edge]
            after = np.nonzero((d[:-1] >= 1) & (slope < 0.1 * s_edge))[0]
            out["inner_edge_um"] = float(d[after[0]] * px) if after.size else None
            # outer edge (membrane stains): the profile peak outside the nucleus
            k = int(np.nanargmax(mo))
            out["peak_outside_um"] = float(d[outside][k] * px)
        return out

    # flat field -------------------------------------------------------------------

    def flatfield(self) -> list[dict]:
        """Scope-level flat-field estimate and QC from the per-image grids."""
        from scipy import ndimage as ndi
        if not len(self.fields):
            return []
        use_free = "in_colony" in self.data.cells.columns
        rows, maps = [], {}
        dirs = {ds.name: Path(ds.directory) for ds in self.datasets}
        f0 = self.fields.drop_duplicates(["field_id", "channel"])
        cells = self.data.cells
        seg_of = cells.groupby("field_id", observed=True)["seg_mode"].first().astype(str)
        for (seg, ch), part in f0.assign(seg=f0["field_id"].map(seg_of)).groupby(
                ["seg", "channel"], observed=True):
            grids, fids = [], []
            for _, r in part.iterrows():
                p = dirs.get(str(r["dataset"]), Path(".")) / str(r["result_dir"]) / _IMG_FFQC
                if not p.exists():
                    continue
                try:
                    z = np.load(p)
                    g = z[f"{'free' if use_free else 'all'}_ch{int(ch)}"]
                except Exception:                        # noqa: BLE001
                    continue
                grids.append(np.asarray(g, float))
                fids.append(int(r["field_id"]))
            if len(grids) < 6:
                continue
            G = np.stack(grids)
            if not np.isfinite(G).any():
                continue
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                F = np.nanmedian(G, axis=0)
                half_a = np.nanmedian(G[0::2], axis=0)
                half_b = np.nanmedian(G[1::2], axis=0)
            if np.isfinite(F).sum() < 20:
                continue
            fit = _poly_fit(F, 4)
            fit = fit / np.nanmean(fit)
            okh = np.isfinite(half_a) & np.isfinite(half_b)
            r_split = float(np.corrcoef(half_a[okh], half_b[okh])[0, 1]) if okh.sum() > 10 else np.nan
            g = fit.shape[0]
            c = fit[g // 2 - 2:g // 2 + 2, g // 2 - 2:g // 2 + 2].mean()
            corners = np.mean([fit[:3, :3].mean(), fit[:3, -3:].mean(), fit[-3:, :3].mean(),
                               fit[-3:, -3:].mean()])
            # mean F at cell positions per field, against condition
            fsel = cells[cells["field_id"].isin(fids)]
            shape = self._image_shape(fsel)
            if shape is not None:
                iy = np.clip((fsel["cy"].to_numpy(float) / shape[0] * g).astype(int), 0, g - 1)
                ix = np.clip((fsel["cx"].to_numpy(float) / shape[1] * g).astype(int), 0, g - 1)
                fv = fit[iy, ix]
                per = pd.Series(fv).groupby(fsel["field_id"].to_numpy()).mean()
                fc = pd.Series(self.cond[fsel["cell_uid"].to_numpy()]).groupby(
                    fsel["field_id"].to_numpy()).first().reindex(per.index)
                p_cond = perm_test_groups(per.to_numpy(), fc.to_numpy(), int(self.a["n_perm"]),
                                          int(self.a["seed"]))
                cv_cells = (float(np.nanstd(fv) / np.nanmean(fv)) if np.isfinite(fv).any()
                            else np.nan)
            else:
                p_cond, cv_cells = np.nan, np.nan
            ratio = float(corners / c) if c > 0 else np.nan
            vmin = float(self.s["flatfield_vignetting_min"])
            reasons = []
            if np.isfinite(ratio) and ratio < vmin:
                reasons.append(f"corner/center {ratio:.2f} < {vmin}")
            if np.isfinite(p_cond) and p_cond < float(self.a["alpha"]):
                reasons.append(f"cell positions in the field differ by condition (p = {p_cond:.3g})")
            if use_free:
                reasons.append("position-dependent readouts (colony profiles)")
            rows.append({"seg_mode": seg, "channel": int(ch), "n_fields": len(grids),
                         "source": "cell-free surface" if use_free else "all pixels",
                         "corner_over_center": ratio, "cv": float(np.nanstd(fit)),
                         "split_half_r": r_split, "cv_at_cells": cv_cells,
                         "p_position_vs_condition": p_cond,
                         "predicted_added_log_sd": cv_cells,
                         "recommend": "apply (scope-level map, by path)" if reasons else "not needed",
                         "reason": "; ".join(reasons) or "levels, contrasts and EC50s unaffected"})
            maps[f"{seg}_ch{int(ch)}"] = fit.astype(np.float32)
            maps[f"{seg}_ch{int(ch)}_raw"] = F.astype(np.float32)
        if maps:
            np.savez_compressed(self.out / FLATFIELD_NAME, **maps)
            # one file per projection with ch<c> keys: usable as measurement.flatfield_map
            for seg in {k.split("_ch")[0] for k in maps}:
                usable = {f"ch{k.split('_ch')[1]}": v for k, v in maps.items()
                          if k.startswith(f"{seg}_ch") and not k.endswith("_raw")}
                np.savez_compressed(self.out / f"flatfield_map_{seg}.npz", **usable)
        return rows

    def _image_shape(self, cells) -> tuple | None:
        if len(self.fields) and "shape_y" in self.fields and self.fields["shape_y"].notna().any():
            return (float(self.fields["shape_y"].median()), float(self.fields["shape_x"].median()))
        if len(cells):                                   # the largest centroid seen
            return (float(cells["cy"].max()) + 1, float(cells["cx"].max()) + 1)
        return None

    # -- the run -----------------------------------------------------------------

    def run(self) -> dict:
        data = self.data
        intens = data.intensities
        if "floor" not in intens.columns or intens["floor"].notna().sum() == 0:
            self.notes.append("no v3 per-image measurement in this analysis: every marker is "
                              "read as in v2 (re-run extract with measurement.enabled: true)")
            logger.warning("measurement: %s", self.notes[-1])
            return {}
        cells = data.cells
        seg = cells["seg_mode"].astype(str).to_numpy() if "seg_mode" in cells else np.full(len(cells), "?")
        new = {c: np.full(len(intens), np.nan, np.float32) for c in
               (BGSUB, ABOVE_NEG, DAPI_FIELD, DAPI_CELL, NC, V3, V3_UNC, "t_floor",
                "spots_per_cell", "content")}
        comp_col = np.full(len(intens), "", object)
        resolved: dict[str, dict] = {}
        sens_rows, cross_rows, t_rows, cov_rows, edge_rows = [], [], [], [], []
        marker_arr = intens["marker"].astype(str).to_numpy()
        uid_all = intens["cell_uid"].to_numpy()
        seg_rows = seg[uid_all]
        # floors that a plate-level check rejects (mixed fields whose cell-free pixels are tissue)
        self.floor_fixes = self.floor_checks()
        if len(self.floor_fixes):
            fid_rows = self.data.cells["field_id"].to_numpy()[uid_all]
            ch_rows = intens["channel"].to_numpy()
            shift = pd.Series(self.floor_fixes["shift"].to_numpy(),
                              index=pd.MultiIndex.from_arrays([self.floor_fixes["field_id"],
                                                               self.floor_fixes["channel"]]))
            sh = shift.reindex(pd.MultiIndex.from_arrays([fid_rows, ch_rows])).fillna(0).to_numpy()
            intens["floor"] = (intens["floor"].to_numpy(float) + sh).astype(np.float32)
            dapi = self.floor_fixes[self.floor_fixes["marker"].astype(str) == "DAPI"]
            if len(dapi) and "dapi_floor" in self.data.cells:
                ds = pd.Series(dapi["shift"].to_numpy(), index=dapi["field_id"].to_numpy())
                cf = self.data.cells["field_id"].map(ds).fillna(0).to_numpy()
                self.data.cells["dapi_floor"] = self.data.cells["dapi_floor"].to_numpy(float) + cf
            self.notes.append(f"{len(self.floor_fixes)} field x channel floor(s) replaced by the "
                              "plate reference haze (floor_corrections.csv)")
            logger.warning("measurement: %s", self.notes[-1])
        # cell-filling components shared between channels, in each marker's negatives
        ring_bg = (intens["m_ring"] - intens["floor"]).to_numpy(float)
        wide_ring = {}
        for (sm, m), ix in pd.Series(np.arange(len(intens))).groupby([seg_rows, marker_arr]).groups.items():
            ix = np.asarray(list(ix))
            wide_ring[(sm, m)] = pd.Series(ring_bg[ix], index=uid_all[ix])
        for sm in np.unique(seg_rows):
            wr = pd.DataFrame({m: ser for (seg_k, m), ser in wide_ring.items() if seg_k == sm})
            for m in wr.columns:
                negm = pd.Series(self.controls.mask_for(m)[wr.index.to_numpy()], index=wr.index)
                cross_rows += [{"seg_mode": sm, **r} for r in self.cross_channel(wr, m, negm)]
        self._wide_ring = wide_ring
        self._cross = pd.DataFrame(cross_rows)
        blank_rows = []
        for (sm, marker), idx in pd.Series(np.arange(len(intens))).groupby(
                [seg_rows, marker_arr]).groups.items():
            idx = np.asarray(list(idx))
            block = intens.iloc[idx]
            if block["floor"].notna().mean() < 0.5:
                continue
            uid = block["cell_uid"].to_numpy()
            neg = self.controls.mask_for(marker)[uid]
            key = self.unit_key(sm, marker)
            frozen = self.frozen.get(key, {})
            exp = self.explicit(marker)
            cls, cls_src = self.classify(marker, block)
            if frozen.get("class") and not exp.get("class"):
                cls, cls_src = frozen["class"], "frozen"
            # compartment
            if cls in (NUCLEAR, POOL, SHUTTLING):
                comp, pl_ev = self.plateau(block, neg, cls)
            else:
                comp, pl_ev = "ring", {}
            comp_src = "audit"
            if frozen.get("compartment") and not exp.get("compartment"):
                comp, comp_src = frozen["compartment"], "frozen"
            if exp.get("compartment"):
                comp, comp_src = str(exp["compartment"]), "config"
            if f"m_{comp}" not in block or block[f"m_{comp}"].notna().mean() < 0.5:
                self.notes.append(f"{key}: compartment {comp} not measured; core1.3 used")
                comp = "core1.3" if "m_core1.3" in block else "whole"
            # spots
            sp = self.spot_rule(marker, sm, block, neg, comp)
            mean = (self.spot_free(block, marker, comp, sp["k"]) if sp["policy"] == "remove"
                    else block[f"m_{comp}"].to_numpy(float))
            floor = block["floor"].to_numpy(float)
            value = mean - floor
            # The same value with the flat-field correction switched off, when the
            # image was corrected. Spots are never removed from it: the spot sums
            # were measured on the corrected image, so subtracting them from an
            # uncorrected mean would mix the two scales.
            value_unc = None
            if f"m_{comp}_unc" in block and block[f"m_{comp}_unc"].notna().any():
                fl_u = (block["floor_unc"].to_numpy(float) if "floor_unc" in block else floor)
                value_unc = block[f"m_{comp}_unc"].to_numpy(float) - fl_u
            # debris: field × marker dropped when debris covers too much tissue
            drop_f = self.debris_fields(marker, uid)
            if drop_f:
                drop = np.isin(self.cell_col("field_id", uid), list(drop_f))
                value[drop] = np.nan
                if value_unc is not None:
                    value_unc[drop] = np.nan
            # truncated nuclei and nuclei clipped at the detector ceiling (Section 5.1)
            excl = np.zeros(len(block), bool)
            if self.s.get("exclude_border", True) and "touches_border" in self.data.cells:
                excl |= pd.Series(self.cell_col("touches_border", uid)).fillna(False).astype(bool).to_numpy()
            satcol = "sat_ring" if comp in ("ring", "ringbody", "territory", "territorybody",
                                            "ringjunc", "ringcyto") else "sat_nuc"
            if satcol in block:
                excl |= block[satcol].to_numpy(float) > float(self.s["saturation_max_fraction"])
            value[excl] = np.nan
            if value_unc is not None:
                value_unc[excl] = np.nan
            # near-blank field x marker: flagged, never dropped (a true negative looks the same)
            fmed = pd.Series(block["m_whole"].to_numpy(float) - floor).groupby(
                self.cell_col("field_id", uid)).median()
            for f_, v_ in fmed[fmed < float(self.s["blank_margin"])].items():
                blank_rows.append({"seg_mode": sm, "marker": marker, "field_id": int(f_),
                                   "median_whole_minus_floor": float(v_),
                                   "is_negative_control_field": bool(np.mean(
                                       neg[self.cell_col("field_id", uid) == f_]) > 0.5)})
            # tissue floor
            t, t_tab, t_src = self.tissue_floor(block, value, neg, marker)
            if len(t_tab):
                t_rows += [{"seg_mode": sm, "marker": marker, "source": t_src, **r}
                           for r in t_tab.to_dict("records")]
            # space
            if cls == NUCLEAR:
                dr = self.dapi_rule(block, value, comp, neg, marker, sm)
                space, sp_reason = dr["space"], dr["reason"]
            else:
                dr = {}
                space = NC if cls == SHUTTLING else BGSUB
                sp_reason = {SHUTTLING: "shuttling: ratio, never ÷ nuclear stain",
                             POOL: "nuclear pool: never ÷ nuclear stain",
                             SECRETED: "secreted: ring, never ÷ nuclear stain",
                             MEMBRANE: "membrane: ring, never ÷ nuclear stain"}[cls]
            space_src = "audit"
            if frozen.get("space") and not exp.get("space"):
                space, space_src = frozen["space"], "frozen"
            if exp.get("space"):
                space, space_src = str(exp["space"]), "config"
            # N:C
            nc = np.full(len(block), np.nan)
            if cls == SHUTTLING:
                rb = (self.spot_free(block, marker, "ringbody", sp["k"]) if sp["policy"] == "remove"
                      else block["m_ringbody"].to_numpy(float)) - floor
                min_ring = 10
                nrb = block["n_ringbody"].to_numpy(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    nc = np.where((rb > 0) & (nrb >= min_ring), value / rb, np.nan)
                nc[excl] = np.nan
            # write the columns
            new[BGSUB][idx] = value
            new["t_floor"][idx] = t
            new[ABOVE_NEG][idx] = value - t
            if dr:
                new[DAPI_FIELD][idx] = dr["_dapi_field"]
                new[DAPI_CELL][idx] = dr["_dapi_cell"]
            new[NC][idx] = nc
            new["spots_per_cell"][idx] = self.spots_per_cell(block, marker, sp["k"])
            if "m_territorybody" in block:
                nt = block["n_territorybody"].to_numpy(float)
                new["content"][idx] = (block["m_territorybody"].to_numpy(float) - floor) * nt
            comp_col[idx] = comp
            chosen = {BGSUB: value, ABOVE_NEG: value - t, NC: nc,
                      DAPI_FIELD: dr.get("_dapi_field"), DAPI_CELL: dr.get("_dapi_cell")}.get(space)
            if chosen is None:
                chosen = value
            new[V3][idx] = chosen
            if value_unc is not None:
                new[V3_UNC][idx] = value_unc
            fids = np.unique(self.cell_col("field_id", uid))
            edges = self.ring_edges(marker, fids)
            if edges:
                edge_rows.append({"seg_mode": sm, "marker": marker,
                                  "inner_edge_um": edges.get("inner_edge_um"),
                                  "peak_outside_um": edges.get("peak_outside_um")})
            # covariates
            cov_slopes, adj = ({}, None)
            if self.a.get("covariates", True):
                cov_slopes, adj = self.covariates(block, value)
                cov_rows += [{"seg_mode": sm, "marker": marker, "covariate": k, **v}
                             for k, v in cov_slopes.items()]
            dec = {
                "seg_mode": sm, "marker": marker, "class": cls, "class_source": cls_src,
                "compartment": comp, "compartment_source": comp_src, "plateau": pl_ev,
                "space": space, "space_source": space_src, "space_reason": sp_reason,
                "dapi": {k: v for k, v in dr.items() if not k.startswith("_")},
                "spots": {k: v for k, v in sp.items() if k != "calibration"},
                "spot_calibration": sp.get("calibration"),
                "tissue_floor_source": t_src,
                "debris_fields_dropped": sorted(int(f) for f in drop_f),
                "ring_edges": edges, "covariates": cov_slopes,
            }
            self.decisions[key] = dec
            self.rows.append({"seg_mode": sm, "marker": marker, "class": cls,
                              "class_source": cls_src, "compartment": comp,
                              "space": space, "space_reason": sp_reason,
                              "spots": sp["policy"], "spot_k": sp["k"],
                              "spot_reason": sp["reason"], "tissue_floor": t_src,
                              "t_median": float(np.nanmedian(t)) if np.isfinite(t).any() else np.nan,
                              "sources": f"class {cls_src}; compartment {comp_src}; "
                                         f"space {space_src}; spots {sp['source']}"})
            sens_rows += self.sensitivity(block, marker, sm, cls, comp, space, value, t, dr, sp,
                                          adj, neg)
            resolved.setdefault(marker, {"units": {}})["units"][sm] = {
                "class": cls, "compartment": comp, "space": space, "spots": sp["policy"]}
        # marker-level space for Data.space_for
        for marker, r in resolved.items():
            spaces = {u["space"] for u in r["units"].values()}
            r["space"] = spaces.pop() if len(spaces) == 1 else V3
            comps = {u["compartment"] for u in r["units"].values()}
            r["compartment"] = comps.pop() if len(comps) == 1 else "per projection"
            cl = {u["class"] for u in r["units"].values()}
            r["class"] = cl.pop() if len(cl) == 1 else "mixed"
            r["label"] = self.label(marker, r)
        # write back into intensities
        for c, v in new.items():
            intens[c] = v
        intens["v3_compartment"] = pd.Categorical(comp_col)
        self._refill_signaling(intens, resolved)
        data.intensities = intens
        self.tables = {"t": pd.DataFrame(t_rows), "cross": pd.DataFrame(cross_rows),
                       "blank": pd.DataFrame(blank_rows), "floor": self.floor_fixes,
                       "covariates": pd.DataFrame(cov_rows), "ring_edges": pd.DataFrame(edge_rows),
                       "sensitivity": pd.DataFrame(sens_rows)}
        return resolved

    def label(self, marker: str, r: dict) -> str:
        space = r["space"]
        comp = r["compartment"]
        if space == V3:
            return "audited per projection (see measurement decisions)"
        text = SPACE_TEXT.get(space, space).format(comp=comp)
        sp = {u["spots"] for u in r["units"].values()}
        if sp == {"remove"}:
            text += ", spots removed"
        return text

    def _refill_signaling(self, intens: pd.DataFrame, resolved: dict) -> None:
        """Signaling markers keep their readout columns (nuc_bgsub, nc_ratio),
        now filled from v3; the v2 values move to *_v2."""
        from .data import NC_RATIO, NUC_BGSUB
        for col in (NUC_BGSUB, NC_RATIO):
            if col in intens and f"{col}_v2" not in intens:
                intens[f"{col}_v2"] = intens[col]
        marker = intens["marker"].astype(str)
        for m, r in resolved.items():
            if r["class"] not in (SHUTTLING, POOL):
                continue
            rows = (marker == m).to_numpy()
            intens.loc[rows, NUC_BGSUB] = intens.loc[rows, BGSUB].to_numpy(np.float32)
            if r["class"] == SHUTTLING:
                intens.loc[rows, NC_RATIO] = intens.loc[rows, NC].to_numpy(np.float32)

    # sensitivity -----------------------------------------------------------------

    def sensitivity(self, block, marker, sm, cls, comp, space, value, t, dr, sp, adj,
                    neg) -> list[dict]:
        """Headline numbers of this marker under each alternative definition."""
        floor = block["floor"].to_numpy(float)
        alts: dict[str, np.ndarray] = {}
        from .data import DAPI_NORM, RAW
        alts["v2 raw (whole median)"] = block[RAW].to_numpy(float)
        if DAPI_NORM in block and block[DAPI_NORM].notna().any():
            alts["v2 dapi_norm"] = block[DAPI_NORM].to_numpy(float)
        comps = (["whole", "core0.65", "core1.3", "core2", "corezt"] if cls in (NUCLEAR, POOL, SHUTTLING)
                 else ["ring", "ringbody", "territorybody"])
        for c in comps:
            col = f"m_{c}"
            if col in block and block[col].notna().mean() > 0.5:
                alts[f"bgsub {c}"] = block[col].to_numpy(float) - floor
        alts[f"bgsub {comp} (primary compartment)"] = value
        if f"m_{comp}_unc" in block and block[f"m_{comp}_unc"].notna().any():
            fl_u = block["floor_unc"].to_numpy(float) if "floor_unc" in block else floor
            alts[f"flat field off, bgsub {comp}"] = block[f"m_{comp}_unc"].to_numpy(float) - fl_u
        if np.isfinite(t).any():
            alts[f"above_neg {comp}"] = value - t
        if dr:
            alts[f"dapi_field {comp}"] = dr["_dapi_field"]
            alts[f"dapi_cell {comp}"] = dr["_dapi_cell"]
        if np.isfinite(sp.get("k", np.nan)):
            other = (block[f"m_{comp}"].to_numpy(float) - floor if sp["policy"] == "remove"
                     else self.spot_free(block, marker, comp, sp["k"]) - floor)
            alts[f"spots {'kept' if sp['policy'] == 'remove' else 'removed'} {comp}"] = other
        if adj is not None:
            alts[f"covariate-adjusted {comp}"] = adj
        cr = getattr(self, "_cross", pd.DataFrame())
        if len(cr):
            comp_rows = cr[(cr["seg_mode"] == sm) & (cr["marker"] == marker) & cr["component"]]
            uidb = block["cell_uid"].to_numpy()
            for _, c in comp_rows.iterrows():
                other = self._wide_ring.get((sm, c["other"]))
                if other is None:
                    continue
                o = other.reindex(uidb).to_numpy(float)
                alts[f"{comp} − {c['slope_k']:.3f} × {c['other']} ring (nonspecific component removed)"] = \
                    value - c["slope_k"] * o
        if cls == SHUTTLING:
            rb = block["m_ringbody"].to_numpy(float) - floor
            rg = block["m_ring"].to_numpy(float) - floor
            with np.errstate(invalid="ignore", divide="ignore"):
                alts["nc ringbody (primary)"] = np.where(rb > 0, value / rb, np.nan)
                alts["nc ring (no body mask)"] = np.where(rg > 0, value / rg, np.nan)
        primary = {BGSUB: value, ABOVE_NEG: value - t, NC: alts.get("nc ringbody (primary)"),
                   DAPI_FIELD: dr.get("_dapi_field"), DAPI_CELL: dr.get("_dapi_cell")}.get(space, value)
        uid = block["cell_uid"].to_numpy()
        field = self.cell_col("field_id", uid)
        cond = self.cond[uid]
        ok = self.analysable(block)
        dose_col = self._dose_column()
        dose = (pd.to_numeric(self.data.cells[dose_col].astype(str), errors="coerce").to_numpy()[uid]
                if dose_col else None)
        # an EC50 per facet (a crossed factor such as the ligand): never across two curves
        fkeys = [k for k in ((self.cfg.get("conditions") or {}).get("facet_key") or [])
                 if k in self.data.cells.columns and k != dose_col]
        facet = (self.data.cells[fkeys].astype(str).agg(" | ".join, axis=1).to_numpy()[uid]
                 if fkeys else np.full(len(uid), "all", object))
        rows = []

        def summarize(v):
            f = pd.DataFrame({"v": v, "f": field, "c": cond, "n": neg})[ok & np.isfinite(v)]
            fm = f.groupby("f").agg(v=("v", "median"), c=("c", "first"), n=("n", "mean"))
            cm = fm.groupby("c")["v"].median()
            return f, fm, cm

        f_p, fm_p, cm_primary = summarize(primary)
        # noise floor of the condition order: the primary against itself, even vs odd fields
        rho_noise = np.nan
        if len(fm_p) >= 6:
            fm_p = fm_p.assign(k=fm_p.groupby("c").cumcount() % 2)
            ce = fm_p[fm_p["k"] == 0].groupby("c")["v"].median()
            co = fm_p[fm_p["k"] == 1].groupby("c")["v"].median()
            both = ce.index.intersection(co.index)
            if len(both) >= 3:
                rho_noise = float(ce[both].rank().corr(co[both].rank()))
        for name, v in alts.items():
            if v is None:
                continue
            v = np.asarray(v, float)
            f, fm, cm = summarize(v)
            if not len(cm):
                continue
            negv = f.loc[f["n"], "v"]
            gate = float(np.quantile(negv, 0.99)) if len(negv) >= 50 else np.nan
            pos = (f.assign(p=f["v"] >= gate).groupby("c")["p"].mean() if np.isfinite(gate)
                   else pd.Series(dtype=float))
            top, bot = cm.idxmax(), cm.idxmin()
            common = cm.index.intersection(cm_primary.index)
            rho = (float(pd.Series(cm[common]).rank().corr(pd.Series(cm_primary[common]).rank()))
                   if len(common) >= 3 else np.nan)
            ec50, ec50s = np.nan, {}
            if dose is not None:
                fd = pd.DataFrame({"v": v, "d": dose, "f": field, "g": facet})[ok & np.isfinite(v)]
                byf = fd.groupby("f").agg(v=("v", "median"), d=("d", "first"), g=("g", "first"))
                best = -1
                for g_, part in byf.groupby("g"):
                    dm = part.groupby("d")["v"].median()
                    e = hill_ec50(dm.index.to_numpy(float), dm.to_numpy(float))
                    ec50s[str(g_)] = e
                    if np.isfinite(e) and len(dm) > best:
                        ec50, best = e, len(dm)
            spread = float(np.subtract(*np.nanpercentile(f["v"], [75, 25]))) if len(f) else np.nan
            rows.append({
                "seg_mode": sm, "marker": marker, "alternative": name,
                "is_primary": bool(v is primary or np.array_equal(v, primary, equal_nan=True)),
                "top_condition": top, "bottom_condition": bot,
                "contrast_top_minus_bottom": float(cm.max() - cm.min()),
                "contrast_over_iqr": float((cm.max() - cm.min()) / spread) if spread > 0 else np.nan,
                "rank_rho_vs_primary": rho,
                "rank_rho_primary_split_half": rho_noise,
                "gate_negative_p99": gate,
                "pos_frac_top": float(pos.get(top, np.nan)) if len(pos) else np.nan,
                "pos_frac_bottom": float(pos.get(bot, np.nan)) if len(pos) else np.nan,
                "ec50": ec50, "dose_column": dose_col,
                "ec50_by_facet": json.dumps({k: (None if not np.isfinite(x) else x)
                                             for k, x in ec50s.items()}),
                "condition_medians": json.dumps({str(k): float(x) for k, x in cm.items()}),
            })
        # flags against the primary
        prim = next((r for r in rows if r["is_primary"]), None)
        for r in rows:
            fl = []
            if prim is not None:
                if r["top_condition"] != prim["top_condition"] and \
                        r["bottom_condition"] == prim["top_condition"]:
                    fl.append("direction reversed")
                # the order differs more than the primary differs from itself (split halves)
                floor_ = (r["rank_rho_primary_split_half"] - 0.2
                          if np.isfinite(r["rank_rho_primary_split_half"]) else 0.6)
                if np.isfinite(r["rank_rho_vs_primary"]) and r["rank_rho_vs_primary"] < min(0.8, floor_):
                    fl.append(f"condition order changes (ρ {r['rank_rho_vs_primary']:.2f}, "
                              f"split-half noise ρ {r['rank_rho_primary_split_half']:.2f})")
                if np.isfinite(r["ec50"]) and np.isfinite(prim["ec50"]) and prim["ec50"] > 0 and \
                        not (0.5 < r["ec50"] / prim["ec50"] < 2):
                    fl.append(f"EC50 {r['ec50'] / prim['ec50']:.2f}× primary")
            r["flag"] = "; ".join(fl)
        return rows

    def _dose_column(self) -> str | None:
        """A numeric condition column with at least 4 levels: one named like a dose
        first, otherwise the one with the most levels. None when there is none."""
        if hasattr(self, "_dose"):
            return self._dose
        cells = self.data.cells
        cands = []
        for c in self.cond_cols:
            v = pd.to_numeric(cells[c].astype(str), errors="coerce")
            if v.notna().mean() > 0.6 and v.nunique() >= 4:
                cands.append((("dose" in c.lower()) or ("ng" in c.lower()), v.nunique(), c))
        self._dose = max(cands)[2] if cands else None
        return self._dose

    # -- outputs -----------------------------------------------------------------

    def write(self, ctx_write_table, resolved: dict) -> None:
        out = self.out
        (out / DECISIONS_NAME).write_text(json.dumps(
            {"written": date.today().isoformat(), "preset": self.s["preset"],
             "notes": self.notes, "units": self.decisions}, indent=1, default=_json))
        (out / RESOLVED_NAME).write_text(json.dumps(resolved, indent=1, default=_json))
        ctx_write_table(pd.DataFrame(self.rows), "measurement_audit.csv")
        if len(self.fields):
            bgt = self.fields.drop(columns=["profile_px", "profile_mean"], errors="ignore")
            ctx_write_table(bgt, "background.csv")
            reg = self.fields.drop_duplicates("field_id")
            reg = reg[[c for c in ("field_id", "dataset", "result_dir", "projection", "regime",
                                   "free_fraction", "n_nuclei", "n_z", "z_step_um", "corezt_on",
                                   "cap_on") if c in reg.columns]]
            ctx_write_table(reg, "measurement_regimes.csv")
        for name, tab in (getattr(self, "tables", {}) or {}).items():
            if len(tab):
                ctx_write_table(tab, {"t": "tissue_floor.csv", "cross": "cross_channel.csv",
                                      "covariates": "covariate_slopes.csv",
                                      "ring_edges": "ring_edges.csv",
                                      "blank": "blank_fields.csv",
                                      "floor": "floor_corrections.csv",
                                      "sensitivity": "sensitivity_summary.csv"}[name])
        sens = getattr(self, "tables", {}).get("sensitivity", pd.DataFrame())
        for m, part in (sens.groupby("marker") if len(sens) else []):
            ctx_write_table(part, f"sensitivity_{_safe(m)}.csv")
        ff = getattr(self, "ff_rows", None)
        if ff:
            ctx_write_table(pd.DataFrame(ff), "flatfield_qc.csv")
        self._freeze()

    def _freeze(self) -> None:
        """Write the decisions that are choices (not measurements) beside the config."""
        if self.root is None:
            return
        units = {}
        for key, d in self.decisions.items():
            units[key] = {"class": d["class"], "compartment": d["compartment"],
                          "space": d["space"], "spots": d["spots"]["policy"],
                          "spot_k": float(d["spots"]["k"]) if np.isfinite(d["spots"]["k"]) else None}
        path = self.root / FROZEN_NAME
        old = {}
        if path.exists():
            import yaml
            try:
                old = (yaml.safe_load(path.read_text()) or {}).get("units") or {}
            except Exception:                            # noqa: BLE001
                old = {}
        changed = {k: v for k, v in units.items() if k not in old}
        for k, v in units.items():
            if k in old and old[k] != v:
                logger.warning("measurement: fresh audit of %s gives %s; frozen value %s kept "
                               "(delete the entry in %s to re-decide)", k, v, old[k], FROZEN_NAME)
        if not changed and path.exists():
            return
        import yaml
        merged = {**units, **old}
        text = ("# Measurement decisions frozen by the audit (MEASUREMENT.md Section 10).\n"
                "# Later runs use these as they are; the audit still runs and warns when its\n"
                "# fresh answer differs. Edit a value to override it, or delete an entry to\n"
                "# let the audit decide it again. Keys: <segmentation mode>|<marker>.\n"
                f"# Last written {date.today().isoformat()}.\n")
        text += yaml.safe_dump({"units": merged}, sort_keys=True, allow_unicode=True)
        try:
            path.write_text(text)
            logger.info("measurement: decisions frozen in %s", path)
        except OSError:
            logger.exception("could not write %s", path)


def _poly_fit(F: np.ndarray, order: int) -> np.ndarray:
    """Least-squares 2-D polynomial of total degree *order* through the finite cells."""
    g = F.shape[0]
    yy, xx = np.mgrid[0:g, 0:g] / (g - 1) * 2 - 1
    terms = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    A = np.column_stack([(yy ** i * xx ** j).ravel() for i, j in terms])
    ok = np.isfinite(F.ravel())
    if ok.sum() < len(terms):
        return np.where(np.isfinite(F), F, np.nanmean(F))
    coef, *_ = np.linalg.lstsq(A[ok], F.ravel()[ok], rcond=None)
    return (A @ coef).reshape(F.shape)


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in str(name))


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return str(o)


def load_resolved(out_dir: Path) -> dict:
    p = Path(out_dir) / RESOLVED_NAME
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:                                    # noqa: BLE001
        return {}


def caption_labels(out_dir: Path) -> dict[str, str]:
    """marker → what its value is (for figure captions), for audited markers."""
    return {m: f"{r.get('label', r.get('space'))}" for m, r in load_resolved(out_dir).items()
            if r.get("class") not in (SHUTTLING, POOL)}


def report_section(root: Path) -> str:
    """HTML for the report section *Measurement decisions and their consequences*."""
    import html
    root = Path(root)
    tdir = root / "tables"
    audit_p = tdir / "measurement_audit.csv"
    if not audit_p.exists():
        if is_legacy_run(root):
            return ('<section id="measurement_decisions"><h2>Measurement decisions</h2>'
                    '<p class="blurb">Preset <code>legacy_v2</code>: every marker is read as '
                    'in analysis_pipeline_v2 2.0.1 / micropattern_pipeline 1.0.1.</p></section>')
        return ""
    tab = pd.read_csv(audit_p)
    cols = [c for c in ("seg_mode", "marker", "class", "compartment", "space", "space_reason",
                        "spots", "spot_k", "spot_reason", "tissue_floor", "t_median", "sources")
            if c in tab.columns]
    parts = ['<section id="measurement_decisions"><h2>Measurement decisions and their '
             'consequences</h2><p class="blurb">How each marker was read, why, and what the '
             'alternatives would change (docs/MEASUREMENT.md). Every choice comes from a rule '
             'applied to this plate\'s own data, a value frozen on an earlier run '
             f'(<code>{FROZEN_NAME}</code> beside the config) or the config; the source column '
             'says which. Figures are in the <a href="#measurement">measurement</a> section.</p>']
    parts.append(_html_table(tab[cols]))
    sens_p = tdir / "sensitivity_summary.csv"
    if sens_p.exists():
        sens = pd.read_csv(sens_p)
        flagged = sens[sens["flag"].fillna("").astype(str) != ""]
        if len(flagged):
            parts.append('<div class="warn"><strong>The result depends on the definition '
                         f'for {flagged["marker"].nunique()} marker(s).</strong> The rows below '
                         'change the condition order, reverse the main contrast or move the '
                         'EC50 more than twofold. Read the primary result with them in mind.</div>')
        show = [c for c in ("seg_mode", "marker", "alternative", "is_primary", "top_condition",
                            "contrast_top_minus_bottom", "contrast_over_iqr",
                            "rank_rho_vs_primary", "pos_frac_top", "pos_frac_bottom", "ec50",
                            "flag") if c in sens.columns]
        parts.append('<h3>Sensitivity: headline numbers under each alternative '
                     '<a href="tables/sensitivity_summary.csv">(sensitivity_summary.csv)</a></h3>')
        parts.append(_html_table(sens[show], max_rows=80))
    for name, caption in (("tissue_floor.csv", "Tissue floor t from the negatives"),
                          ("flatfield_qc.csv", "Flat-field QC (nothing applied)"),
                          ("cross_channel.csv", "Cell-filling components shared between channels "
                                                "in negative cells"),
                          ("covariate_slopes.csv", "Within-field covariate slopes (diagnostic)"),
                          ("ring_edges.csv", "Ring edges read from the distance profiles"),
                          ("floor_corrections.csv", "Field floors replaced by the plate reference "
                                                    "(cell-free pixels that were tissue)")):
        pth = tdir / name
        if pth.exists():
            parts.append(f'<h3>{html.escape(caption)} <a href="tables/{name}">({name})</a></h3>')
            parts.append(_html_table(pd.read_csv(pth), max_rows=30))
    parts.append("</section>")
    return "".join(parts)


def is_legacy_run(root: Path) -> bool:
    return not (Path(root) / RESOLVED_NAME).exists() and \
        (Path(root) / ".checkpoints" / "measurement.json").exists()


def _html_table(df: pd.DataFrame, max_rows: int = 40) -> str:
    import html

    def fmt(v):
        if isinstance(v, float):
            return "" if not np.isfinite(v) else (f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}")
        return html.escape(str(v))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in r) + "</tr>"
                   for r in df.head(max_rows).itertuples(index=False))
    more = f"<p>… {len(df) - max_rows} more rows in the CSV.</p>" if len(df) > max_rows else ""
    return f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{more}'


# ---------------------------------------------------------------------------
# 4. The step body (registered by each pipeline's steps.py)
# ---------------------------------------------------------------------------

def run_step(ctx) -> None:
    """``measurement`` step: audit, resolve, write back, figures."""
    s = settings(ctx.cfg)
    out = ctx.out
    if s["preset"] == "legacy_v2":
        (out / RESOLVED_NAME).unlink(missing_ok=True)
        logger.info("measurement: preset legacy_v2: every marker read as in 2.0.1 / 1.0.1 "
                    "(no audit, no v3 columns used)")
        return
    if not s["audit"].get("enabled", True):
        logger.info("measurement: audit disabled (measurement.audit.enabled: false); "
                    "explicit / frozen choices still applied")
    data = ctx.all_data
    au = Audit(data, ctx.cfg, out, controls=None, datasets=ctx.datasets,
               experiment_root=getattr(ctx, "experiment_root", None))
    resolved = au.run()
    if not resolved:
        (out / RESOLVED_NAME).unlink(missing_ok=True)
        au.write(ctx.write_table, {})
        return
    au.ff_rows = au.flatfield()
    data.intensities.to_parquet(out / "intensities.parquet", index=False)
    au.write(ctx.write_table, resolved)
    try:
        from .plots import measurement as mplots
        mplots.draw_all(au, ctx)
    except Exception:                                    # noqa: BLE001
        logger.exception("measurement: figures failed (tables are written)")
    for m, r in resolved.items():
        logger.info("measurement: %-10s %-12s %-10s %s", m, r["class"], r["compartment"], r["label"])


__all__ = ["Collector", "Audit", "run_step", "settings", "is_legacy", "load_resolved",
           "caption_labels", "report_section", "DEFAULTS", "CLASSES", "CLASS_CATALOG", "V3_SPACES", "SPACE_TEXT",
           "RESOLVED_NAME", "DECISIONS_NAME", "FROZEN_NAME", "FIELDS_NAME", "SPOTS_NAME",
           "CONTRIB_NAME", "perm_test_groups", "pooled_within_slope", "hill_ec50"]
