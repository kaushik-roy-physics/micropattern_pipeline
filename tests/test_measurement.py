"""
Measurement v3 (src/image_processing/{compartments,backgrounds,spots,measurement}.py)
on synthetic images whose every compartment value is known in advance.

Each test states the physical situation it builds and the number the pipeline
must recover: compartment geometry, the floor estimator chosen by regime, the
ring-in-body exclusion of gaps, spot detection with exact spot-free recovery,
2-D slab-mean projection, and that the legacy per-nucleus medians are untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from image_processing import compartments as cp  # noqa: E402
from image_processing import measurement as ms  # noqa: E402
from image_processing.intensity_extractor import IntensityExtractor, OUTPUT_NAME  # noqa: E402

PX = 0.65


def _cylinders(shape, centers, r, z0, z1):
    """Label volume of vertical cylinders (radius r px, planes z0..z1)."""
    zz, yy, xx = np.indices(shape)
    lab = np.zeros(shape, np.int32)
    for i, (cy, cx) in enumerate(centers, 1):
        m = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r) & (zz >= z0) & (zz <= z1)
        lab[m] = i
    return lab


def _write(res: Path, labels, chans, zstack: bool, dz=1.0, mode="3d"):
    res.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(res / "nuclear_masks.tif", labels.astype(np.uint32))
    for i, c in enumerate(chans):
        tifffile.imwrite(res / f"ch{i}.tif", c.astype(np.uint16))
        if zstack and mode == "2d":
            tifffile.imwrite(res / f"ch{i}_MIP.tif", c.max(axis=0).astype(np.uint16))
    (res / "image_metadata.json").write_text(json.dumps({
        "n_channels": len(chans), "is_zstack": zstack, "pixel_size_x_um": PX,
        "pixel_size_y_um": PX, "pixel_size_z_um": dz,
        "channel_names": [f"c{i}" for i in range(len(chans))]}))
    (res / "segmentation_metadata.json").write_text(json.dumps({"mode": mode}))


CFG = {"channels": {"dapi_index": 0, "marker_channels": [1, 2]},
       "measurement": {"background": {"min_free_px": 500, "min_free_region_um2": 50}}}


# ---------------------------------------------------------------------------
# Compartment geometry
# ---------------------------------------------------------------------------

def test_compartment_geometry():
    lab = _cylinders((10, 60, 60), [(30, 20), (30, 38)], 8, 2, 8)   # two neighbors, 18 px apart
    rim = cp.rim(lab)
    core2 = cp.erode_inplane(lab, 2)
    # rim + core1 = nucleus; core2 is the disk of radius ~6 in every plane
    assert set(np.unique(rim)) == {0, 1, 2}
    assert ((rim > 0) & (cp.erode_inplane(lab, 1) > 0)).sum() == 0
    assert (core2 == 1)[5].sum() < (lab == 1)[5].sum()
    # corezt drops the top and bottom plane of the nucleus (planes 2 and 8)
    zt = cp.drop_top_bottom(core2, lab, min_planes=5)
    assert not zt[2].any() and not zt[8].any() and (zt[5] == 1).any()
    # a nucleus spanning < 5 planes has no corezt
    short = _cylinders((10, 60, 60), [(30, 30)], 8, 3, 6)
    assert not cp.drop_top_bottom(cp.erode_inplane(short, 2), short, 5).any()
    # ring: never inside a nucleus, never shared, split at the midline between the two cells
    rg = cp.ring(lab, 2, 6)
    assert ((rg > 0) & (lab > 0)).sum() == 0
    plane = rg[5]
    assert (plane[30, :29] != 2).all() and (plane[30, 30:] != 1).all()
    # ring stays in its nucleus's planes (grown in-plane only)
    assert not rg[0].any() and not rg[9].any()
    # cap: planes just above / below, inside the footprint, outside nuclei
    cap = cp.cap_labels(lab, 2)
    assert set(np.nonzero(cap.any(axis=(1, 2)))[0]) == {0, 1, 9}


def test_stacked_fraction_and_border():
    lab = np.zeros((10, 40, 40), np.int32)
    lab[1:4, 10:20, 10:20] = 1
    lab[5:8, 10:20, 15:25] = 2        # half of nucleus 1's footprint is covered by nucleus 2
    lab[2:6, 0:5, 30:35] = 3          # touches the image edge
    sf = cp.stacked_fraction(lab)
    assert abs(sf[1] - 0.5) < 1e-9 and abs(sf[2] - 0.5) < 1e-9 and sf[3] == 0
    assert list(cp.touches_border(lab)[1:]) == [False, False, True]


# ---------------------------------------------------------------------------
# End to end: backgrounds, compartments, body mask, spots
# ---------------------------------------------------------------------------

def _sparse_field(rng):
    """Four isolated cells in a 3-D stack with empty planes above and below.

    Every pixel: offset 100 + haze (5 per plane above z=0). Cells: a cytoplasm
    disk of radius 16 px at +300 in every channel, the nucleus (radius 8 px) at
    +1000 in channel 1 and +200 in channel 2. DAPI +2000 in nuclei.
    """
    shape = (20, 140, 140)
    centers = [(35, 35), (35, 105), (105, 35), (105, 105)]
    lab = _cylinders(shape, centers, 8, 6, 13)
    body = _cylinders(shape, centers, 16, 6, 13) > 0
    haze = (100 + 5 * np.arange(shape[0], dtype=float))[:, None, None] * np.ones(shape)
    dapi = haze + 2000 * (lab > 0)
    ch1 = haze + 300 * body + 700 * (lab > 0)
    ch2 = haze + 300 * body - 100 * (lab > 0)
    return lab, [dapi, ch1, ch2], haze


def test_sparse_field_known_values(tmp_path):
    rng = np.random.default_rng(0)
    lab, chans, haze = _sparse_field(rng)
    _write(tmp_path / "f", lab, chans, zstack=True)
    assert ms.measure(tmp_path / "f", CFG, "3d", saturation_value=65535)
    info = json.loads((tmp_path / "f" / ms.META_NAME).read_text())
    cells = pd.read_parquet(tmp_path / "f" / ms.CELLS_NAME)
    assert info["regime"] == "sparse"
    assert info["background"]["1"]["offset"]["estimator"] == "empty_planes"
    assert abs(info["background"]["1"]["offset"]["value"] - 100) < 1e-6
    fl = info["background"]["1"]["floor"]
    assert set(fl["estimator"]) == {"cell_free"}
    assert np.allclose(fl["value"], haze[:, 0, 0])                 # per-plane floor recovered
    # nucleus planes 6..13: mean haze = 100 + 5*9.5
    assert np.allclose(cells["floor__ch1"], 147.5)
    assert np.allclose(cells["core1.3__ch1__mean"], 1147.5)       # 1000 above the floor
    assert np.allclose(cells["whole__ch1__median"], 1147.5)
    # the ring (1.3-3.9 µm = 2-6 px) lies inside the 16 px body: cytoplasm 300 above floor
    assert np.allclose(cells["ring__ch1__mean"], 447.5)
    assert np.allclose(cells["ringbody1__ch1__mean"], 447.5)
    # the territory reaches 10 µm = 15 px > body radius: gaps pull it toward the floor,
    # the body restriction removes them
    # (on this noise-free image the smoothed body edge spills ~2 px into the gap,
    # so the body-restricted value recovers most, not all, of the cytoplasm level)
    terr, terrb = cells["territory__ch1__mean"], cells["territorybody1__ch1__mean"]
    assert (terr < 447.5 - 50).all() and (terrb > terr + 50).all() and (terrb < 447.5).all()
    assert info["capabilities"]["corezt"]["on"] and "corezt" in info["compartments"]
    assert (cells["n_planes"] == 8).all() and (cells["stacked_fraction"] == 0).all()


def test_confluent_field_rejects_cell_free(tmp_path):
    shape = (14, 120, 120)
    ys, xs = np.meshgrid(np.arange(8, 120, 15), np.arange(8, 120, 15), indexing="ij")
    lab = _cylinders(shape, list(zip(ys.ravel(), xs.ravel())), 6, 4, 9)
    base = 120.0 * np.ones(shape)
    chans = [base + 2000 * (lab > 0), base + 500, base + 500]
    chans[1][4:10] += 300                                          # tissue planes brighter
    chans[2][4:10] += 300
    _write(tmp_path / "f", lab, chans, zstack=True)
    ms.measure(tmp_path / "f", CFG, "3d")
    info = json.loads((tmp_path / "f" / ms.META_NAME).read_text())
    assert info["regime"] == "confluent"
    assert "cell_free" not in info["background"]["1"]["floor"]["estimator"]
    assert info["background"]["1"]["floor"]["estimator"][0] == "empty_planes"
    assert info["body_masks"]["1"]["reference"] == "dimmest_2pct_of_slab"


def test_spot_detection_and_exact_spot_free_mean(tmp_path):
    lab, chans, _ = _sparse_field(np.random.default_rng(1))
    base_ring = chans[1].copy()
    chans[1][9:11, 35, 46:48] += 5000                              # 2x1x2 spot in cell 1's ring
    _write(tmp_path / "f", lab, chans, zstack=True)
    ms.measure(tmp_path / "f", CFG, "3d")
    spots = pd.read_parquet(tmp_path / "f" / ms.SPOTS_NAME)
    contrib = pd.read_parquet(tmp_path / "f" / ms.CONTRIB_NAME)
    cells = pd.read_parquet(tmp_path / "f" / ms.CELLS_NAME).set_index("label")
    s1 = spots[spots.channel == 1]
    assert len(s1) == 1 and s1.owner.iloc[0] == 1 and s1.n_vox.iloc[0] == 4
    c = contrib[(contrib.channel == 1) & (contrib.compartment == "ring") & (contrib.label == 1)]
    n, mean = cells.loc[1, "ring__n"], cells.loc[1, "ring__ch1__mean"]
    free_mean = (n * mean - c["sum"].sum()) / (n - c["n_vox"].sum())
    assert abs(free_mean - 447.5) < 1e-6                           # spot removed exactly
    assert mean > 447.5 + 5                                        # and it did inflate the ring
    del base_ring


def test_2d_on_zstack_uses_slab_mean(tmp_path):
    lab3, chans, haze = _sparse_field(np.random.default_rng(2))
    lab2 = lab3.max(axis=0)
    _write(tmp_path / "f", lab3, chans, zstack=True, mode="2d")
    tifffile.imwrite(tmp_path / "f" / "nuclear_masks.tif", lab2.astype(np.uint32))
    ms.measure(tmp_path / "f", CFG, "2d")
    info = json.loads((tmp_path / "f" / ms.META_NAME).read_text())
    cells = pd.read_parquet(tmp_path / "f" / ms.CELLS_NAME)
    assert info["projection"] == "slab_mean"
    assert info["background"]["1"]["offset"]["estimator"] == "empty_planes"
    # nuclear excess over the cell-free floor of the projection is the true +1000, scaled
    # by the share of slab planes holding the nucleus (the mean is linear: nothing else)
    s0, s1 = info["slab"]
    share = len(set(range(s0, s1 + 1)) & set(range(6, 14))) / (s1 - s0 + 1)
    excess = cells["core1.3__ch1__mean"] - cells["floor__ch1"]
    assert np.allclose(excess, 1000 * share, rtol=1e-6)
    assert "corezt" not in info["compartments"] and "cap" not in info["compartments"]


def test_settings_hash_and_rerun(tmp_path):
    lab, chans, _ = _sparse_field(np.random.default_rng(3))
    _write(tmp_path / "f", lab, chans, zstack=True)
    assert ms.measure(tmp_path / "f", CFG, "3d")
    assert not ms.measure(tmp_path / "f", CFG, "3d")               # current: skipped
    cfg2 = {**CFG, "measurement": {**CFG["measurement"], "body_k": 4.0}}
    assert ms.measure(tmp_path / "f", cfg2, "3d")                  # setting changed: re-measured
    assert not ms.measure(tmp_path / "f", {**CFG, "measurement": {"enabled": False}}, "3d")


def test_legacy_extraction_untouched(tmp_path):
    lab, chans, _ = _sparse_field(np.random.default_rng(4))
    _write(tmp_path / "img", lab, chans, zstack=True)
    img = tmp_path / "img.nd2"
    img.touch()
    off = {**CFG, "segmentation": {"mode": "3d"}, "measurement": {"enabled": False}}
    on = {**CFG, "segmentation": {"mode": "3d"}}
    IntensityExtractor(off).process(img, force=True)
    a = joblib.load(tmp_path / "img" / OUTPUT_NAME)
    assert not (tmp_path / "img" / ms.CELLS_NAME).exists()
    IntensityExtractor(on).process(img, force=True)
    b = joblib.load(tmp_path / "img" / OUTPUT_NAME)
    assert (tmp_path / "img" / ms.CELLS_NAME).exists()
    for k in ("raw_intensities", "dapi_normalized_intensities"):
        for ch in a[k]:
            assert np.array_equal(a[k][ch], b[k][ch])
    assert np.array_equal(a["dapi_per_cell"], b["dapi_per_cell"])
    # an already-extracted image still gets measured on the next run
    (tmp_path / "img" / ms.CHECKPOINT).unlink()
    IntensityExtractor(on).process(img, force=False)
    assert (tmp_path / "img" / ms.CHECKPOINT).exists()


def test_blurred_planes_are_not_empty(tmp_path):
    """A stack trimmed close to the tissue: planes beyond the last nucleus still carry
    blurred tissue light, so they must not be used as 'empty' background planes."""
    from scipy.ndimage import gaussian_filter1d
    shape = (10, 120, 120)
    ys, xs = np.meshgrid(np.arange(8, 120, 15), np.arange(8, 120, 15), indexing="ij")
    lab = _cylinders(shape, list(zip(ys.ravel(), xs.ravel())), 6, 4, 6)
    blur = lambda v: gaussian_filter1d(v.astype(float), sigma=2.5, axis=0)   # axial blur
    chans = [120 + blur(3000 * (lab > 0)), 120 + blur(800 * (lab > 0) + 400), 120 + blur(400 * (lab > 0))]
    _write(tmp_path / "f", lab, chans, zstack=True)
    ms.measure(tmp_path / "f", CFG, "3d")
    info = json.loads((tmp_path / "f" / ms.META_NAME).read_text())
    # planes 0-1 and 9 are outside the slab by > 2 planes, but blurred tissue is still there
    assert info["empty_planes"] == []
    assert info["background"]["1"]["offset"]["estimator"] == "image_p0.5"


def test_distance_profiles_and_ffqc_grid(tmp_path):
    """Profile of the known sparse field: nucleus 1000 and cytoplasm 300 above the
    floor, so the profile steps from ~1147 inside to ~447 in the first ring pixels;
    the flat-field grid of a uniform background is 1 everywhere it is defined."""
    lab, chans, _ = _sparse_field(np.random.default_rng(0))
    _write(tmp_path / "f", lab, chans, zstack=True)
    ms.measure(tmp_path / "f", CFG, "3d", saturation_value=65535)
    info = json.loads((tmp_path / "f" / ms.META_NAME).read_text())
    prof = info["profiles"]
    d = np.array(prof["distance_px"])
    m = np.array(prof["mean"]["1"])
    assert d[0] == -ms.PROFILE_IN_PX and d[-1] == ms.PROFILE_OUT_PX
    inside = m[(d < -2) & np.isfinite(m)]
    outside = m[(d >= 3) & (d <= 6)]
    assert inside.min() > 1000 and np.all(outside < 600) and np.all(outside > 300)
    z = np.load(tmp_path / "f" / ms.FFQC_NAME)
    assert z["all_ch1"].shape == (ms.FFQC_GRID, ms.FFQC_GRID)
    free = z["free_ch1"][np.isfinite(z["free_ch1"])]
    assert free.size and np.allclose(free, 1.0, atol=0.05)


def test_junction_split(tmp_path):
    """A bright membrane line through the ring is assigned to ringjunc, not ringcyto."""
    shape = (1, 80, 80)
    lab = _cylinders(shape, [(40, 40)], 8, 0, 0)
    base = 100.0 * np.ones(shape)
    mem = base + 200.0 * (lab == 0)
    yy, xx = np.indices(shape[1:])
    ring_line = np.abs(np.hypot(yy - 40, xx - 40) - 12) < 1.0      # membrane at 12 px
    mem[0][ring_line] += 2000
    chans = [base + 2000 * (lab > 0), mem]
    _write(tmp_path / "f", lab, chans, zstack=False, mode="2d")
    cfg = {"channels": {"dapi_index": 0, "marker_channels": [1]},
           "measurement": {"junction_channels": [1], "body_k": 0.0,
                           "compartments": {"ring_inner_um": 1.3, "ring_outer_um": 10.0},
                           "background": {"min_free_px": 50, "min_free_region_um2": 5}}}
    ms.measure(tmp_path / "f", cfg, "2d")
    cells = pd.read_parquet(tmp_path / "f" / ms.CELLS_NAME)
    junc, cyto = cells["ringjunc1__ch1__mean"].iloc[0], cells["ringcyto1__ch1__mean"].iloc[0]
    assert junc > cyto + 1000


# ---------------------------------------------------------------------------
# Flat field (MEASUREMENT.md Section 5.4)
# ---------------------------------------------------------------------------

def _vignette(shape_yx, depth=0.35):
    """Smooth illumination map, 1 at the center and 1 − depth at the corners,
    normalized to mean 1 (the form _load_flatfield expects)."""
    yy, xx = np.indices(shape_yx)
    cy, cx = (shape_yx[0] - 1) / 2, (shape_yx[1] - 1) / 2
    r2 = ((yy - cy) / cy) ** 2 + ((xx - cx) / cx) ** 2
    f = 1.0 - depth * r2 / 2.0
    return f / f.mean()


def test_flatfield_apply_recovers_the_even_field(tmp_path):
    """An image dimmed by a known illumination map, corrected with that map,
    must give back the values of the even field: the corrected compartment means
    and the corrected floor, which is what downstream subtracts."""
    lab, chans, haze = _sparse_field(np.random.default_rng(0))
    f = _vignette(lab.shape[1:])
    offset = 100.0
    dim = [offset + (c - offset) * f[None] for c in chans]
    _write(tmp_path / "f", lab, dim, zstack=True)
    maps = tmp_path / "maps"
    maps.mkdir()
    np.savez(maps / "ff.npz", **{f"ch{c}": f for c in range(3)})
    cfg = {**CFG, "_root": str(tmp_path),                      # relative to the config folder
           "measurement": {**CFG["measurement"], "flatfield": "apply",
                           "flatfield_map": "maps/ff.npz"}}
    assert ms.measure(tmp_path / "f", cfg, "3d", saturation_value=65535)
    info = json.loads((tmp_path / "f" / ms.META_NAME).read_text())
    cells = pd.read_parquet(tmp_path / "f" / ms.CELLS_NAME)
    assert info["flatfield"]["applied"] is True
    assert info["flatfield"]["map_resolved"] == str(maps / "ff.npz")
    assert info["flatfield"]["channels"] == [0, 1, 2]
    # the corrected value is the even field's; the uncorrected one is biased by F
    unc = cells["core1.3__ch1__mean"].to_numpy()
    cor = cells["core1.3__ch1__mean_ff"].to_numpy()
    truth = 1147.5
    assert np.allclose(cor, truth, rtol=0.01)
    assert np.abs(unc - truth).mean() > 5 * np.abs(cor - truth).mean()
    assert np.allclose(cells["floor_ff__ch1"], 147.5, rtol=0.05)
    assert (cells["floor_ff__ch1"] - cells["floor__ch1"]).abs().max() < 20


def test_flatfield_map_missing_is_a_warning_not_a_crash(tmp_path):
    lab, chans, _ = _sparse_field(np.random.default_rng(0))
    _write(tmp_path / "f", lab, chans, zstack=True)
    cfg = {**CFG, "_root": str(tmp_path),
           "measurement": {**CFG["measurement"], "flatfield": "apply",
                           "flatfield_map": "maps/absent.npz"}}
    assert ms.measure(tmp_path / "f", cfg, "3d", saturation_value=65535)
    info = json.loads((tmp_path / "f" / ms.META_NAME).read_text())
    assert info["flatfield"]["applied"] is False
    assert any("not found" in w for w in info["warnings"])
    cells = pd.read_parquet(tmp_path / "f" / ms.CELLS_NAME)
    assert "core1.3__ch1__mean_ff" not in cells.columns


def test_flatfield_changes_the_hash_only_when_applied(tmp_path):
    base = {**CFG["measurement"]}
    h_qc = ms.settings_hash(ms.settings({"measurement": base}), [0, 1], "3d")
    h_none = ms.settings_hash(ms.settings({"measurement": {**base, "flatfield": "none"}}),
                              [0, 1], "3d")
    h_apply = ms.settings_hash(ms.settings({"measurement": {**base, "flatfield": "apply"}}),
                               [0, 1], "3d")
    assert h_qc != h_apply and h_none != h_apply
    # the revision rides along only for apply, so qc plates are never re-measured
    saved = ms.FLATFIELD_REVISION
    try:
        ms.FLATFIELD_REVISION = saved + 1
        assert ms.settings_hash(ms.settings({"measurement": base}), [0, 1], "3d") == h_qc
        assert ms.settings_hash(ms.settings({"measurement": {**base, "flatfield": "apply"}}),
                                [0, 1], "3d") != h_apply
    finally:
        ms.FLATFIELD_REVISION = saved
