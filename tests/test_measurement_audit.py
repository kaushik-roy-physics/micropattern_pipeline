"""
The plate-level measurement audit (src/downstream/measurement.py) on assembled
tables built by hand, so that every rule meets a case whose answer is known:

* nuclear-stain rule: a factor shared by marker and DAPI (β > ½) earns a per-cell
  correction; DAPI noise of its own (β < ½) does not, and a field DAPI that
  follows the condition blocks the field correction even when β_f > ½;
* erosion plateau: edge mixing lowers the whole-nucleus mean, the cores agree;
* tissue floor t: the median of the negative control, per plate;
* spot rule: condition-independent spots are removed (exactly), spots that
  follow the condition are kept and counted;
* freezing: decisions are written beside the config and win on the next run.

Shared verbatim by both pipelines.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from downstream import measurement as mv3  # noqa: E402
from downstream.data import Data  # noqa: E402

CFG = {"conditions": {"condition_key": ["dose"], "control_column": "class",
                      "control_values": ["control"]},
       "measurement": {"audit": {"n_perm": 199}}}


def _plate(rng, n_fields_per=6, n=150, shared_sd=0.0, own_sd=0.3, dapi_follows=False,
           marker="PITX2", dose_effect=(0, 300, 900, 2000), spots_follow=None):
    """Cells × one marker; doses 0 (control) .. 3; DAPI and marker share a factor
    of log-SD *shared_sd*; DAPI has its own log-SD *own_sd*."""
    cells, inten, fields, spots = [], [], [], []
    uid = 0
    fid = 0
    for di, level in enumerate(dose_effect):
        for f in range(n_fields_per):
            k = np.exp(rng.normal(0, shared_sd, n))
            d_true = 1500 * np.exp(rng.normal(0, own_sd, n)) * (1.3 if dapi_follows and di else 1)
            m_true = (level + 200) * np.exp(rng.normal(0, 0.1, n))
            floor = 100.0
            D = d_true * k + floor
            M = m_true * k + floor
            u = np.arange(uid, uid + n)
            cells.append(pd.DataFrame({
                "cell_uid": u, "field_id": fid, "dataset": "d", "seg_mode": "3d",
                "plate_id": "p1", "stain_set": "s1", "well": f"W{di}{f // 2}", "dose": di,
                "class": "control" if di == 0 else "sample", "cy": rng.uniform(0, 1000, n),
                "cx": rng.uniform(0, 1000, n), "touches_border": False, "n_whole": 400.0,
                "n_core0.65": 300.0, "n_core1.3": 220.0, "n_core2": 150.0, "n_territory": 900.0,
                "dapi_floor": floor, **{f"dapi_m_{c}": D for c in mv3.NUCLEAR_COMPS},
                "height_um": rng.uniform(0, 10, n), "volume_um3": rng.uniform(300, 600, n)}))
            inten.append(pd.DataFrame({
                "cell_uid": u, "marker": marker, "channel": 1, "raw": M, "dapi_norm": M / D,
                "floor": floor, "m_whole": floor + 0.85 * (M - floor), "m_core0.65": M,
                "m_core1.3": M * 1.005, "m_core2": M * 1.01, "m_rim": floor + 0.5 * (M - floor),
                "m_ring": floor + 0.2 * (M - floor), "m_ringbody": floor + 0.25 * (M - floor),
                "n_ringbody": 200.0, "body_channel": 1.0, "sat_nuc": 0.0, "sat_ring": 0.0}))
            fields.append({"field_id": fid, "marker": marker, "channel": 1, "tissue_vox": n * 1300.0,
                           "debris_fraction": 0.0})
            # spots: background aggregates in every field (score ~ U[5, 12]); with
            # spots_follow, extra bright spots rise with dose
            n_sp = 40
            sc = rng.uniform(5, 12, n_sp)
            if spots_follow:
                extra = int(spots_follow * di)
                sc = np.concatenate([sc, rng.uniform(15, 30, extra)])
            own = rng.choice(u, sc.size)
            spots.append(pd.DataFrame({"field_id": fid, "marker": marker, "channel": 1,
                                       "id": np.arange(sc.size) + 1, "cell_uid": own.astype(float),
                                       "peak_score": sc, "n_vox": 4, "peak_value": 5000.0}))
            uid += n
            fid += 1
    cells = pd.concat(cells, ignore_index=True)
    inten = pd.concat(inten, ignore_index=True)
    inten["marker"] = inten["marker"].astype("category")
    return Data(cells, inten), pd.DataFrame(fields), pd.concat(spots, ignore_index=True)


def _audit(tmp_path, data, fields, spots, contrib=None, cfg=CFG, root=None):
    fields.to_parquet(tmp_path / mv3.FIELDS_NAME)
    spots.to_parquet(tmp_path / mv3.SPOTS_NAME)
    if contrib is not None:
        contrib.to_parquet(tmp_path / mv3.CONTRIB_NAME)
    au = mv3.Audit(data, cfg, tmp_path, experiment_root=root)
    resolved = au.run()
    return au, resolved


def test_dapi_rule_shared_factor_divides(tmp_path):
    data, f, s = _plate(np.random.default_rng(0), shared_sd=0.5, own_sd=0.1)
    au, res = _audit(tmp_path, data, f, s)
    d = au.decisions["3d|PITX2"]
    assert d["class"] == mv3.NUCLEAR
    assert all(v > 0.5 for v in d["dapi"]["beta_w"].values()), d["dapi"]
    assert d["space"] == mv3.DAPI_CELL and res["PITX2"]["space"] == mv3.DAPI_CELL


def test_dapi_rule_own_noise_does_not_divide(tmp_path):
    data, f, s = _plate(np.random.default_rng(1), shared_sd=0.05, own_sd=0.4)
    au, _ = _audit(tmp_path, data, f, s)
    d = au.decisions["3d|PITX2"]
    assert all(v < 0.5 for v in d["dapi"]["beta_w"].values()), d["dapi"]
    assert d["space"] == mv3.BGSUB


def test_field_dapi_that_follows_condition_blocks_field_correction(tmp_path):
    data, f, s = _plate(np.random.default_rng(2), shared_sd=0.05, own_sd=0.2, dapi_follows=True)
    au, _ = _audit(tmp_path, data, f, s)
    d = au.decisions["3d|PITX2"]
    assert d["dapi"]["p_dapi_condition"] < 0.05
    assert d["space"] != mv3.DAPI_FIELD


def test_plateau_tissue_floor_and_bgsub(tmp_path):
    data, f, s = _plate(np.random.default_rng(3))
    au, _ = _audit(tmp_path, data, f, s)
    d = au.decisions["3d|PITX2"]
    # whole is 15 % low (edge mixing); core0.65 → core1.3 changes 0.5 % < 3 %
    assert d["compartment"] == "core0.65", d["plateau"]
    inten = data.intensities
    neg = data.cells["class"].to_numpy()[inten["cell_uid"]] == "control"
    bg = inten["bgsub"].to_numpy()
    assert np.allclose(bg, (inten["m_core0.65"] - 100).to_numpy(), equal_nan=True) or \
        d["spots"]["policy"] == "remove"
    t = au.tables["t"]
    assert abs(t["t"].iloc[0] - np.median(bg[neg])) / np.median(bg[neg]) < 0.05
    assert np.nanmedian(inten.loc[neg, "above_neg"]) < 5


def test_spot_rule_removes_constant_and_keeps_dose_dependent(tmp_path):
    data, f, s = _plate(np.random.default_rng(4))
    au, _ = _audit(tmp_path, data, f, s)
    sp = au.decisions["3d|PITX2"]["spots"]
    assert sp["policy"] == "remove", sp
    (tmp_path / "b").mkdir()
    data2, f2, s2 = _plate(np.random.default_rng(5), spots_follow=150)
    au2, _ = _audit(tmp_path / "b", data2, f2, s2)
    sp2 = au2.decisions["3d|PITX2"]["spots"]
    assert sp2["policy"] == "keep" and sp2["p"] < 0.05, sp2
    spc = data2.intensities["spots_per_cell"].to_numpy()
    dose = data2.cells["dose"].to_numpy()[data2.intensities["cell_uid"]]
    assert spc[dose == 3].mean() > spc[dose == 0].mean()


def test_spot_free_mean_is_exact(tmp_path):
    data, f, s = _plate(np.random.default_rng(6), n_fields_per=6)
    inten = data.intensities
    u0 = int(inten["cell_uid"].iloc[0])
    # one spot of 10 voxels summing to 10 × 9000 inside the core0.65 (300 voxels) of cell u0
    contrib = pd.DataFrame({"field_id": [0], "marker": ["PITX2"], "cell_uid": [u0],
                            "compartment": ["core0.65"], "id": [999], "peak_score": [50.0],
                            "n_vox": [10], "sum": [90000.0]})
    au = mv3.Audit(data, CFG, tmp_path)
    au.contrib = contrib
    block = inten.iloc[:5]
    got = au.spot_free(block, "PITX2", "core0.65", 8.0)
    m = float(block["m_core0.65"].iloc[0])
    assert abs(got[0] - (300 * m - 90000) / 290) < 1e-6
    assert np.allclose(got[1:], block["m_core0.65"].to_numpy()[1:])


def test_frozen_decisions_win(tmp_path):
    data, f, s = _plate(np.random.default_rng(7), shared_sd=0.5, own_sd=0.1)
    root = tmp_path / "exp"
    root.mkdir()
    au, _ = _audit(tmp_path, data, f, s, root=root)
    au.write(lambda df, name: df.to_csv(tmp_path / name, index=False), {})
    frozen = root / mv3.FROZEN_NAME
    assert frozen.exists() and "3d|PITX2" in frozen.read_text()
    text = frozen.read_text().replace("space: dapi_cell", "space: bgsub")
    frozen.write_text(text)
    data2, f2, s2 = _plate(np.random.default_rng(7), shared_sd=0.5, own_sd=0.1)
    au2, res2 = _audit(tmp_path, data2, f2, s2, root=root)
    assert au2.decisions["3d|PITX2"]["space"] == mv3.BGSUB
    assert au2.decisions["3d|PITX2"]["space_source"] == "frozen"
    # an explicit config value beats the frozen one
    cfg = {**CFG, "measurement": {**CFG["measurement"],
                                  "markers": {"PITX2": {"space": "dapi_field"}}}}
    data3, f3, s3 = _plate(np.random.default_rng(7), shared_sd=0.5, own_sd=0.1)
    au3, _ = _audit(tmp_path, data3, f3, s3, cfg=cfg, root=root)
    assert au3.decisions["3d|PITX2"]["space"] == mv3.DAPI_FIELD


def test_space_for_follows_the_resolution(tmp_path):
    data, f, s = _plate(np.random.default_rng(8), shared_sd=0.05, own_sd=0.4)
    au, res = _audit(tmp_path, data, f, s)
    data.resolved = res
    assert data.space_for("PITX2", CFG) == mv3.BGSUB
    cfg = {**CFG, "markers": {"PITX2": {"space": "raw"}}}
    assert data.space_for("PITX2", cfg) == "raw"           # explicit config wins
    data.resolved = None
    assert data.space_for("PITX2", {**CFG, "default_space": "dapi_norm"}) == "dapi_norm"


def test_classes_from_catalog_and_data(tmp_path):
    data, f, s = _plate(np.random.default_rng(9), marker="LEFTY")
    au, _ = _audit(tmp_path, data, f, s)
    d = au.decisions["3d|LEFTY"]
    assert d["class"] == mv3.SECRETED and d["compartment"] == "ring"
    assert d["space"] == mv3.BGSUB                         # never ÷ DAPI


def test_helpers():
    rng = np.random.default_rng(0)
    g = np.repeat(["a", "b", "c"], 10)
    v = rng.normal(0, 1, 30) + (g == "c") * 3
    assert mv3.perm_test_groups(v, g, 499) < 0.01
    assert mv3.perm_test_groups(rng.normal(0, 1, 30), g, 499) > 0.01
    dose = np.array([0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10])
    resp = 1 + 9 / (1 + (0.3 / np.where(dose > 0, dose, 1e-9)) ** 1.2)
    assert abs(mv3.hill_ec50(dose, resp) - 0.3) / 0.3 < 0.05


def test_truncated_and_clipped_nuclei_get_no_v3_value(tmp_path):
    data, f, s = _plate(np.random.default_rng(10))
    cells = data.cells
    cells.loc[cells.index[:30], "touches_border"] = True
    data.intensities.loc[data.intensities.index[100:110], "sat_nuc"] = 0.05
    au, _ = _audit(tmp_path, data, f, s)
    bg = data.intensities["bgsub"].to_numpy()
    assert np.isnan(bg[:30]).all() and np.isnan(bg[100:110]).all()
    assert np.isfinite(bg[30:100]).all()


def test_debris_that_follows_condition_drops_no_field(tmp_path):
    """Debris fraction rising with dose (bright nuclear stain) must not drop the top
    dose; one field far above its own condition is dropped."""
    data, f, s = _plate(np.random.default_rng(11))
    dose = data.cells.groupby("field_id")["dose"].first()
    f["debris_fraction"] = 0.03 + 0.03 * f["field_id"].map(dose).to_numpy()   # up to 12 %
    f.loc[f["field_id"] == 2, "debris_fraction"] = 0.6                     # one bad dose-0 field
    au, _ = _audit(tmp_path, data, f, s)
    assert au.decisions["3d|PITX2"]["debris_fields_dropped"] == [2]


def test_mixed_field_with_tissue_as_cell_free_gets_the_plate_haze(tmp_path):
    """AW65-like: sparse / empty-plane fields read offset + 60; one mixed field's
    'cell-free' pixels are tissue (offset + 300). Its floor becomes offset + 60."""
    data, f, s = _plate(np.random.default_rng(12))
    n = len(f)
    f = f.assign(projection="none (3-D)", offset=500.0, regime="sparse",
                 floor_estimators="cell_free", floor_median=560.0 + np.arange(n) % 3)
    f.loc[f["field_id"] == 5, ["regime", "floor_median"]] = ["mixed", 800.0]
    f.loc[f["field_id"] == 6, ["regime", "floor_median"]] = ["mixed", 563.0]      # fine
    au, _ = _audit(tmp_path, data, f, s)
    fx = au.floor_fixes
    assert list(fx["field_id"]) == [5]
    assert abs(fx["floor_used"].iloc[0] - 561.0) < 1.5
