"""
Figures of the measurement audit (``figures/measurement/``): one per decision,
each showing the evidence the rule read (``docs/MEASUREMENT.md`` Sections 4-8).

Self-contained matplotlib, colors from :mod:`downstream.style` (Okabe-Ito), and
line styles or markers wherever two series must be told apart without color.
Shared verbatim by both pipelines.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .. import style

logger = logging.getLogger(__name__)
OI = style.OKABE_ITO
GROUP = "measurement"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    _plt().close(fig)
    return path


def draw_all(au, ctx) -> list:
    ctx.reset_figures(GROUP)
    out = []
    for fn in (regimes, backgrounds, profiles, flatfield):
        try:
            p = fn(au, ctx)
            if p:
                out.append(p)
        except Exception:                                # noqa: BLE001
            logger.exception("measurement figure %s failed", fn.__name__)
    for key, dec in au.decisions.items():
        for fn in (plateau, dapi, spots):
            try:
                p = fn(au, ctx, key, dec)
                if p:
                    out.append(p)
            except Exception:                            # noqa: BLE001
                logger.exception("measurement figure %s/%s failed", fn.__name__, key)
    try:
        out += sensitivity(au, ctx)
    except Exception:                                    # noqa: BLE001
        logger.exception("measurement sensitivity figures failed")
    return out


def _fname(key: str, stem: str) -> str:
    seg, marker = key.split("|", 1)
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in marker)
    return f"{stem}_{safe}_{seg}.png"


# ---------------------------------------------------------------------------

def regimes(au, ctx):
    f = au.fields.drop_duplicates("field_id") if len(au.fields) else pd.DataFrame()
    if not len(f):
        return None
    plt = _plt()
    img_bg = {}
    for ds in au.datasets or []:
        img_bg = ((ds.cfg.get("measurement") or {}).get("background") or {})
        break
    sp = float(img_bg.get("regime_sparse_min", 0.15))
    cf = float(img_bg.get("regime_confluent_max", 0.02))
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    x = f["free_fraction"].astype(float).clip(lower=1e-4)
    bins = np.logspace(-4, 0, 41)
    for i, (proj, part) in enumerate(f.groupby("projection")):
        ax.hist(part["free_fraction"].astype(float).clip(lower=1e-4), bins=bins,
                histtype="step", lw=1.6, color=style.color(i), ls=["-", "--", ":"][i % 3],
                label=f"{proj} ({len(part)} fields)")
    ax.set_xscale("log")
    for v, lab, ha in ((cf, "confluent < ", "right"), (sp, " sparse ≥ ", "left")):
        ax.axvline(v, color=OI["vermillion"], ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.95, f"{lab}{v:g} ", color=OI["vermillion"],
                va="top", ha=ha, fontsize=8)
    counts = f["regime"].value_counts().to_dict()
    ax.set_title("Field regime: fraction of tissue-slab pixels > 10 µm from any nucleus\n"
                 + ", ".join(f"{k} {v}" for k, v in counts.items()), fontsize=9)
    ax.set_xlabel("free fraction (log)")
    ax.set_ylabel("fields")
    ax.legend(fontsize=8, frameon=False)
    del x
    return _save(fig, ctx.figure(GROUP, "regimes.png"))


def backgrounds(au, ctx):
    f = au.fields
    if not len(f):
        return None
    plt = _plt()
    chans = sorted(f["marker"].astype(str).unique())
    fig, axes = plt.subplots(1, len(chans), figsize=(3.2 * len(chans), 3.0), squeeze=False)
    for ax, m in zip(axes[0], chans):
        part = f[f["marker"].astype(str) == m].sort_values("field_id")
        x = np.arange(len(part))
        ax.plot(x, part["offset"].astype(float), "o", ms=2.5, color=OI["blue"], label="offset o")
        ax.plot(x, part["floor_median"].astype(float), "^", ms=2.5, color=OI["orange"],
                label="floor o + h (median over planes)")
        est = part["offset_estimator"].astype(str).value_counts().to_dict()
        fest = part["floor_estimators"].astype(str).value_counts().to_dict()
        ax.set_title(f"{m}\noffset: {', '.join(f'{k} {v}' for k, v in est.items())}\n"
                     f"floor: {', '.join(f'{k} {v}' for k, v in list(fest.items())[:3])}",
                     fontsize=7)
        ax.set_xlabel("field (assembly order)")
    axes[0][0].set_ylabel("counts")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("Background per field and the estimator that produced it", fontsize=9)
    return _save(fig, ctx.figure(GROUP, "backgrounds.png"))


def profiles(au, ctx):
    tab = au.tables.get("ring_edges", pd.DataFrame()) if hasattr(au, "tables") else pd.DataFrame()
    decs = [(k, d) for k, d in au.decisions.items() if d.get("ring_edges")]
    if not decs:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    s = au.s
    for i, (k, d) in enumerate(decs):
        e = d["ring_edges"]
        x = np.array(e["distance_px"], float) * e["pixel_size_um"]
        y = np.array(e["median_profile"], float)
        ok = np.isfinite(y) & (x != 0)
        if ok.sum() < 3:
            continue
        yn = y / np.nanmax(np.abs(y[ok]))
        st = style.series_style(i)
        ax.plot(x[ok], yn[ok], color=st["color"], ls=["-", "--", ":", "-."][i % 4],
                marker=st.get("marker", "o"), ms=3, lw=1.2, label=k.replace("|", " "))
    ri, ro = 1.3, 3.9
    ax.axvspan(ri, ro, color=OI["sky"], alpha=0.15, lw=0)
    ax.text((ri + ro) / 2, 1.02, "ring", ha="center", fontsize=8, color=OI["blue"])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("distance from the nuclear edge (µm; negative = inside)")
    ax.set_ylabel("floor-subtracted mean / max")
    ax.set_title("Distance profiles (median over fields): where each stain sits", fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    del tab, s
    return _save(fig, ctx.figure(GROUP, "distance_profiles.png"))


def flatfield(au, ctx):
    from pathlib import Path
    p = Path(au.out) / "flatfield_estimate.npz"
    if not p.exists():
        return None
    z = np.load(p)
    keys = [k for k in z.files if not k.endswith("_raw")]
    if not keys:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(keys), figsize=(2.6 * len(keys), 2.8), squeeze=False)
    rows = {f"{r['seg_mode']}_ch{r['channel']}": r for r in (au.ff_rows or [])}
    for ax, k in zip(axes[0], keys):
        im = ax.imshow(z[k], cmap="cividis", vmin=0.6, vmax=1.2)
        r = rows.get(k, {})
        ax.set_title(f"{k}\ncorner/center {r.get('corner_over_center', np.nan):.2f}, "
                     f"split-half r {r.get('split_half_r', np.nan):.2f}\n{r.get('recommend', '')}",
                     fontsize=7)
        ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="F (mean 1)")
    fig.suptitle("Flat field estimated from the plate (QC only: nothing is applied)", fontsize=9)
    return _save(fig, ctx.figure(GROUP, "flatfield.png"))


def plateau(au, ctx, key, dec):
    ev = dec.get("plateau") or {}
    med = ev.get("medians")
    if not med:
        return None
    plt = _plt()
    comps = ev["candidates"]
    conds = list(next(iter(med.values())).keys())
    vals = pd.DataFrame({c: pd.Series(med[c]) for c in comps}).reindex(conds)
    top = vals[comps[0]].sort_values(ascending=False).index[:8]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    x = np.arange(len(comps))
    for i, c in enumerate(top):
        st = style.series_style(i)
        ax.plot(x, vals.loc[c].to_numpy(float), color=st["color"], marker=st.get("marker", "o"),
                ls=["-", "--", ":", "-."][i % 4], lw=1.2, ms=4, label=str(c)[:28])
    if dec["compartment"] in comps:
        ax.axvline(comps.index(dec["compartment"]), color=OI["vermillion"], ls="--", lw=1)
    ax.set_xticks(x, comps)
    ch = ev.get("change", {})
    ax.set_title(f"{key.replace('|', ' ')}: erosion plateau → {dec['compartment']}\n"
                 + ", ".join(f"{k} {v:.1%}" for k, v in ch.items() if np.isfinite(v))
                 + (f"; rim/core {ev['rim_over_core']:.2f}" if np.isfinite(ev.get("rim_over_core", np.nan)) else ""),
                 fontsize=8)
    ax.set_ylabel("median per condition, − floor")
    ax.legend(fontsize=6, frameon=False, ncol=2)
    return _save(fig, ctx.figure(GROUP, _fname(key, "plateau")))


def dapi(au, ctx, key, dec):
    d = dec.get("dapi") or {}
    if not d:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    bw = d.get("beta_w", {})
    labels = [f"β_w {k}" for k in bw] + ["β_f fields"]
    vals = list(bw.values()) + [d.get("beta_f", np.nan)]
    y = np.arange(len(vals))
    ax.barh(y, [v if v is not None and np.isfinite(v) else 0 for v in vals],
            color=[OI["blue"]] * len(bw) + [OI["green"]], height=0.6)
    for yi, v in zip(y, vals):
        ax.text((v if v is not None and np.isfinite(v) else 0) + 0.02, yi,
                f"{v:.2f}" if v is not None and np.isfinite(v) else "n/a", va="center", fontsize=8)
    thr = float(au.a["dapi_slope_threshold"])
    ax.axvline(thr, color=OI["vermillion"], ls="--", lw=1)
    ax.axvline(1.0, color="k", ls=":", lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlim(min(-0.2, np.nanmin([v for v in vals if v is not None] + [0]) - 0.1), 1.4)
    p = d.get("p_dapi_condition", np.nan)
    ax.set_title(f"{key.replace('|', ' ')}: nuclear-stain rule → {dec['space']}\n"
                 f"slope of ln marker on ln DAPI; divide only if > {thr} "
                 f"(field DAPI vs condition p = {p:.3g})", fontsize=8)
    ax.set_xlabel("slope β")
    return _save(fig, ctx.figure(GROUP, _fname(key, "dapi_rule")))


def spots(au, ctx, key, dec):
    cal = dec.get("spot_calibration")
    sp = dec.get("spots") or {}
    dens = sp.get("density_by_condition")
    if not cal and not dens:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    if cal:
        k, fr = np.array(cal["k"]), np.array(cal["flagged_fraction"])
        axes[0].semilogy(k, np.clip(fr, 1e-7, None), color=OI["blue"])
        axes[0].axhline(float(au.s["spot_negative_rate"]), color=OI["vermillion"], ls="--", lw=1)
        axes[0].axvline(sp.get("k", np.nan), color="k", ls=":", lw=1)
        axes[0].set_xlabel("spot threshold k (robust SD of top-hat)")
        axes[0].set_ylabel("negative-tissue voxels flagged")
        axes[0].set_title(f"calibration on negatives: k = {sp.get('k', np.nan):g}", fontsize=8)
    else:
        axes[0].text(0.5, 0.5, f"no negative control:\nk = {sp.get('k', np.nan):g} (default)",
                     ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_axis_off()
    if dens:
        s = pd.Series(dens).sort_values()
        axes[1].barh(np.arange(len(s)), s.to_numpy(), color=OI["green"], height=0.6)
        axes[1].set_yticks(np.arange(len(s)), [str(c)[:30] for c in s.index], fontsize=6)
        axes[1].set_xlabel("spots per cell (median over fields)")
    axes[1].set_title(f"policy: {sp.get('policy')} (p = {sp.get('p', np.nan):.3g}, "
                      f"fold {sp.get('fold', np.nan):.2f})", fontsize=8)
    fig.suptitle(f"{key.replace('|', ' ')}: spot rule", fontsize=9)
    return _save(fig, ctx.figure(GROUP, _fname(key, "spots")))


def sensitivity(au, ctx) -> list:
    tab = au.tables.get("sensitivity", pd.DataFrame()) if hasattr(au, "tables") else pd.DataFrame()
    if not len(tab):
        return []
    plt = _plt()
    out = []
    for (sm, m), part in tab.groupby(["seg_mode", "marker"]):
        meds = {r["alternative"]: json.loads(r["condition_medians"]) for _, r in part.iterrows()}
        prim = part[part["is_primary"]]
        if not len(prim):
            continue
        order = pd.Series(meds[prim["alternative"].iloc[0]]).sort_values().index.tolist()
        alts = list(meds)
        fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(alts) + 1.6))
        pick = sorted(set(np.linspace(0, len(order) - 1, min(8, len(order))).round().astype(int)))
        for j, c in enumerate([order[k] for k in pick]):   # spread over the primary's ranking
            xs = []
            for a in alts:
                s = pd.Series(meds[a])
                lo, hi = s.min(), s.max()
                xs.append((s.get(c, np.nan) - lo) / (hi - lo) if hi > lo else np.nan)
            st = style.series_style(j)
            ax.plot(xs, np.arange(len(alts)), ls="none", marker=st.get("marker", "o"),
                    color=st["color"], ms=5, label=str(c)[:28])
        flags = dict(zip(part["alternative"], part["flag"].fillna("")))
        ax.set_yticks(np.arange(len(alts)),
                      [f"{a}{'  ⚠ ' + flags[a] if flags.get(a) else ''}" for a in alts], fontsize=7)
        ax.set_xlabel("condition median, scaled to each definition's range (0 = lowest, 1 = highest)")
        ax.set_title(f"{m} ({sm}): does the definition change the result?", fontsize=9)
        ax.legend(fontsize=6, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in str(m))
        out.append(_save(fig, ctx.figure(GROUP, f"sensitivity_{safe}_{sm}.png")))
    return out


__all__ = ["draw_all"]
