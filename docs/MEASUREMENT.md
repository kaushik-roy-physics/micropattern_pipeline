# Measurement model (analysis_pipeline_v2 3.0 / micropattern_pipeline 2.0)

> **Status (2026-11-29).** Design accepted; the numeric thresholds are accepted
> as written, and the sparse / confluent cut-offs (Section 5.2) are provisional
> until checked on real plates. Implementation proceeds in phases:
>
> | Phase | Content | Status |
> |:--|:--|:--|
> | 1 | per-image measurement: compartments, geometry, offset and floor, regime, body masks, spot candidates, slab-mean projection, optional flat field (Sections 3, 4, 5.1–5.2, 7, 9; files in Section 12) | **implemented** |
> | 2 | plate-level audit: tissue floor from negatives, spot rule, DAPI rule, erosion plateau, flat-field QC, decision log (Sections 4 tissue floor, 5.3, 5.4 QC, 8, 10) | planned |
> | 3 | readouts, spaces, gates, sensitivity tables, report section (Sections 6, 8, 10) | planned |
> | 4 | optional modules: ring calibration, junction split, covariates, granules | planned |
>
> The survey that motivates the design is
> `KR/TODO_intensity_standardization_strategy.md`. This file is shared verbatim by
> both pipelines (`tools/check_shared.sh`).

This document answers one question: **how does a pixel value become a number per
cell, and why each step is done the way it is.** Every readout the pipeline
reports is derived by the steps below, in this order, and every choice the
pipeline makes for you is written to a per-plate decision log that you can read,
override and freeze.

---

## 1. What a pixel contains

For a voxel $v$ of channel $c$,

$$I_c(v) = \underbrace{o_c}_{\text{camera}} + \underbrace{h_c(v)}_{\text{optical floor}} + \underbrace{t_c(v)}_{\text{tissue floor}} + \underbrace{F(v)\, s_c(v)}_{\text{signal}} .$$

| Term | Physical origin | Exists | Varies with |
|:--|:--|:--|:--|
| $o$ | camera offset, dark current | everywhere, also with the shutter closed | exposure, gain, camera |
| $h$ | out-of-focus haze, scattered excitation, medium | everywhere in the light path | plane $z$, slowly in $x,y$ |
| $t$ | autofluorescence, antibody bound to the wrong protein | **inside tissue only** | cell type, staining, well |
| $F$ | illumination and detection non-uniformity (flat field) | multiplies everything that is fluorescence | $x,y$ within a tile |
| $s$ | the protein you stained for | where it is | biology |

Two consequences shape the whole pipeline.

1. **Background adds; it does not multiply.** It must be *subtracted*. Dividing
   by a reference removes it only if it is proportional to the signal, and it is
   not: an inhibitor well has background and no signal. A ratio of
   unsubtracted values is compressed toward 1 (N:C, rim/interior, fold
   changes), and a ratio gate of unsubtracted values depends on the
   denominator ($b_M/D$ for a negative cell).
2. **No single estimator sees all three terms.** A dark frame sees only $o$.
   Cell-free pixels see $o+h$. Only a biologically negative cell in the same
   tissue sees $o+h+t$. The pipeline therefore estimates each term separately
   (Section 4) and records which estimator it used.

## 2. Order of operations

```
 image ──► flat field ──► subtract o + h (per plane) ──► mask artifacts
        ──► compartment statistics per nucleus ──► subtract t (negative reference)
        ──► nuclear-stain correction (only if the audit says so) ──► readout ──► gate
```

The order is not a convention. Each step assumes the previous one:

- the flat field multiplies fluorescence, not the camera offset, so
  $I \leftarrow o + (I - o)/F$ happens first;
- artifact masks are computed on floor-subtracted values, so a threshold in
  robust SD means the same thing in every plane;
- any division (by DAPI, by a cytoplasm, by a reference) happens only after
  every additive term has been removed from **both** numerator and denominator.

## 3. Compartments

Every channel is measured in every compartment in one pass over the images, so
choosing a readout later never requires re-reading an image. Sizes are given in
µm and converted with the pixel size, so a 40x plate gets the same physical
compartment as a 20x plate. All operations are **in-plane** (plane by plane in
3-D), so a ring never enters a nucleus above or below.

| Name | Definition | Statistic | Purpose |
|:--|:--|:--|:--|
| `whole` | all voxels of the nuclear mask | median and mean | legacy readout (v2 `raw`, `dapi_norm`) |
| `rim` | outermost 1-pixel shell, per plane | mean | leakage diagnostic only |
| `core_e` | in-plane erosion by $e$ µm, $e \in \{0.65, 1.3, 2.0\}$ (rounded to pixels) | mean | nuclear signal free of edge mixing |
| `corezt` | `core_1.3` without the top and bottom plane of the nucleus | mean | removes apical / basal membrane light (3-D, Section 7) |
| `ring` | band `ring_inner_um`–`ring_outer_um` outside the nucleus (default 1.3–3.9 µm), grown with `expand_labels` so neighbors split the gap | mean | per-cell cytoplasm / secreted-ligand territory |
| `ringbody` | `ring` ∩ cell-body mask | mean | N:C denominator; excludes gaps and empty surface |
| `ringcyto`, `ringjunc` | `ringbody` off / on ridges of a membranous channel | mean | free cytosol vs junction (b-catenin) |
| `territory` | Voronoi territory (`expand_labels` to the midline) ∩ cell body | mean, sum, volume µm³ | per-cell **content** = concentration × volume |
| `cap` | 1–3 planes directly above and below the nucleus, inside its footprint | mean | axial leakage diagnostic (3-D, Section 7) |

**Why means, not medians.** An eroded core of a small nucleus has a few dozen
voxels; its median is quantized to the camera's integer steps. The mean is
stable there and, after artifact masking, no longer needs the median's
robustness to bright foci. The `whole` median is kept so old results can be
reproduced.

**Why the territory.** A concentration can rise because a cell holds more
protein or because the same protein sits in less cytoplasm. On the 20261105
micropatterns that distinction reversed a conclusion. Content per cell needs
the territory volume.

**Cell-body mask.** Voxels whose Gaussian-smoothed ($\sigma$ = 1 px) value in a
*cell-filling channel* exceeds the local free level by `body_k` robust SD
(MAD × 1.4826, floored at one camera count so a noise-free reference cannot
put the threshold on the floor itself). The reference pixels are the cell-free
pixels of each plane where the regime allows, otherwise the dimmest 2 % of the
slab. Phase 1 builds one mask per marker channel (`body_channels: auto`), giving
`ringbody<c>` and `territorybody<c>` for each; the Phase 2 audit then picks the
body channel of the plate (highest body-vs-free contrast, lowest ridge fraction;
SMAD2 or SMAD2/3 when present), or you name it with
`downstream.measurement.markers`. In confluent tissue the mask keeps essentially the
whole ring, which is the correct answer there.

**Junction mask.** Sato ridge filter at scales 1 and 2 px on the membranous
channel, one Otsu threshold per stack over cell-body voxels. Computed only when a
channel is classified `membrane` or `nuclear_pool` (Section 6).

## 4. Background estimators

Each term has a preferred estimator and fallbacks, tried in order. The
estimator actually used is written per image × channel (offset) and per plane
(floor) to `measurement.json`; Phase 2 collects them plate-wide into
`tables/background.csv`.

**Floor per nucleus.** The floor can differ between planes, and a nucleus spans
several. `measurement_cells.parquet` therefore carries `floor__ch<c>`, the
per-plane floor averaged over the nucleus's own voxels. A background-subtracted
value is `<comp>__ch<c>__mean − floor__ch<c>`. Worked example: a nucleus in planes
6–13 of a stack whose floor rises 100, 105, 110 … by 5 per plane has
`floor = 100 + 5 × 9.5 = 147.5`; a core mean of 1,147.5 is 1,000 above it
(this is a test case in `tests/test_measurement.py`).

### Camera offset $o$

1. `dark_frame` (optional): a path in `measurement.background.dark_frame`, an
   image taken with the shutter closed at the plate's exposure. Its median per
   channel is $o$.
2. Empty planes: the 0.5th percentile of the empty planes (defined below; at
   least two needed).
3. The 0.5th percentile of the whole image (the v2 fallback). Flagged as
   *upper bound* in confluent tissue, where every pixel may be inside cells.

### Optical floor $o + h$, per plane

1. **Cell-free pixels**: farther than `free_distance_um` (15 µm) from every
   nucleus, in connected regions ≥ `min_free_region_um2`, with at least
   `min_free_px` of them in the plane. On micropatterns: the band
   15–75 µm outside the colony (the v2 `local` method).
2. **Empty planes outside the tissue**, for confluent stacks without cell-free
   pixels: the median of the empty planes. They contain offset plus haze but no
   tissue. A plane is empty only if it lies more than two planes outside the
   nuclear slab **and** its DAPI spread (99th − 1st percentile) is at most 5 % of
   the brightest plane's. The second condition matters: axial blur carries
   tissue light several planes past the last nucleus. On the AW65 stacks
   (trimmed to a 2-plane margin, 1 µm steps) every plane outside the nuclei
   still had 8–35 % of the peak DAPI spread and b-catenin about 200 counts above
   the offset, so none qualifies and the offset falls through to 3, which is
   what the hand analysis used. On untrimmed E3 stacks, 26 planes qualify
   (0.7–4 %).
3. The camera offset $o$ alone (haze left in; the report says so).

The regime (Section 5.2) decides which estimator is even eligible: in a field
classified *confluent*, "cell-free" pixels are rejected, because pixels 10 µm
from a nucleus are still inside cells (b-catenin "free" level 1,400 against an
offset of 530 on the AW65 plate).

### Tissue floor $t$, per marker

Only a cell that is negative by definition sees it. The pipeline takes it from
the plate map, using the keys that already define gates:

| Source | Plate-map key | Example |
|:--|:--|:--|
| per-marker negative control | `control_for: [PITX2]` or the blanket `class:` control | hPSC for PITX2, A-8301 for cNODAL / LEFTY, a KO genotype, E6 colonies |
| secondary-only well (optional) | `secondary_only: true` | measures nonspecific antibody binding for every marker of that stain set |
| unstained well (optional) | `unstained: true` | measures autofluorescence alone |

$t$ is the median of the marker's compartment value (after $o+h$ subtraction) in
those cells: one number per marker × plate × stain set × projection, or, for
spatial assays, one value per distance bin (micropatterns: per distance from the
colony edge, in the same plate row when `negative_match: row` is set). It
defines the `above_neg` space (Section 8). When no negative exists for a marker,
$t$ stays in the value and every caption of that marker says so.

**Cell-filling nonspecific components.** In negative cells, the audit regresses
each channel on every other cell-filling channel. A slope above noise (the 640
channel followed SMAD2-568 with $k \approx 0.085$ on AW65, and SMAD2/3-488 on
ESI017) is reported as a nonspecific component. A corrected version
($M - kC$) is produced as a **sensitivity check only**, never as the primary
readout.

## 5. Artifacts and regimes

### 5.1 Artifact classes

| Class | Detection | Action |
|:--|:--|:--|
| saturated voxels | value ≥ detector ceiling (v2) | nucleus excluded from that channel when > 1 % of its compartment voxels clip |
| blank channel | field median within `blank_margin` (50 a.u.) of $o$ | field × channel excluded |
| flooded MIP | nuclear signal / background < 1.05 (v2) | field flagged |
| small bright spots | white top-hat (radius `spot_radius_um`), value > $k$ robust SD above the tissue median, volume ≤ `spot_max_um3` | **conditional removal**, Section 5.3 |
| debris, fibers, bubbles | connected bright objects > `spot_max_um3`, crossing several territories or lying in cell-free area | masked; field dropped if > `debris_max_fraction` of tissue |
| illumination | flat field, Section 5.4 | QC map always; correction only when Section 5.4 says so |
| mitotic / apoptotic nuclei | DAPI per voxel > 3 robust SD above the field and volume < field median / 2 | excluded from the DAPI audit and from `dapi_cell`; flagged elsewhere |
| truncated nuclei | mask touches the image border | excluded from per-cell readouts |

### 5.2 Regime: sparse, confluent, colony

Per field, from the masks: the fraction of tissue-slab pixels farther than
10 µm from any nucleus, the median nearest-neighbor spacing in nuclear
diameters, and the stacked fraction (3-D). A field is **sparse** when the
free fraction is ≥ 0.15, **confluent** when it is < 0.02, and **mixed** in
between (provisional cut-offs, to be checked on real plates). With a colony mask (micropatterns), the outside is always *sparse* and
the inside is classified like any field. The regime selects the background
estimator (Section 4) and decides whether `ringbody` can differ from `ring`.

### 5.3 The spot rule

Bright compact spots are either nonspecific antibody aggregates, which should be
removed, or real biology (cNODAL vesicles, juxtanuclear reporter signal), which
should not. The rule decides from the data:

1. **Calibrate on negatives.** $k$ is set so that `spot_negative_rate`
   (0.1 %) of negative-tissue voxels are flagged. Without a negative, the v2
   juxta default $k = 8$ is used and the report says so.
2. **Test for condition dependence.** Spot density (spots per cell) per field is
   tested against condition with the pipeline's permutation machinery
   (dose-trend test for dose series, otherwise a permutation test over
   conditions, replicate unit as configured).
3. **Decide.** If density is condition-independent ($p \ge 0.05$ **and** the
   largest condition differs from the negative by < 1.5-fold), spots are removed
   from every compartment of that channel. Otherwise they are kept, `spots per
   cell` becomes a readout of its own, and the spot-free value is reported as a
   sensitivity check.

### 5.4 Flat field

**Source images are never modified.** A correction, when applied, acts in
memory on the values being measured; the estimated map $F$ is saved as its own
file, and the legacy v2 columns always come from uncorrected images.

**Why it rarely matters on a standard plate.** Every field carries the same
illumination pattern. When cells are spread over the field independently of
their signal, each field median is scaled by the same mean $F$, which cancels
in every ratio, fold change, contrast and EC50. Per-cell spread grows only as
$\sqrt{\mathrm{SD}_{	ext{bio}}^2 + \mathrm{CV}_F^2}$ (log units), and the
negative-control gate broadens by the same amount. Example: SD 0.53 with
CV$_F$ = 5 % gives 0.532.

**Measured on this scope (E3 plate, 20x, 265 MIP fields, 2026-11-29;
`KR/measurement_v3_checks/flatfield_e3/`).** The vignetting is strong and stable:
smooth-fit corner / center 0.63 to 0.71 (CV 11 to 12 %), split-half r 0.87 to
0.95 for the marker channels (DAPI map noisier, r 0.52, because nuclear texture
survives the median; its smooth fit is still usable). The cancellation argument
held for levels: field medians moved ≤ 2 % (0.986 to 1.022), log2 fold changes
by ≤ 0.03, the PITX2 level EC50 from 0.1162 to 0.1160, and the mean $F$ at cell
positions did not depend on condition for any marker (p 0.18 to 0.43). It did
**not** hold for gates: correction narrows the negative population most
(hPSC PITX2 ln SD 0.154 → 0.123), the P99 gate falls about 5 %, and the positive
fraction of unsaturated conditions rises 2 to 6 pp (up to 7 pp for NKX2-5),
nearly uniformly, so contrasts in pp change by ≤ 2 pp (PITX2 Act 0.1 − Act 0:
22.2 → 20.6 pp). Conclusion: levels and contrasts do not need it; absolute
positive fractions and gates are a few pp more accurate with it.

**Scope-level map.** Because the pattern is a property of the optics, the
preferred source is one smooth map per objective × channel, estimated once from
a large standard plate (or a dye slide), fitted with a 4th-order 2-D polynomial,
and reused by path (`flatfield: <path>`), rather than re-estimated from each
plate's few fields.

**When it does matter.** (i) Readouts that depend on position in the field:
distance from a source, radial profiles, stitched tiles. (ii) Conditions that
place their cells differently in the field (the mean $F$ at cell positions then
differs by condition; the QC tests this). (iii) Strong vignetting (corner /
center < `flatfield_vignetting_min`, 0.85).

**The danger is an $F$ that has absorbed biology.** $F$ is estimated as the
per-pixel median, over all fields, of each floor-subtracted field divided by
its median, smoothed (σ 10 µm). That isolates the optics only when the biology
sits at random positions from field to field. Micropattern colonies centered
in every tile violate this: an $F$ estimated from them would absorb, and then
erase, the radial pattern. micropattern_pipeline therefore estimates $F$ only
from a uniform reference image (dye slide) or from the cell-free surface around
colonies, never from colony pixels. Split-half maps (even vs odd fields) are
always reported; a low split-half correlation means the map is noise.

**Decision (2026-11-29).** On standard plates, apply the correction (scope-level
smooth map, by path) whenever gates or positive fractions are reported, with the
uncorrected values always reported alongside; leave it off when only levels and
contrasts are reported. The default mode stays `qc`; the config opts in.

**Modes.** `flatfield: qc` (default) estimates and maps $F$, reports its range,
CV, corner/center ratio, split-half agreement, the condition test (ii) and the
predicted added spread, and applies nothing. `apply` corrects before measurement,
$I \leftarrow o + (I - o)/F$; the audit *recommends* it, but never switches it
on by itself, when a position-dependent readout is configured or (ii) or (iii)
fails. `none` skips it. A path uses a supplied map.

## 6. Stain classes and readouts

Every marker belongs to one class. The class picks the primary readout and the
compartments it uses. Classes come from the catalog (an extension of
`downstream/signaling/catalog.py`, same spelling guardrails), from
`markers.<m>.class` in the config, or, for an unknown marker, from the data
(nuclear vs ring enrichment above $t$ in the brightest decile of cells, ridge
fraction, spot content). A data-derived class is always printed and written into
the decision log.

| Class | Catalog examples | Primary readout | Also reported | Gate |
|:--|:--|:--|:--|:--|
| `nuclear` (fate TF) | PITX2, NKX2-5, HAND1, ISL1, LEF1, SOX2, BRA | `core_e` at the plateau depth, in the audited space | level, on-level, amount EC50 | negative P99 |
| `shuttling` | SMAD2, SMAD2/3, SMAD1, YAP1 | N:C = core / `ringbody`, both floor-subtracted | nuclear level | none by default (changes only) |
| `nuclear_pool` | b-catenin | `corezt` (or core) | `ringcyto`, `ringjunc`, N:C | floor P99 for "accumulation" |
| `secreted` | cNODAL (anti-GFP), LEFTY, cLEFTY1/2 | `ring` mean; concentration per cytoplasm voxel | content per cell, spots per cell | negative P99 (A-8301, KO) |
| `membrane` | N-CAD, E-CAD | `ringjunc` | used for ring calibration | definitional negative only |

**Definitional negatives.** A gate population must be one in which the marker is
off by definition (N-CAD in hPSC is background, not weak expression). The
pipeline refuses a gate whose negative population is declared positive for that
marker.

## 7. Capabilities that depend on sampling

There is no minimum z-step. What limits a method is how many planes cross a
nucleus and how the step compares with the axial blur (2–3 µm at 20x). The
pipeline measures

$$N_z = \text{median number of planes a nucleus spans}$$

from the 3-D masks, and switches each capability on or off with a logged reason.

| Capability | Needs | Below it |
|:--|:--|:--|
| 3-D segmentation | $N_z \ge 3$ | warning; recommendation to run 2-D on a slab projection |
| stacked fraction, height covariate | $N_z \ge 3$ | 2-D proxy (DAPI intensity × area) |
| `corezt` | $N_z \ge 5$ (≥ 3 planes remain) | `core_1.3`; membrane-adjacent readouts flagged *axially contaminated* |
| `cap`, axial leakage test | $N_z \ge 6$ and $\Delta z \le 1.3$ µm | skipped, reported as not done |
| empty-plane background | ≥ 2 planes outside the slab | next estimator |
| rings, body mask, junction split | any $N_z$ | – |

In-plane: if an erosion would leave fewer than 3 pixels across the median
nucleus, the next shallower erosion is used and the substitution is logged.

Evidence behind the thresholds: SMAD2/3 N:C EC50 0.124 / 0.123 / 0.134 at 1, 2
and 4 µm steps (smad1h; masks held at 2–3 planes per nucleus); the b-catenin
leakage plateau needed `corezt` at 1 µm steps (wnt_bcat_lm).

## 8. Intensity spaces

| Space | Definition | Notes |
|:--|:--|:--|
| `raw` | compartment value as measured | v2 meaning kept (`whole` median) |
| `dapi_norm` | `raw` marker / `raw` DAPI | **v2 legacy**, unsubtracted; kept only for `legacy_v2` |
| `bgsub` | value − ($o + h$) | **new default** |
| `above_neg` | `bgsub` − $t$ | needs a negative for that marker; negatives kept, never clipped |
| `dapi_cell` | `bgsub`$_M$ / `bgsub`$_D$ × plate median `bgsub`$_D$ | per-cell correction, in a.u. |
| `dapi_field` | `bgsub`$_M$ × plate median $\tilde D$ / field median $\tilde D_f$ | field-level correction |
| `nc` | (core − floor) / (`ringbody` − floor) | shuttling class only |

Ratios (N:C) and secreted / membrane readouts are never divided by DAPI.

### 8.1 The audit rule for DAPI correction

Write $M_i = k_i m_i$, $D_i = k_i d_i$ with $k_i$ a factor shared by both
channels. Among cells of the same true level,

$$\mathrm{Var}(\ln M - \ln D) < \mathrm{Var}(\ln M) \iff \beta = \frac{\mathrm{Cov}(\ln M, \ln D)}{\mathrm{Var}(\ln D)} > \frac{1}{2}.$$

Division helps only when more than half of the DAPI variation is shared with the
marker. The audit computes, on `bgsub` values:

- $\beta_w$: pooled within-field slope, in two reference populations where the
  true level is roughly constant (the negative control, and the condition with
  the lowest cell-to-cell CV among positives, e.g. a saturating dose);
- $\beta_f$: slope of field medians, after removing each condition's mean;
- a permutation test of field-median DAPI on condition.

Decision: `dapi_cell` if $\beta_w > 0.5$ in both populations; otherwise
`dapi_field` if $\beta_f > 0.5$ and field DAPI does **not** depend on condition
($p \ge 0.05$); otherwise `bgsub`. Worked example, E3: $\beta_w = 0.22$ →
no per-cell division; $\beta_f = 0.43$ / $0.77$ → field correction borderline
for differentiation 1 and justified for differentiation 2, which is what the
three-space comparison found.

Mitotic / apoptotic and truncated nuclei are excluded from the slopes, and
measurement noise in DAPI biases $\beta$ toward 0, so the rule errs toward not
dividing.

### 8.2 Other audited choices

| Choice | Diagnostic | Rule |
|:--|:--|:--|
| core erosion depth | per-condition median of `core_e` / `core_mid` as $e$ grows | smallest $e$ after which the next step changes the value by < 3 % |
| ring inner edge | ring mean as a function of inner distance | end of the blur shoulder (default 1.3 µm) |
| ring outer edge | with a `membrane` channel: whole-cell Cellpose on it + DAPI, IoU and ring/cytoplasm sweep (the E3 N-CAD calibration) | IoU maximum; else the 3.9 µm default |
| body channel | body-vs-free contrast, ridge fraction | highest contrast, ridge fraction < 0.1 |
| membranous channel | ridge fraction of body voxels, ridge / off-ridge ratio | > 0.1 and > 1.5 |
| spots | Section 5.3 | Section 5.3 |

## 9. 2-D data

A maximum projection is nonlinear. Its background is about
$b + \sigma\,E[\max_N]$, which grows with the number of planes, and a dim cell
under a bright one reads the bright one. Every additive argument above assumes
linearity. Hence:

- `measurement.projection: auto` (default): when z-stacks exist, **measure on
  the mean projection over the tissue slab** and segment on the projection that
  segments best (`segmentation.projection`, default MIP). The mean is linear,
  so $o$, $h$ and $t$ subtract exactly and ratios keep their meaning as column
  averages.
- When only MIPs exist (`projection: mip`), every background is estimated
  **in the same MIP** (cell-free MIP pixels, negative cells); no stack-derived
  constant is ever applied to a MIP.
- Not defined in 2-D: `corezt`, `cap`, the axial leakage test, the measured
  stacked fraction (replaced by the DAPI × area proxy).
- Gates, backgrounds and audit decisions are keyed by projection, and 2-D and
  3-D results are never pooled or drawn on shared axes.

## 10. The decision log and freezing

The `measurement_audit` step writes `analysis/measurement_decisions.json`: one
entry per decision (plate × stain set × projection × marker), with the
diagnostic values, the rule applied, the result, and the alternatives' effect on
the headline numbers. On the first run the decisions are **applied** and copied
into the experiment's `config.yaml` under `measurement.frozen` (comment-preserving
save, as the GUI does). On later runs a frozen value is used as is; the audit
still runs and warns when its fresh answer differs. Any explicit value you write
in `measurement:` wins over both.

Every report gets a section *Measurement decisions and their consequences*: the
decision table, the audit figures, and per marker a sensitivity table of the
headline numbers (field medians per condition, main contrast, EC50s) under each
alternative compartment, background and space. A conclusion that changes sign
or significance under a listed alternative is flagged in the summary.

## 11. Configuration

Settings that act on images live in the per-image block `defaults.measurement`
(implemented, Phase 1; every key is in `templates/config.yaml` with its
explanation and is shown in the GUI under *Analysis settings → Images &
segmentation → measurement*):

```yaml
defaults:
  measurement:
    enabled: true
    projection: auto               # 2-D runs on z-stacks: auto = slab mean | mip
    flatfield: qc                  # qc | apply | none
    flatfield_map: null            # scope-level map (.npz ch<c> or (C,Y,X) .tif); needed for apply
    compartments:
      core_erosions_um: [0.65, 1.3, 2.0]
      ring_inner_um: 1.3
      ring_outer_um: 3.9
      territory_max_um: 10.0
      corezt_min_planes: 5
      cap_planes: 2
    body_channels: auto            # auto = every marker channel | [indices] | []
    body_k: 3.0
    background:
      dark_frame: null
      free_distance_um: 15.0
      min_free_px: 2000
      min_free_region_um2: 200.0
      regime_near_um: 10.0
      regime_sparse_min: 0.15
      regime_confluent_max: 0.02
    artifacts:
      spot_radius_um: 2.6
      spot_k_min: 5.0              # candidate threshold; the removal threshold is set in Phase 2
      spot_max_um3: 60.0
```

Settings that decide how markers are read live in `downstream.measurement`
(planned, Phases 2–3):

```yaml
downstream:
  measurement:
    preset: v3                     # v3 | legacy_v2 (reproduces 2.0.1 / 1.0.1 exactly)
    flatfield_vignetting_min: 0.85 # corner/center below this → audit recommends apply
    negative_match: plate          # plate | row | stain_set   (which negatives define t)
    blank_margin: 50
    spot_negative_rate: 0.001
    spot_default_k: 8
    debris_max_fraction: 0.05
    audit:
      enabled: true
      dapi_slope_threshold: 0.5
      plateau_tolerance: 0.03
      covariates: false
    markers: {}                    # e.g. {PITX2: {space: bgsub, compartment: core1.3}, cNODAL: {class: secreted, spots: keep}}
    frozen: {}                     # written by the first run; edit or delete an entry to re-decide it
```

Plate-map additions (all optional, Phase 2): `secondary_only: true`,
`unstained: true`, and `membrane_stain` as a marker class. Existing `class`,
`control_for` and `positive_for` define the negative populations for $t$ and for
gates, as they already do for gates in v2.

## 12. Outputs

**Per image (Phase 1, implemented)**, next to the masks:

| File | Content |
|:--|:--|
| `measurement_cells.parquet` | one row per nucleus: geometry, then `<comp>__n`, `<comp>__ch<c>__mean`, `<comp>__ch<c>__nsat`, `<comp>__ch<c>__mean_ff` (flat field applied only), `whole__ch<c>__median`, `floor__ch<c>` |
| `measurement_spots.parquet` | spot candidates: channel, id, peak position, voxels, peak score, peak value, owning nucleus |
| `measurement_spot_contrib.parquet` | voxels and intensity sum of each spot inside each (compartment, nucleus) |
| `measurement.json` | settings and hash, projection, pixel sizes, slab, empty planes, regime, offset and per-plane floor per channel with estimator, body-mask thresholds, spot statistics, debris, capabilities, warnings |

Wide rather than long: one row per nucleus keeps a 3-D field (≈ 3,000 nuclei ×
about 20 compartments × 4 channels) at a few MB, and assembling a plate is a
concatenation.

**Per plate (Phases 2–3, planned)**:

| File | Content |
|:--|:--|
| `analysis/tables/background.csv` | offsets and floors of every image, plate-wide |
| `analysis/measurement_decisions.json` | Section 10 |
| `analysis/tables/sensitivity_<marker>.csv` | headline numbers under each alternative |
| `analysis/figures/measurement/` | leakage plateau, DAPI audit, spot test, regime map, flat field, ring calibration |
| `intensities.parquet` | columns `<marker>__<readout>__<space>` (e.g. `PITX2__core1.3__bgsub`); legacy `raw` / `dapi_norm` kept |

## 13. Acceptance: the regression suite

The overhaul is accepted when each plate below, run through the new pipeline
**without add-on code**, recovers its published numbers within the stated
tolerance, or the decision log explains the difference.

| Plate | Number | Target |
|:--|:--|:--|
| 20261027 (E3) 3-D | PITX2 amount EC50, raw / field-DAPI | 0.12–0.13 ng/mL |
| 20261027 (E3) 3-D | audit DAPI decision | `bgsub` or `dapi_field`, never `dapi_cell` ($\beta_w$ 0.22) |
| smad1h_cnodal | SMAD2/3 N:C EC50, scaling A | 0.124 ± 0.01 |
| 20261116 AW65 | b-catenin erosion plateau | `core_1.3` / `corezt`; rim / core ≥ 1.2 |
| 20261116 AW65 | background regime | confluent; offset, cell-free rejected |
| juxta_lr_receivers | genotype order of receiver PITX2 / NODAL ranges | unchanged |
| 20261105 micropatterns | induced rim / near ratio, Act 10 | 1.83 ± 0.1 (E6 of the same row as negative) |
| 20261105 micropatterns | spot decision for cNODAL | keep (granule fraction rises at the rim) |
| every plate | `legacy_v2` preset | bit-identical to 2.0.1 / 1.0.1 outputs |
