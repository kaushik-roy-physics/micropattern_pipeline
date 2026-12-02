# Measurement model (analysis_pipeline_v2 3.0 / micropattern_pipeline 2.0)

> **Status (2026-11-30).** Implemented in analysis_pipeline_v2 3.0.0 and
> micropattern_pipeline 2.0.0. The sparse / confluent cut-offs (Section 5.2) were
> checked on four real plates (Section 13).
>
> | Phase | Content | Where |
> |:--|:--|:--|
> | 1 | per-image measurement: compartments, geometry, offset and floor, regime, body masks, spot candidates, slab-mean projection, optional flat field, distance profiles, flat-field QC grid (Sections 3, 4, 5.1–5.2, 7, 9) | `image_processing/measurement.py`, inside `extract` |
> | 2 | plate-level audit: stain class, erosion plateau, tissue floor from negatives, spot rule, nuclear-stain rule, flat-field QC, regimes, backgrounds, cross-channel components, decision log and freezing (Sections 4, 5, 8, 10) | `downstream/measurement.py`, the `measurement` step |
> | 3 | resolution into space columns, sensitivity tables, report section, `legacy_v2` preset (Sections 6, 8, 10, 12) | same |
> | 4 | ring edges from distance profiles (ring calibration with a membrane stain), junction / cytosol split, covariate slopes, spots per cell (Sections 3, 8.2, 8.3) | both |
> | 5 | this document, the tutorial and reference pages, GUIs, regression suite (Section 13) | docs, `gui/` |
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
slab. The extract step builds one mask per marker channel (`body_channels: auto`),
giving `ringbody<c>` and `territorybody<c>` for each, so that the choice of mask
never requires re-reading an image. At assembly each marker's `ringbody` is the
ring inside **its own** body mask (a SMAD stain fills its own cell), unless
`downstream.measurement.body_channel` names another marker, whose mask is then used
for every marker (on the 20261105 micropatterns, SMAD2 defines the cytoplasm of
the NODAL readout, as in the hand analysis). In confluent tissue the mask keeps
essentially the whole ring, which is the correct answer there.

**Junction mask.** Sato ridge filter at scales 1 and 2 px on the membranous
channel, plane by plane, then one Otsu threshold over the ring-in-body voxels of
the whole stack. Computed for the channels listed in
`measurement.junction_channels` (for example `[1]` for b-catenin or N-CAD): the
panel is not known at extract time, so this is a declared choice, not an inferred
one. The ridge fraction and the ridge / off-ridge ratio are written per field;
a ridge fraction above 0.1 with a ratio above 1.5 is what a membranous stain
looks like.

## 4. Background estimators

Each term has a preferred estimator and fallbacks, tried in order. The
estimator actually used is written per image × channel (offset) and per plane
(floor) to `measurement.json`; Phase 2 collects them plate-wide into
`tables/background.csv`.

**Floor per nucleus.** The floor can differ between planes, and a nucleus spans
several. `measurement_cells.parquet` therefore carries `floor__ch<c>`, the
per-plane floor averaged over the nucleus's own voxels. A background-subtracted
value is `<comp>__ch<c>__mean − floor__ch<c>` (with a flat field applied, `<comp>__ch<c>__mean_ff − floor_ff__ch<c>`; Section 5.4). Worked example: a nucleus in planes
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

**Plate-level check of mixed fields.** The regime is decided per field, and a
*mixed* field (2 to 15 % free area) can still have tissue where its masks have
none. The `measurement` step therefore compares every mixed field's cell-free floor
with the plate's reference fields of the same projection and channel: fields whose
floor cannot be inside tissue (empty planes, or cell-free pixels of a sparse
field). A mixed field whose haze (floor − offset) exceeds the reference haze by more
than 5 robust SD of the reference fields and by more than 25 % of the haze is given
its own offset plus the reference haze; every replacement is listed in
`floor_corrections.csv`. On the regression plates (Section 13) this changed nothing
on E3, SMAD2/3 or the micropatterns, where mixed fields agree with the reference
(E3: 532 against 539 to 550 from empty planes; SMAD2/3: 631 against 626 from sparse
fields), and it corrected the AW65 lateral mesoderm, where mixed fields read 848
against 590 in sparse fields: b-catenin fills the cytoplasm there, and the stacks
were trimmed to the tissue, so no empty plane exists.

### Tissue floor $t$, per marker

Only a cell that is negative by definition sees it. The pipeline takes it from
the plate map, using the keys that already define gates:

| Source | Plate-map key | Example |
|:--|:--|:--|
| per-marker negative control | `control_for: [PITX2]` or the blanket `class:` control | hPSC for PITX2, A-8301 for cNODAL / LEFTY, a KO genotype, E6 colonies |
| secondary-only well (optional) | `secondary_only: true` | measures nonspecific antibody binding for every marker of that stain set |
| unstained well (optional) | `unstained: true` | measures autofluorescence alone |

$t$ is the median of the marker's compartment value (after $o+h$ subtraction) in
those cells: one number per marker × projection × stain set × plate
(`negative_match: plate`, the default), × plate row (`row`), or pooled over
plates (`stain_set`). A key needs at least 20 negative cells; with fewer, the
value pooled over plates and stain sets of that projection is used and the table
says so. For spatial assays (cells carry a distance from the colony edge) $t$ is
taken per bin of `distance_bin_um` (25 µm) wherever a bin holds at least 50
negative cells: the E6 rim of a micropattern is not its center. Sources are tried
in order: the marker's own negative control, then `secondary_only` wells, then
`unstained` wells. $t$ defines the `above_neg` space (Section 8). When no
negative exists for a marker, $t$ stays in the value and `tissue_floor.csv` and
the decision table say so.

**Cell-filling nonspecific components.** In negative cells, the audit regresses
each channel's ring value on every other channel's ring value. A correlated
component ($r > 0.3$, $k > 0$; the 640 channel followed SMAD2-568 with
$k \approx 0.085$ on AW65, and SMAD2/3-488 on ESI017) is listed in
`cross_channel.csv`, and the corrected value $M - kC$ appears as one row of the
sensitivity table. It is **never** the primary readout: in a negative cell the
two channels can share a component for reasons (thickness, antibody access) that
also hold in positive cells, or not.

## 5. Artifacts and regimes

### 5.1 Artifact classes

| Class | Detection | Action |
|:--|:--|:--|
| saturated voxels | value ≥ detector ceiling (v2) | nucleus gets no v3 value for that channel when > 1 % (`saturation_max_fraction`) of its nucleus (nuclear compartments) or ring (ring compartments) voxels clip |
| blank channel | field median of the whole-nucleus mean within `blank_margin` (50 a.u.) of the floor | **flagged** in `blank_fields.csv`, not excluded: a field of a true negative looks exactly the same, and dropping it would bias every comparison against the negative. The table says whether the field is a declared negative |
| flooded MIP | nuclear signal / background < 1.05 (v2) | field flagged |
| small bright spots | white top-hat (radius `spot_radius_um`), value > $k$ robust SD above the tissue median, volume ≤ `spot_max_um3` | **conditional removal**, Section 5.3 |
| debris, fibers, bubbles | connected bright top-hat objects > `spot_max_um3` | field × marker left out only if debris covers > `debris_max_fraction` of tissue **and** the field is an outlier (robust z > 3.5) among fields of its own condition. A fixed cut alone would be condition-dependent: a bright nuclear stain forms large top-hat objects (SMAD2/3 at 1 ng/mL Activin: 11 % of tissue against 5 % in the negative, Section 13), and the cut would drop the top dose |
| illumination | flat field, Section 5.4 | QC map always; correction only when Section 5.4 says so |
| mitotic / apoptotic nuclei | DAPI per voxel > 3 robust SD above the field and volume < field median / 2 | excluded from the DAPI audit and from `dapi_cell`; flagged elsewhere |
| truncated nuclei | mask touches the image border | no v3 value (`exclude_border: true`); the legacy columns keep them, as v2 did |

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

How it is computed. The extract step stores every candidate above
`spot_k_min` (5 robust SD of the tissue top-hat) with its peak score and its voxel
count and intensity sum inside every (compartment, nucleus). A threshold $k$
then selects the candidates whose **peak** clears it, each with its full extent
at `spot_k_min`, so the flagged fraction at $k$ is
$\sum_{\text{peak} \ge k} n_\text{vox} / N_\text{tissue vox}$ over the negative
fields (tissue = nuclei plus territories). The grid is 5 to 60 in steps of 0.5.
Density per field is the number of such spots owned by a nucleus (the spot's peak
lies in its nucleus or territory) per nucleus; the test is a permutation test of
the between-condition variance of field densities. Removal is exact: a
compartment mean $\bar x$ over $n$ voxels with spots of $n_s$ voxels summing to
$S$ becomes $(n\bar x - S)/(n - n_s)$, which equals the mean recomputed from the
pixels with the spots cut out. `spots: keep | remove` per marker overrides the
rule.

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

**How the plate estimate is made.** The extract step writes a 32 × 32 grid per
field and channel (`measurement_ffqc.npz`): the block means of the floor-subtracted
slab projection divided by their median (`all`), and the block medians of the
cell-free surface divided by theirs (`free`). The `measurement` step takes the
per-block median over all fields of a projection, fits a 4th-order 2-D polynomial,
and reports corner / center, CV, the split-half correlation (even vs odd fields),
the mean $F$ at the cell positions of each field tested against condition, and
the CV of $F$ at cell positions (the added log spread). Micropattern runs (cells
carry `in_colony`) use the `free` grids only. It writes `flatfield_estimate.npz`
(fit and raw median per projection) and `flatfield_map_<projection>.npz`, with
`ch<c>` keys, which can be passed directly as `measurement.flatfield_map`.

**Modes.** `flatfield: qc` (default) estimates and maps $F$, reports its range,
CV, corner/center ratio, split-half agreement, the condition test (ii) and the
predicted added spread, and applies nothing. `apply` corrects before measurement,
$I \leftarrow o + (I - o)/F$; the audit *recommends* it, but never switches it
on by itself, when a position-dependent readout is configured or (ii) or (iii)
fails. `none` skips it. A path uses a supplied map.

**What `apply` corrects, and what it leaves alone (3.0.1 / 2.0.1).** The offset
$o$ is a property of the camera, not of the illumination, so it is held fixed and
only the part above it is divided by $F$. Four things follow from the correction
and all four now happen together, because a half-corrected image is worse than an
uncorrected one:

1. **Compartment means.** Written as `<comp>__ch<c>__mean_ff` beside the
   uncorrected `<comp>__ch<c>__mean`.
2. **The floor.** The optical and tissue haze $h$ is shaped by the illumination
   exactly as the signal is, so the floor is estimated a second time on the
   corrected image and written as `floor_ff__ch<c>`. Subtracting an uncorrected
   floor from a corrected mean leaves a position-dependent residue of order
   $h\,(1/F - 1)$, which is a few percent of the floor at the corners.
3. **Spot candidates.** The spot score is a local contrast in units of the
   channel's noise, so on an uncorrected image a dim corner yields fewer spots
   than an equally spotty center. Counting puncta on the uncorrected image
   manufactures a radial gradient in spot density. With `apply`, spots are
   detected and their contributions measured on the corrected image.
4. **Distance profiles.** These are position-dependent by construction and use
   the corrected image. The flat-field QC grid never does: it exists to estimate
   the illumination, which a correction would erase.

**What downstream reads.** The audit takes the corrected pair (corrected mean
minus corrected floor) as the primary value of every marker, and keeps the
uncorrected pair beside it: `m_<comp>_unc` and `floor_unc` in
`intensities.parquet`, the primary value recomputed without the correction as
`v3_unc`, a `flatfield_applied` flag per cell and per field, and one extra row,
`flat field off, bgsub <comp>`, in `sensitivity_<marker>.csv`. That row is the
"uncorrected alongside" half of the decision below: it shows what the gate, the
positive fraction and the contrast would have been without the correction, so a
reader can see how much of a headline the flat field is carrying. `v3_unc` is a
diagnostic column: it can never be selected as a `space`, so a correction can
never be switched off silently.

Nothing changes for `qc` or `none`: the hash that decides whether an image needs
re-measuring carries the flat-field revision only when the mode is `apply`, so
plates that do not correct are never re-measured by this change.

**Relative paths.** `flatfield_map` and `background.dark_frame` are resolved
against the folder the config was loaded from, like every other path in the
config. Before 3.0.1 they were resolved against the working directory of the
process, which on a cluster is wherever the job started, so a relative path
silently found nothing and the run continued uncorrected. A map that cannot be
found is now a warning in `measurement.json` and in the log, and the image is
measured without a correction rather than pretending to be corrected.

## 6. Stain classes and readouts

Every marker belongs to one class. The class picks the primary readout and the
compartments it uses. The class is taken, in order, from
`downstream.measurement.markers.<m>.class`, a frozen decision, the signaling
catalog (`nc` readout → `shuttling`, `nuclear` readout → `nuclear_pool`), the class
catalog in `downstream/measurement.py` (same spelling guardrails: NODAL, cNODAL,
LEFTY, LEFTY1/2, cLEFTY1/2, CER1, … → `secreted`; N-CAD, CDH2, E-CAD, ZO-1, … →
`membrane`), and finally from the data: in the brightest decile of cells by core,
a ring value above the core value (both floor-subtracted) means `secreted`,
otherwise `nuclear`. A data-derived class is written into the decision table with
the ratio that decided it.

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

**How the spaces reach the analysis.** The `measurement` step writes the spaces of
each marker's primary compartment as columns of `intensities.parquet` (`bgsub`,
`above_neg`, `dapi_field`, `dapi_cell`, `nc`, and `v3`, the audited value of each
row) and writes `measurement_resolved.json`. `Data.space_for` reads that file:
every later step (gates, aggregation, figures, tests) reads the chosen column and
needs no knowledge of v3. For signaling markers the v3 values refill `nuc_bgsub`
and `nc_ratio` (the v2 values move to `nuc_bgsub_v2`, `nc_ratio_v2`), so the
signaling reference and its units are unchanged, and the per-image `signaling`
step skips images that carry a v3 measurement. A space named for a marker in
`downstream.markers.<m>.space` wins over the audit, as before.

### 8.1 The audit rule for DAPI correction

Write $M_i = k_i m_i$, $D_i = k_i d_i$ with $k_i$ a factor shared by both
channels. Among cells of the same true level,

$$\mathrm{Var}(\ln M - \ln D) < \mathrm{Var}(\ln M) \iff \beta = \frac{\mathrm{Cov}(\ln M, \ln D)}{\mathrm{Var}(\ln D)} > \frac{1}{2}.$$

Division helps only when more than half of the DAPI variation is shared with the
marker. The audit computes, on `bgsub` values:

- $\beta_w$: pooled within-field slope, in two reference populations where the
  true level is roughly constant: the negative control, and, among conditions
  with at least `min_cells` cells of which ≥ 90 % are above the floor, the one with
  the lowest robust SD of $\ln M$ (in practice a saturating dose). Only cells
  with $M > 0$ and $D > 0$ enter the logarithms;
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
| ring inner edge | field distance profile of the marker (mean in 1-px bands from the nuclear edge, floor-subtracted, median over fields) | first distance outside the edge where the profile's slope has fallen below 10 % of its slope at the edge (`ring_edges.csv`); reported against the configured 1.3 µm |
| ring outer edge | with a `membrane` channel: the peak of its distance profile outside the nucleus, which is where the membranes between neighbors sit | reported as `peak_outside_um`; a recommendation for `ring_outer_um` (changing it re-measures, no re-segmentation) |
| body channel | ring-in-body voxel count vs ring voxel count per marker | own channel unless `body_channel` names one |
| membranous channel | ridge fraction of body voxels, ridge / off-ridge ratio | > 0.1 and > 1.5 (`junction_channels`) |
| spots | Section 5.3 | Section 5.3 |

The ring-edge rules use the field profiles rather than a whole-cell segmentation:
the E3 N-CAD calibration found the cell boundary at the N-CAD ridge, and the ridge
is the peak of the N-CAD profile, which every plate with a membrane stain now
measures for free.

### 8.3 Covariates (diagnostic)

Within a field every cell received the same treatment, so the within-field
regression of a readout on height in the slab, log nuclear volume, the number of
neighbors within 15 µm and the stacked fraction cannot absorb a treatment effect.
The audit fits it (each covariate centered per field, pooled least squares) and
reports the slopes per marker in `covariate_slopes.csv`, both raw and in SD of the
value per SD of the covariate. The adjusted value is a row of the sensitivity
table, never the primary readout: on X8, crowding varied with condition, and a
within-field slope says nothing about whether the between-condition crowding
difference is cause or consequence.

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

The `measurement` step writes `<analysis>/measurement_decisions.json`: one entry
per decision unit (projection × marker), with the diagnostic values, the rule
applied, the result and the source of the result, and `tables/measurement_audit.csv`,
the same as a flat table. On the first run the decisions are **applied** and the
ones that are choices (class, compartment, space, spot policy and threshold) are
frozen in **`measurement_frozen.yaml` beside `config.yaml`**, keyed
`<projection>|<marker>`. On later runs a frozen value is used as is; the audit
still runs and logs a warning when its fresh answer differs. Measurements (the
floor, $t$, the slopes) are never frozen: they are recomputed from the data each
time. Precedence: an explicit value in `downstream.measurement.markers` (or
`downstream.markers.<m>.space`) wins over the frozen file, which wins over the
fresh audit. Edit a value in the file to override it; delete an entry, or the
file, to let the audit decide again.

Why a file beside the config rather than inside it: `config.yaml` is written by
people (and by the GUI, which keeps its comments); a pipeline that rewrote it
after every run would race with the person editing it and could not preserve the
comments it did not write. The frozen file is read by the `measurement` step, shown in the
GUI (*Analysis settings → Markers → Measurement decisions frozen by earlier runs*),
and belongs in version control next to it.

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
    junction_channels: []          # channels split into ringjunc / ringcyto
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
(implemented; every key is in `templates/config.yaml` and in the GUI under
*Analysis settings → Images & segmentation → measurement audit*, with the preset
and the per-marker class on the *Markers* table):

```yaml
downstream:
  measurement:
    preset: v3                     # v3 | legacy_v2 (reads exactly what 2.0.1 / 1.0.1 read)
    negative_match: plate          # plate | row | stain_set (micropattern template: row)
    distance_bin_um: 25.0          # spatial assays: t per distance bin
    spot_negative_rate: 0.001
    spot_default_k: 8.0
    spot_fold_max: 1.5
    debris_max_fraction: 0.05
    saturation_max_fraction: 0.01
    exclude_border: true
    blank_margin: 50
    body_channel: null             # a marker name, e.g. SMAD2
    flatfield_vignetting_min: 0.85
    audit:
      enabled: true
      dapi_slope_threshold: 0.5
      plateau_tolerance: 0.03
      covariates: true
      min_cells: 100
      n_perm: 2000
      alpha: 0.05
      seed: 0
    markers: {}                    # e.g. {PITX2: {space: bgsub, compartment: core1.3}, cNODAL: {class: secreted, spots: keep}}
    frozen: {}                     # normally empty: frozen decisions live in measurement_frozen.yaml
```

`default_space` (`dapi_norm | raw`) now matters only under `legacy_v2`, and for a
marker the audit could not measure (an extraction without v3 files), which falls
back to v2 with a warning.

Plate-map additions (all optional): `secondary_only: true` and `unstained: true`
on a well make it a source of $t$ when a marker has no negative control. Existing
`class`, `control_for` and `positive_for` define the negative populations for $t$
and for gates, as they already did for gates in v2.

## 12. Outputs

**Per image (Phase 1, implemented)**, next to the masks:

| File | Content |
|:--|:--|
| `measurement_cells.parquet` | one row per nucleus: geometry, then `<comp>__n`, `<comp>__ch<c>__mean`, `<comp>__ch<c>__nsat`, `<comp>__ch<c>__mean_ff` and `floor_ff__ch<c>` (flat field applied only), `whole__ch<c>__median`, `floor__ch<c>` |
| `measurement_spots.parquet` | spot candidates: channel, id, peak position, voxels, peak score, peak value, owning nucleus |
| `measurement_spot_contrib.parquet` | voxels and intensity sum of each spot inside each (compartment, nucleus) |
| `measurement.json` | settings and hash, projection, pixel sizes, slab, empty planes, regime, offset and per-plane floor per channel with estimator, body-mask thresholds, spot statistics, debris, capabilities, warnings |

Wide rather than long: one row per nucleus keeps a 3-D field (≈ 3,000 nuclei ×
about 20 compartments × 4 channels) at a few MB, and assembling a plate is a
concatenation.

**Per plate** (in the analysis folder; written by `assemble` and `measurement`):

| File | Content |
|:--|:--|
| `cells.parquet` (added columns) | geometry (`n_planes`, `volume_um3`, `diameter_um`, `stacked_fraction`, `height_um`, `nn_distance_um`, `n_neighbors_15um`, `touches_border`), field `regime` and `free_fraction`, voxel counts `n_<comp>`, nuclear stain `dapi_m_<comp>` and `dapi_floor` |
| `intensities.parquet` (added columns) | `floor`, `m_<comp>` (raw compartment means), marker-specific counts, `sat_nuc`, `sat_ring`, `body_channel`; with a flat field applied also `m_<comp>_unc`, `floor_unc` and `flatfield_applied`; after the audit `bgsub`, `above_neg`, `dapi_field`, `dapi_cell`, `nc`, `v3`, `v3_unc` (flat field applied only), `t_floor`, `spots_per_cell`, `content`, `v3_compartment` |
| `measurement_fields.parquet` | one row per field × channel: offset and floor with their estimators, regime, N_z, capabilities, spot statistics, tissue voxels, debris, ridge fraction, distance profile |
| `measurement_spots.parquet`, `measurement_spot_contrib.parquet` | every spot candidate of the plate, keyed to `cell_uid` |
| `measurement_decisions.json`, `measurement_resolved.json` | Section 10; what `Data.space_for` reads |
| `<experiment>/measurement_frozen.yaml` | Section 10 |
| `tables/measurement_audit.csv` | the decision table: class, compartment, space, spots, k, $t$ source, and where each came from |
| `tables/background.csv`, `measurement_regimes.csv` | offsets, floors and regimes of every field |
| `tables/tissue_floor.csv`, `cross_channel.csv`, `covariate_slopes.csv`, `ring_edges.csv`, `blank_fields.csv`, `flatfield_qc.csv`, `floor_corrections.csv` | the evidence behind each decision |
| `tables/sensitivity_summary.csv`, `sensitivity_<marker>.csv` | headline numbers under each alternative: top and bottom condition, contrast, contrast / IQR, rank correlation with the primary, positive fraction at the negative P99 in that alternative, EC50 per facet when a numeric dose column has ≥ 4 levels, and a flag when the direction reverses, the EC50 moves more than twofold, or the condition order changes by more than the primary readout's own noise: ρ with the primary below both 0.8 and the primary's split-half ρ (even vs odd fields) minus 0.2. A fixed ρ cut fires on noise when conditions include replicates or sit on a plateau |
| `flatfield_estimate.npz`, `flatfield_map_<projection>.npz` | Section 5.4 |
| `figures/measurement/` | regimes, backgrounds, distance profiles, flat field, and per marker the erosion plateau, the nuclear-stain rule, the spot rule and the sensitivity plot |

The report opens with a section *Measurement decisions and their consequences*:
the decision table, a warning when any alternative changes a conclusion, the
sensitivity table and the evidence tables.

## 13. Acceptance: the regression suite

The overhaul was accepted on four plates run end to end through the released code
**without add-on code**, on scratch mirrors (images linked, nothing written to the
experiment folders), on November 30, 2026. Scripts, logs and tables:
`KR/measurement_v3_checks/regression/` (`results/summary.json`).

**The legacy preset is exact.** With `preset: legacy_v2`, the new code and the frozen
releases (2.0.1, 1.0.1) produce identical tables on all four plates: 19 (E3), 13
(AW65), 20 (SMAD2/3) and 33 (micropatterns), every numeric column equal to 1e-9.

| Plate | Number | Target | v3 | Verdict |
|:--|:--|:--|:--|:--|
| 20261027 (E3) 3-D | PITX2 amount EC50 | 0.12–0.13 ng/mL | 0.119 (v2 raw 0.121, field DAPI 0.134) | met |
| 20261027 (E3) 3-D | nuclear-stain decision | `bgsub` or `dapi_field`, never `dapi_cell` | `bgsub`: $\beta_w$ 0.07 / 0.30; $\beta_f$ 0.80 but field DAPI follows the condition (p = 0.0005) | met |
| 20261028 SMAD2/3 1 h | N:C EC50, scaling A | 0.124 ± 0.01 | 0.152 | explained below |
| 20261028 SMAD2/3 1 h | nuclear SMAD2/3 EC50 (free fit) | – | 0.124–0.134 at every core depth | – |
| 20261116 AW65 | b-catenin compartment, rim / core | `corezt`; ≥ 1.2 | `corezt`; 1.50 | met |
| 20261116 AW65 | background regime | confluent; cell-free rejected | 35 confluent, 20 mixed, 5 sparse; 9 mixed-field floors replaced by the plate check | met after the check (below) |
| 20261105 micropatterns | induced rim / near, Act 10 | 1.83 ± 0.1 | 1.68 (measured 1.47); hand CI 1.62–2.07 | inside the hand CI, outside ± 0.1 |
| 20261105 micropatterns | cNODAL spots | keep | keep (density follows condition, p = 0.0005, 2.2-fold) | met |
| juxta_lr_receivers | genotype order | unchanged | not run: the receiver range readouts are add-on code, not a pipeline readout | open |

**SMAD2/3 N:C.** The same scaling-A fit applied to the hand analysis's own per-cell
values gives 0.134, not 0.124 (the published value used a slightly different fit),
so the like-for-like gap is 0.134 → 0.152. Per nucleus, the cores are identical
(ratio 1.000); the v3 floor is 15 % lower (cell-free pixels beyond 15 µm instead of
10 µm, which carry less blur from the cells), and the lower floor admits 16 % more
ring voxels into the cell bodies (ring-in-body mean 8.5 % lower). Each change alone
moves the EC50 to 0.139 and 0.137. Nuclear SMAD2/3 alone is unchanged. The shift is
a definition, recorded here, not an error.

**Micropattern rim.** v3 pools voxels over all colonies of a condition per window
(Σ content / Σ voxels); the hand analysis averaged per colony over 10 µm bins and
45° sectors. Both subtract E6 of the same row at the same distance.

**What the regression changed in the code.** Three rules were revised because a
real plate broke them, each now with a test: (1) debris: a fixed 5 % cut dropped
the top SMAD2/3 doses, whose bright nuclei form large top-hat objects (Section 5.1);
(2) mixed-field floors: AW65 mixed fields read tissue as cell-free (Section 4); (3)
the sensitivity order flag is now calibrated on the primary readout's own
split-half noise (Section 12). The sparse / confluent cut-offs themselves held:
mixed fields agree with the reference fields on E3 and SMAD2/3.

**Observed on every plate:** spot density followed the condition for every marker
except micropattern PITX2, so spots were kept almost everywhere. Brighter stains
produce more top-hat candidates, so this test is conservative; the spot-free value
is always a sensitivity row.
