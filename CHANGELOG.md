# Changelog

All notable changes to micropattern_pipeline. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the version
numbers follow [semantic versioning](https://semver.org) (see CONTRIBUTING.md).
Each entry says when a change alters numbers in existing results.

## [Unreleased]

## [2.0.1] - 2026-12-02

A colony-step bug fix and the flat-field fixes shared with analysis_pipeline_v2
3.0.1. Nothing changes for a run that leaves `measurement.flatfield` at its
default (`qc`) or sets `none`.

### Fixed
- **The colony step skipped every image that carried a v3 measurement.** The
  shortcut that belongs to the signaling step (whose per-nucleus readouts v3
  replaces) had been pasted into `step_colony`, so a freshly extracted v3
  experiment got no colony geometry and `assemble` failed with "no cells
  collected". Colony geometry is not part of measurement v3: only this step
  computes the colony center and radius, `in_colony` and `dist_edge_um`. The
  shortcut now sits in `step_signaling`, where it was meant to be, and
  `tests/test_micropattern.py` covers the case. Workaround no longer needed:
  running `--steps colony` once under `preset: legacy_v2`.

### Fixed (alters numbers, only with `flatfield: apply`)
- **The corrected values are now the ones used**, with a corrected floor
  (`floor_ff__ch<c>`), spot detection and spot contributions on the corrected
  image, and corrected distance profiles. The uncorrected values stay beside
  them (`m_<comp>_unc`, `floor_unc`, `v3_unc`, `flatfield_applied`, and a
  `flat field off, bgsub <comp>` row in each `sensitivity_<marker>.csv`).
  Spatial readouts are the reason this matters here: on stitched 2 x 2 colonies
  the seam sits at the colony center, so an uncorrected image invents a rim.
  The flat-field QC grid is still estimated on the uncorrected image, and the
  rule that the map must never come from colony pixels is unchanged.
- **`flatfield_map` and `background.dark_frame` resolve against the config's
  folder** instead of the process's working directory; a map that cannot be
  found warns instead of silently measuring uncorrected values as corrected.
- Re-measuring is scoped to plates that use `apply`.

## [2.0.0] - 2026-11-30

**Major release: how each marker's number is defined has changed.** Results of
an existing config change unless it sets `downstream.measurement.preset:
legacy_v2`, which reproduces 1.0.1 exactly (checked table by table on real
plates, `docs/MEASUREMENT.md` Section 13). The reasons, the rules and the
evidence are in `docs/MEASUREMENT.md`.

### Changed (alters numbers)
- **Default readout is background-subtracted, audited per marker.** The new
  `measurement` step (after `assemble`) decides for each marker and projection:
  the stain class (nuclear, shuttling, nuclear pool, secreted, membrane), the
  compartment (the erosion depth where the value plateaus; `corezt` for
  β-catenin; the cytoplasmic ring for secreted ligands), whether bright spots are
  removed (only when their density does not follow the condition), and whether
  dividing by the nuclear stain helps (only when more than half of the DAPI
  variation is shared with the marker, β > ½). Gates, fractions, profiles and
  tests then use the audited value. `default_space` applies only under
  `legacy_v2`; a `space:` written for a marker in `downstream.markers` still wins.
- Nuclei touching the image border, and nuclei with more than 1 % of their
  compartment voxels at the detector ceiling, get no v3 value
  (`exclude_border`, `saturation_max_fraction`).
- Signaling markers (SMADs, β-catenin): `nuc_bgsub` / `nc_ratio` now come from the
  v3 measurement (per-plane floor, compartment means, own-channel cell bodies);
  the v2 values are kept as `nuc_bgsub_v2` / `nc_ratio_v2`, and the per-image
  `signaling` step skips images that carry a v3 measurement.

### Fixed
- `aggregate` crashed when the plate map's condition column was itself named
  `condition` (the key was grouped twice).

### Added
- Per-image measurement (Phase 1, in `extract`; schema 2): every compartment of
  every channel, offset and per-plane floor with their estimators, field regime,
  cell-body masks, spot candidates, distance profiles, flat-field QC grids,
  optional junction / cytosol split (`junction_channels`).
- Plate audit outputs: `measurement_decisions.json`, `tables/measurement_audit.csv`,
  `background.csv`, `measurement_regimes.csv`, `tissue_floor.csv`,
  `sensitivity_summary.csv` and `sensitivity_<marker>.csv` (headline numbers under
  every alternative definition, flagged when a conclusion changes),
  `flatfield_qc.csv` with `flatfield_map_<projection>.npz` (usable as
  `measurement.flatfield_map`), `cross_channel.csv`, `covariate_slopes.csv`,
  `ring_edges.csv`, `blank_fields.csv`, `figures/measurement/`.
- Plate-level checks that came out of the regression on real plates: a mixed
  field whose cell-free floor is out of line with the plate's reference fields
  (empty planes, sparse fields) gets the plate haze (`floor_corrections.csv`;
  AW65); debris drops a field only if it is an outlier within its own condition;
  the sensitivity order flag is calibrated on the primary's split-half noise.
- Report section *Measurement decisions and their consequences*, first in
  `report.html`.
- Decisions frozen in `measurement_frozen.yaml` beside `config.yaml` after the
  first run; reused on reruns, with a warning when a fresh audit disagrees.
- Plate-map keys `secondary_only: true` and `unstained: true` (optional sources of
  the tissue floor).
- Micropatterns: the tissue floor *t* is taken from the negative colonies of the same plate row (`negative_match: row`, template default) and per 25 µm of distance from the colony edge; the flat-field QC uses the cell-free surface only; `body_channel` lets one stain (SMAD2) define the cytoplasm of every marker.
- GUI: *How markers are read* (audited v3 / as in v1.0.1), a stain-class column
  and the v3 spaces in the marker table, the frozen decisions, and the audit
  settings under *Images & segmentation*.
- Tests: the audit rules on constructed data with known answers; end to end in
  both presets.

### Added earlier in this cycle
- **Measurement v3, Phase 1** (`docs/MEASUREMENT.md`). The `extract` step now also
  measures every nucleus in every compartment of every channel (whole, rim, eroded
  cores, corezt, ring, territory, cell-body-restricted ring and territory, cap),
  records per-nucleus geometry (volume, planes, stacked fraction, height,
  neighbors, border), estimates the camera offset and the per-plane floor with the
  estimator used (dark frame, empty planes, cell-free pixels), classifies the field
  regime (sparse / mixed / confluent), and detects bright-spot candidates with
  their contribution to every compartment so spot-free values can be computed for
  any threshold. 2-D runs on z-stacks measure on the mean over the tissue slab.
  Optional flat-field correction from a scope-level map (`flatfield: apply`).
  New outputs per image: `measurement_cells.parquet`, `measurement_spots.parquet`,
  `measurement_spot_contrib.parquet`, `measurement.json`; own checkpoint
  (`.measured`) and settings hash. New config block `defaults.measurement`, shown
  in the GUI (Analysis settings → Images & segmentation → measurement).
  **No existing output changes**: `per_nuclei_intensities.joblib` is identical.
- `docs/MEASUREMENT.md`: design draft of the measurement model for the next major
  release (background terms and estimators, order of operations, compartments,
  stain classes, the DAPI-correction audit rule, sampling-dependent capabilities,
  2-D projections, artifact and spot rules, decision log, proposed configuration
  and regression targets). Documentation only; no behavior changes.

## [1.0.1] - 2026-11-12

### Fixed
- Power tables were optimistic for small designs: the minimum detectable
  difference is a t-test calculation, but the comparisons are permutation tests,
  which with E vs E replicates cannot go below p = 2 / C(2E, E) (0.1 for 3 vs 3).
  `effects_power.csv` now carries `smallest_possible_p` and
  `permutation_can_reach_alpha`; the power for a target effect is 0 where alpha
  cannot be reached, and the power figure draws those points hollow.
  **Rerun `effects`** to update existing power tables; no other numbers change.
- `docs/STATISTICAL_METHODS.md` said the size filter drops merged nuclei. It only
  removes masks that are too small; merges stay and must be checked on the overlays.

## [1.0.0] - 2026-11-12

First version under version control. It collects the work of 2026-10 and
2026-11; earlier history is in `docs/SESSION_NOTES_2026-10.md`.

### Pipeline
- Per-image steps `load`, `segment` (Cellpose-SAM, 2-D or 3-D), `extract`, each
  checkpointed; new masks make the extracted intensities and colonies stale.
- Downstream steps `colony`, `assemble`, `qc`, `thresholds`, `profiles`,
  `aggregate`, `compare`, `boundary`, `effects`, `signaling`, `report`, with
  config-aware checkpoints.
- Colony detection with edge-referenced distances, profiles on a shared µm grid
  and a normalized grid, one shared intensity scale, colony QC flags.
- Replicates at colony, well or experiment level; functional permutation tests
  (exact when the design is small) with Benjamini-Hochberg q-values.
- Boundary positions and widths with per-colony SE, facing-pair crossings,
  double-positive fractions, border roughness, angular registration.
- Variance components, dose trends and power (`effects`).
- Signaling readouts (nuclear and N:C) with local background.
- Nuclear density per bin, normalization captions, histone guard, saturated
  nucleus filter.

### Options added 2026-11
- `exclude_markers` leaves markers out by name within a channel (GUI
  "analyze" column); DAPI is always excluded.
- `downstream.skip_steps` switches optional analyses off; their earlier outputs
  move to `_skipped/`.
- `results_dir: auto` names the results folder `analysis_2d` or `analysis_3d`
  from the segmentation found; `--seg-mode` chooses when both exist.
- The GUI saves into `config.yaml` and `plate_map.yaml` keeping comments, and
  asks before overwriting.
- `hpc/run.sh`: one-command HPC submission; the segmentation job submits the
  downstream job; `MP_<NAME>` one-off overrides.
- Plain-language statistics primer in `docs/STATISTICAL_METHODS.md`.

### Version tracking
- `VERSION` file; `python main.py --version`; every run logs the version and git
  commit; downstream writes `pipeline_version.json` and shows the version in the
  report header.

### Fixed
- Report navigation links were printed as literal HTML.
- Signaling background in fields with no cell-free pixels took its noise from
  the whole image, so cytoplasm rings were rejected and N:C came out missing.
  **Rerun `signaling`** for experiments whose fields are confluent.
