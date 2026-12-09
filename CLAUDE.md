# ICE-T (Integrated Ice Crystal Embeddings and Thermodynamics) — Claude Code Context

## What this project does

Combines atmospheric aircraft campaign data (15 campaigns) into a single parquet for
thermodynamic analysis — primarily ice supersaturation (Si), water vapor (qv), and
temperature vs altitude. Parsers normalize each campaign's raw format to a standard
column schema; `main.py` runs all parsers and writes `data/out/combined_env_data_L0.parquet`
(the **L0** tier — see "Data tiers" below).

Every cross-instrument merge in every parser is an **exact-second join, never a merge
tolerance**: each instrument's own timestamp is rounded **half-up** to the nearest second
(`parsers/utils.py::round_timestamp_to_second` = `floor(ts + 0.5 s)`; deliberately NOT pandas'
`.dt.round("s")`, which is round-half-to-even and collapses adjacent samples on data stamped at a
fixed .5 s offset — see `docs/decisions/2026-10-09-half-up-timestamp-rounding.md`; the pipeline
floored before 2026-10-09), then combined via `pd.merge(..., on="Timestamp", how="outer")`. A second with no reading from a given instrument is NaN
for that instrument's columns — never a nearest-neighbor value borrowed from a
different second. See `docs/decisions/2026-07-07-exact-second-merge-rewrite.md` and
GitHub issue #12 for why (a prior `merge_asof(tolerance=...)` design was silently
fabricating time resolution the data didn't have).

## Data tiers

| Tier | File | Definition |
|------|------|------------|
| L0 | `data/out/combined_env_data_L0.parquet` | Every whole second where *any* instrument in a campaign reported *anything* (union of all instrument timestamps) |
| L1 | `data/out/combined_env_data_L1.parquet` | One row per CPI particle image, joined to its exact-second L0 env record (`cpi_filename` column identifies the source image; multiple images sharing a second each get their own row with duplicated env data). Also carries `campaign_file_id` and the SSL-model-v3 embeddings `cls_features` (384-d) / `head_features` (64-d) as float32 fixed-size lists (since 2026-12-04; ~5.0 GB) |
| L2 | `data/out/combined_env_data_L2.parquet` | L1 filtered to rows with every core variable present (`Tair_C, P_hPa, Si, qv, Lat, Lon, Alt_m`); same embedding columns (~3.1 GB) |

Built by `scripts/build_data_tiers.py` (L1/L2 derived from L0 + `parsers/cpi_timestamps.py`,
joined per campaign to avoid cross-campaign timestamp collisions; embeddings streamed in from
`data/raw/SSL-Model-v3/cpi3m_campaign_cls_head_features_compressed.parquet`, joined on
(CPI campaign, filename), bit-identical to the archive; `--no-embeddings` gives the old env-only tiers).

**Never bare `pd.read_parquet()` L1/L2** — that loads 3-5 GB of vectors. Use
`scripts/tier_io.py::read_tier(path)` (env columns only by default) or pass `columns=`.
Peak RSS of the build ~6.3 GB; needs ~10 GB free disk. The `_cocpit` files (env + COCPIT features) carry `campaign_file_id` and the same embeddings too, streamed in by `scripts/join_cocpit_features.py` — also use `read_tier()` / `columns=`.

## Key files

| File | Role |
|------|------|
| `main.py` | Top-level pipeline — loads all campaigns, writes the L0 parquet |
| `config.yaml` | Per-campaign settings (h2o_ranking, file paths) |
| `parsers/<campaign>.py` | One parser per campaign; each has `load_*()` + `extract_*_standard()` |
| `parsers/utils.py` | Thermodynamic utilities (`es_ice_hPa`, `es_liq_hPa`, `qv_from_e_P`, `si_from_frost_point`) plus the shared `round_timestamp_to_second` merge-key helper |
| `scripts/qa_checks.py` | 9 QC check functions; writes CSVs to `logs/qaqc/<timestamp>/` |
| `data/out/combined_env_data_L0.parquet` | L0 output (gitignored) |
| `data/out/combined_env_data_L1.parquet` / `_L2.parquet` | L1/L2 outputs (gitignored) — see "Data tiers" |
| `scripts/build_data_tiers.py` | Builds the L1/L2 parquets from L0; writes `logs/build_data_tiers/<timestamp>/tier_summary.csv` |
| `parsers/cpi_timestamps.py` | Canonical loader for `data/raw/cpi_embeddings_timestamps.csv` (CPI particle-image timestamps); normalizes campaign names and known UTC-offset bugs (e.g. MC3E) |
| `scripts/tier_io.py` | `read_tier()` / `EMBEDDING_COLS`: reads L1/L2 without the embedding columns unless `with_embeddings=True` |
| `scripts/validate_tier_embeddings.py` | Validates L1/L2 embeddings against an independent env rebuild and the raw archive (schema, keys, bit-exact checksums); writes `logs/validate_tier_embeddings/<ts>/` |
| `scripts/export_cpi_keys.py` / `scripts/build_cpi_zarr.py` / `scripts/validate_cpi_zarr.py` / `scripts/cpi_images.py` / `slurm/build_cpi_zarr.sbatch` | CPI **image** zarr (v2) store: gray 256x256 uint8 (the SSL-model-v3 training recipe), one row per archive image, keyed by `campaign_file_id`. Plan + HPC runbook: `docs/plans/2026-12-06-cpi-image-zarr-store.md`. Built on the HPC (raw PNGs live there), not by `main.py`; `cpi_images.CpiImageStore` is the reader. Built 2026-12-06 on xcite (`data/cpi_zarr/cpi_gray256_v1.4.0.zarr` in the repo on xcite, 41.4 GB, 0 failures, all L1/L2 keys present) — see `docs/reports/2026-12-06-cpi-image-zarr-build.md` |
| `scripts/diagnose_cpi_fusion.py` | Cross-references CPI image timestamps against the L0 parquet (exact-second match); writes `logs/cpi_fusion/<timestamp>/cpi_fusion_report.txt` |
| `scripts/diagnose_turbulence_coverage.py` | Per-campaign coverage + per-EDR-family histograms for the wind/EDR columns (see "Standard output schema" above); writes `logs/diagnose_turbulence_coverage/<timestamp>/` |
| `scripts/log_paths.py` | Shared helper: every diagnostic script writes to `<logs\|figs>/<script>/<timestamp>/` and refreshes a `latest` symlink — see "Logs & figs layout" below |
| `docs/dataset-changelog.md` | Reverse-chronological log of changes that affect the parquet's rows/columns/coverage (campaigns added, schema changes, coverage-moving bugfixes) |
| `scripts/diagnose_qc3_merge_granularity.py` | Tests whether QC3 stuck-sensor runs (CRYSTAL-FACE-NASA, ESCAPE, ISDAC, MIDCIX) are a merge-granularity artifact vs. a genuine sensor freeze (`docs/decisions/2026-07-06-qc3-stuck-sensor.md`, issue #10) |
| `scripts/analyze_crystal_diversity.py` | CPI-embedding diversity metrics (mean resultant length, mean cosine similarity to centroid) against the current L2 tier — standalone, not part of `main.py`'s pipeline |

## Standard output schema

Every `extract_*_standard()` returns these columns:

```
Timestamp, Tair_C, P_hPa, Si, Si_chilled_mirror, Si_<instrument>, qv, qv_chilled_mirror,
qv_<instrument>, Sw, Lat, Lon, Alt_m, Campaign, source_file
```

Plus, for 14 of 15 campaigns (all except MIDCIX), any subset of:

```
Wind_U_ms, Wind_V_ms, Wind_W_ms, EDR_m23s1
```

These are ungated (not in `build_data_tiers.py`'s `CORE_COLS`) — a campaign
without a given field simply gets NaN there, same as `Si_<instrument>`. Exact
per-campaign provenance is documented inline in `config.yaml`'s
`output.standardized_columns` comments.

**EDR is unified into a single `EDR_m23s1` column** (eps^(1/3) in
ICAO/WMO-standard m^(2/3)·s^-1) across the 8 campaigns that report it
(ATTREX, POSIDON, IPHEX, MC3E, MPACE, OLYMPEX, CRYSTAL-FACE-UND, ARM) — see
`docs/decisions/2026-07-13-edr-unification.md` for the verified per-family
conversions.

A wider attitude/airspeed schema (`Roll_deg`, `Pitch_deg`, `Heading_deg`,
`WindSpeed_ms`/`WindDir_deg`, `AngleOfAttack_deg`/`Sideslip_deg`, `TAS_ms`/
`IAS_ms`, `MachNo`, `DriftAngle_deg`/`TrackAngle_deg`, `REYN_mms`) was added
2026-07-13 then deliberately dropped the same day, keeping only wind
components + unified EDR — see `docs/decisions/2026-07-13-turbulence-schema.md`
(original 3-separate-EDR-columns design, since superseded on the EDR point
but still the reference for why wind/attitude *are* safely unified across
campaigns) and `docs/reports/2026-07-13-turbulence-scope-reduction-diagnostics.md`
(the scope-reduction + EDR-unification rationale, and the authoritative
final column list — supersedes the wider list in
`docs/reports/2026-07-13-turbulence-phase2-3-dataset-report.md`).

## Conventions

- Temperature in **Celsius** (`Tair_C`), pressure in **hPa**, altitude in **meters**
- **Vapor-pressure units**: Murphy & Koop `es_ice()` returns **Pa**; everything else (`es_ice_hPa`,
  `es_liq_hPa`, `e`, `P_hPa`) is hPa. All Si/qv paths use the one Murphy & Koop e_s (no Magnus/Tetens);
  q_v = 1000·ε·e/(P−e) g/kg of dry air. Unit table: `parsers/utils.py` header comment
- All timestamps UTC (`tz_localize("UTC")` or `tz_convert("UTC")`)
- Si = ice supersaturation (dimensionless); Sw = liquid supersaturation; qv in g/kg
- Fill values → NaN before returning from `load_*()`, not after
- **One Si plausibility range for the whole dataset**: `Si`/`Si_<instrument>` outside
  [-1, 2] → NaN (never clamped), negative `qv`/`qv_<instrument>` → NaN. Defined once in
  `parsers/utils.py` (`SI_MIN`, `SI_MAX`, `mask_si_out_of_range`); every parser applies it to
  each per-instrument `Si_*` column *before* the best-instrument `Si` is chosen, and
  `main.py` re-applies it as a backstop. Don't add per-campaign Si bounds.
- Never commit parquet files, plots, or `logs/` — all gitignored

## Campaigns

ARM, AIRS-II, ATTREX, CRYSTAL-FACE-NASA, CRYSTAL-FACE-UND, ESCAPE, IPHEX, ICE-L,
ISDAC, MACPEX, MC3E, MIDCIX, MPACE, OLYMPEX, POSIDON

**OLYMPEX, POSIDON, and ESCAPE have L0 env data only — zero rows at L1/L2.**
`data/raw/cpi_embeddings_timestamps.csv` (the CPI particle-image timestamp
archive) contains only 12 of the 15 campaigns; these three have no CPI raw
imagery in this pipeline's inputs at all (not a join bug — see
`docs/reports/2026-07-08-campaign-breakdown-descriptive-analysis.md` §2).
They're usable for env/thermodynamic-only analysis but contribute nothing to
any L2-based CPI-image/morphology analysis. MPACE similarly contributes zero
L2 rows, for a different reason: it flew no water-vapor instrument, so Si/qv
are NaN for every record (documented in `config.yaml`), which fails L2's
core-variable-complete filter on every row.

## Known issues / active investigations

See `docs/decisions/` for per-investigation records and `docs/dataset-changelog.md`
for the history of dataset-affecting changes (campaigns added, schema changes,
coverage-moving bugfixes). Current dataset (L0): 15 campaigns, 4,572,601 rows (grew substantially
2026-07-07 when merge tolerance was removed repo-wide — see
`docs/decisions/2026-07-07-exact-second-merge-rewrite.md`; dropped from ~5.0M to
4,572,581 on 2026-07-13 when ARM's L0 rows were reduced from native 4 Hz to 1 Hz,
see `docs/dataset-changelog.md`); reproduced exactly (row counts, all 9 QC
checks, CPI fusion %) from current code on 2026-08-28, see
`docs/reports/2026-08-28-dataset-validation.md`; rebuilt 2026-09-21 with the uniform Si bound (row counts and
CPI fusion % unchanged; QC1 6→4, QC2 80,648→80,608 — see `docs/dataset-changelog.md`); rebuilt 2026-10-09 with
half-up timestamp rounding instead of floor (L0 4,572,581→4,572,601, L1 2,997,447→2,997,443, L2 1,828,818→1,828,034;
QC7 unchanged at 2 — see `docs/reports/2026-10-09-half-up-rounding-rebuild.md`). Later the same day every Si path was moved to one
Murphy & Koop e_s basis and ppmv→q_v made exact (values shift, rows/L1/L2 unchanged; QC2 80,662, QC9 1,422, QC5
now 0 flags / 0 campaigns — see `docs/decisions/2026-10-09-si-bound-and-thermo-basis.md`). CPI/env fusion 93.7%
matched overall (57.1% with both Tair_C and Si) — run
`python scripts/diagnose_cpi_fusion.py` for the full per-campaign breakdown. Key
open items:

- **ARM qv NaN**: 63.6% NaN (real data sparsity in dry upper troposphere, not parser bug)
- **CPI/env unmatched images (6.34% of all CPI images, 202,904 of 3,200,351)**: not a
  pipeline bug — a real, physical fact about when the CPI camera was powered on
  relative to when the aircraft's environmental instruments were recording. Dominated
  by ISDAC (105,007 unmatched — 2 dates with a missing raw env file, 2 dates with a
  pre-flight CPI gap) and ARM (65,674 unmatched, 98.9% on one date, 2000-03-13: CPI has
  images at 00:00-01:xx UTC with no corresponding env data that date, env only covers
  18:07-22:29; raw archive confirmed complete — 12 files = campaign's official "12 IOP
  flights" exactly). Smaller pre/post-flight CPI gaps also found in MC3E, ATTREX, and
  IPHEX. Checked whether a CPI timestamp/timezone error could explain any of it
  (crawled `github.com/vprzybylo/cocpit`, the tool that produced these filenames) —
  ruled out: none of the gaps resolve via any plausible local-time offset. See
  `docs/decisions/2026-07-07-cpi-env-unmatched-images-investigation.md` (supersedes
  the narrower `2026-07-05-arm-cpi-timestamp-investigation.md` in scope, though that
  doc's ARM-specific archive-completeness check is still the source of truth for ARM).
- **IPHEX/OLYMPEX cold-regime Si flags** (L0 only — none reach L1/L2; 1,377 / 45 rows after the 2026-10-09 rebuild; was 1,391 / 45, IPHEX 2014-06-13 + 2014-05-19
  flights and OLYMPEX 15_39_28 flight): chilled-mirror hysteresis at extreme cold can
  amplify small errors into large fractional Si swings, but Si up to ~1.5-1.7 is also
  physically documented for real cirrus near the homogeneous-freezing threshold — kept
  in the data, flagged via `cold_regime_amplification_candidate` in QC9's
  `09_lwc_crossval.csv`. Needs an independent cross-check (e.g. Ophir TDL) to resolve.
- **MIDCIX Alt_m** at 96.7%, not 100%: navigation (`FP`) files cover 2 more flight
  dates than the water-vapor (JW) files that `load_midcix()` keys rows off of.
- **Turbulence columns (2026-07-13)**: schema is now just `Wind_U_ms`/
  `Wind_V_ms`/`Wind_W_ms` + unified `EDR_m23s1` (see "Standard output schema"
  above) — the wider attitude/airspeed column set from earlier the same day
  was deliberately dropped, so the fill-value-masking and `HARD_BOUNDS`
  follow-ups once tracked against those dropped columns no longer apply.
  Two real bugs were found and fixed during the EDR-unification work: an
  undocumented MMS `TEDR` fill-flag cluster (ATTREX/POSIDON, masked to NaN
  pre-conversion) and a never-applied CRYSTAL-FACE-NASA wind scale
  factor/sentinel (fixed in `load_mm_met_file`, eliminated what had been
  QC4's entire 73,566-flag baseline). See
  `docs/reports/2026-07-13-turbulence-scope-reduction-diagnostics.md` for
  full detail.

## Running the pipeline

```bash
python main.py --all                    # rebuild L0 parquet + diagnostics + figures
python scripts/qa_checks.py             # run all 9 QC checks
python scripts/diagnose_cpi_fusion.py   # cross-check CPI images vs env data
python scripts/build_data_tiers.py      # derive L1/L2 parquets from L0
python scripts/diagnose_turbulence_coverage.py  # per-campaign wind/EDR coverage + EDR-family histograms
```

## Logs & figs layout

Every diagnostic entry point writes to its own `logs/<script>/<YYYYMMDD_HHMMSS>/`
and/or `figs/<script>/<YYYYMMDD_HHMMSS>/` directory (never overwriting a prior
run) and refreshes a `<script>/latest` symlink, via the shared helper in
`scripts/log_paths.py`:

| Script | Logs | Figs |
|--------|------|------|
| `main.py` | `logs/pipeline/<ts>/` (output.log + campaign/Si/qv coverage CSVs) | `figs/all-campaigns/<ts>/` (via `plot_all_campaigns.py`, plots 01–12) |
| `scripts/qa_checks.py` | `logs/qaqc/<ts>/` (00–09 CSVs) | `figs/qaqc/<ts>/` |
| `scripts/diagnose_cpi_fusion.py` | `logs/cpi_fusion/<ts>/` | `figs/cpi_fusion/<ts>/` |
| `scripts/diagnose_turbulence_coverage.py` | `logs/diagnose_turbulence_coverage/<ts>/` (coverage CSVs) | `figs/diagnose_turbulence_coverage/<ts>/` (wind/EDR-family histograms) |
| `scripts/diagnose_qc3_merge_granularity.py` | `logs/qc3_merge_granularity/<ts>/` | `figs/qc3_merge_granularity/<ts>/` |
| `scripts/analyze_crystal_diversity.py` | `logs/analyze_crystal_diversity/<ts>/` | `figs/analyze_crystal_diversity/<ts>/` |
| `scripts/build_data_tiers.py` | `logs/build_data_tiers/<ts>/` (tier_summary.csv) | — |
| `scripts/validate_tier_embeddings.py` | `logs/validate_tier_embeddings/<ts>/` (validation_report.md, checks.csv, per-campaign CSVs) | — |
| `scripts/diagnose_data_tiers.py` | `logs/diagnose_data_tiers/<ts>/` (row counts + variable coverage CSVs) | `figs/diagnose_data_tiers/<ts>/` (funnel + coverage heatmap) |
| `scripts/analyze_data_tiers.py` | `logs/analyze_data_tiers/<ts>/` (descriptive stats + L2 embedding/env correlation CSVs) | `figs/analyze_data_tiers/<ts>/` (distributions, embedding PCA scatter/correlation plots) |
| `scripts/analyze_campaign_breakdown.py` | `logs/analyze_campaign_breakdown/<ts>/` (row counts/share, completeness, funnel retention, date ranges) | `figs/analyze_campaign_breakdown/<ts>/` (row-count bars, funnel retention, completeness heatmaps, date-coverage timeline) |
| `scripts/analyze_embedding_multivariate.py` | `logs/analyze_embedding_multivariate/<ts>/` (PCA/PLS/CCA/RF/SHAP CSVs, `run_config.json`) | `figs/analyze_embedding_multivariate/<ts>/` (scree, PLS/CCA/RF/UMAP/SHAP plots) |
| `scripts/visualize_embedding_colorspace.py` | `logs/visualize_embedding_colorspace/<ts>/` (bin stats, subsample coords, `run_config.json`) | `figs/visualize_embedding_colorspace/<ts>/` (PCA/UMAP/t-SNE embedding-color scatter + binned heatmaps over Si-Tair space) |
| `scripts/diagnose_campaign_missingness.py` | `logs/campaign_missingness/<ts>/` | — |
| `scripts/summarize_parser_recommendations.py` | reads `logs/campaign_missingness/latest/` by default | — |
| `scripts/full_diagnostic.py` | — (console-only: variable stats, availability table, known-issue checks) | — |
| `scripts/tests/test_{attrex,ice_l,iphex}.py` | `logs/campaign_tests/<campaign>/<ts>/` | `figs/campaign_tests/<campaign>/<ts>/` |
| `scripts/tests/test_*.py` (remaining: airs_ii, combined_env_data, diagnose_campaign_missingness, macpex, posidon) | plain pytest unit tests; macpex/posidon write a flat `logs/test_<campaign>.log`, not the `<script>/<ts>/` layout | — |
| `scripts/compare_derived_feature_versions.py` | `logs/compare_derived_feature_versions/<ts>/` (per-campaign summary stats + KS tests, `summary_report.md`) | `figs/compare_derived_feature_versions/<ts>/` (per-campaign feature histograms) |
| `scripts/derive_particle_size_microns.py` | `logs/derive_particle_size_microns/<ts>/` (per-campaign micron size columns + coverage) | — |
| `scripts/verify_cpi_size_distribution.py` | `logs/verify_cpi_size_distribution/<ts>/` (COCPIT-vs-SPEC PSD comparison CSVs) | `figs/verify_cpi_size_distribution/<ts>/` (aggregate + per-date mean-size comparison) |
| `scripts/verify_cpi_raw_image_sizes.py` | `logs/verify_cpi_raw_image_sizes/<ts>/` (raw-crop measurements + COCPIT comparison CSVs) | `figs/verify_cpi_raw_image_sizes/<ts>/` (size-distribution + per-date comparison plots) |
| `scripts/join_cocpit_features.py` | `logs/join_cocpit_features/<ts>/` (match-coverage, feature-completeness, summary-stats CSVs) | — |

The four scripts above `join_cocpit_features.py` read an **external,
unjoined** data source — the COCPIT vgg16 derived-feature CSVs at
`/Users/josephko/research/cocpit/final_databases/vgg16/<version>/<CAMPAIGN>.csv`
plus products downloaded from NASA's ESPO archive — not
`combined_env_data*.parquet`. They are not part of `main.py`'s pipeline and
add no column to any tier.

`scripts/join_cocpit_features.py` is the exception: it DOES join COCPIT
v1.4.0's particle size/geometric/habit features onto L1/L2 via
`cpi_filename`, but writes to new files
(`data/out/combined_env_data_L1_cocpit.parquet`/`_L2_cocpit.parquet`, which
keep `campaign_file_id` + the `cls_features`/`head_features` embeddings as the
last columns) rather than the canonical L1/L2 parquets, since it depends on the same
external, non-portable COCPIT path — see
`docs/reports/2026-08-29-cocpit-particle-feature-join.md` for coverage
results (overall ~30% of L1/L2 rows have a matched COCPIT feature row;
per-campaign breakdown and known gaps in that report).

`scripts/full_diagnostic.py` used to also write its own `figs/full_diagnostic/`
figures, but 4 of its 6 distributions plus its Si-vs-Tair scatter duplicated
`plot_all_campaigns.py`'s plots 01/02/03/07/08; the 3 genuinely unique ones
(Alt_m distribution, Sw distribution, Alt_m-vs-Tair scatter) were folded into
`plot_all_campaigns.py` as plots 10–12 on 2026-07-06, and `full_diagnostic.py`
is now console-output only.

Pre-reorg content (from before 2026-07-06) was preserved under `logs/archive/`
and `figs/archive/`, and old date-only snapshots (`qaqc_20260630/`, etc.) were
migrated into the `<script>/<ts>/` layout above. `logs/` and `figs/` are both
gitignored in full, so none of this is version-controlled.
