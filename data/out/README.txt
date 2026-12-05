data/out
========

Pipeline outputs. Parquet files are gitignored (rebuild with the commands
below); only this README is tracked.

combined_env_data_L0.parquet
    L0. Every whole second where any instrument in a campaign reported
    anything (union of all instrument timestamps). 15 campaigns, standard env
    schema (Tair_C, P_hPa, Si, qv, Lat, Lon, Alt_m, per-instrument columns,
    wind/EDR).
    Built by: python main.py --all

combined_env_data_L1.parquet
    L1. One row per CPI particle image, joined to its exact-second L0 record.
    cpi_filename identifies the image (original CPI filename); images sharing a
    second duplicate that second's env data. No OLYMPEX/POSIDON/ESCAPE rows (no
    CPI imagery). Also carries campaign_file_id (unique image key) and the
    SSL-model-v3 embeddings cls_features (384-d) and head_features (64-d),
    float32 fixed-size lists, bit-identical to the raw archive. ~5.0 GB.
    Read with scripts/tier_io.py::read_tier (skips embeddings) or columns=.
    Built by: python scripts/build_data_tiers.py

combined_env_data_L2.parquet
    L2. L1 filtered to rows with all core variables present
    (Tair_C, P_hPa, Si, qv, Lat, Lon, Alt_m). Same embedding columns. ~3.1 GB.
    Built by: python scripts/build_data_tiers.py

combined_env_data_L1_cocpit.parquet
    L1 plus COCPIT v1.4.0 particle size/geometric/habit features, joined on
    cpi_filename. About 30% of rows have a matched feature row.
    Built by: python scripts/join_cocpit_features.py
    (env + COCPIT + campaign_file_id only; no embeddings)

combined_env_data_L2_cocpit.parquet
    L2 plus the same COCPIT features.
    Built by: python scripts/join_cocpit_features.py

The _cocpit files depend on an external COCPIT path and are not part of
main.py's pipeline. See CLAUDE.md ("Data tiers") for details.
