# 2026-12-04 — CPI embeddings in L1/L2: build and validation

**What changed.** `scripts/build_data_tiers.py` now streams the SSL-model-v3 CPI embeddings archive
(`data/raw/SSL-Model-v3/cpi3m_campaign_cls_head_features_compressed.parquet`, 3,200,351 images) into the L1 and L2
parquets in one pass, adding `campaign_file_id`, `cls_features` (384-d) and `head_features` (64-d), all float32
fixed-size lists, zstd, ~100k-row row groups. `cpi_filename` is the original CPI filename. Read tiers via
`scripts/tier_io.py::read_tier`. Env columns and row counts are unchanged.

**Join.** Key = (CPI campaign name, filename). `filename` alone is not unique (52 cross-campaign collisions).
All 2,997,443 L1 rows match exactly one archive row, and L1 order is strictly increasing in archive order, which is
what makes the single streaming pass possible (the builder asserts it).

**Memory / disk (16 GB machine).**
- Build (`python scripts/build_data_tiers.py`): 126 s, max RSS 6.3 GB, writes via `.tmp` + atomic rename, aborts if free disk < ~9.5 GB.
- Validation: 142 s, max RSS 4.4 GB.
- Output: L1 4.99 GB, L2 3.07 GB (matches the 4.9 / 3.0 GB estimate).
- Pre-flight probe: streaming the archive's cls+head columns peaked at 3.4 GB (200k rows) to 4.5 GB (2M rows), so it is bounded, not whole-file.

**Validation** (`python scripts/validate_tier_embeddings.py`, run on the full tiers; also on a MACPEX + ICE-L trial: 42/42):
env columns bit-identical to an independent rebuild from L0 + CPI CSV; embeddings checked for nulls/NaN/inf/zero vectors;
a position-weighted checksum over the raw float32 bits of every vector equals the same checksum over the matching archive
rows (any swapped or altered vector changes it — confirmed: swapping two vectors in a copy makes the validator exit 1);
plus a 20k-row exact element-wise sample per tier. Consumer smoke tests: `read_tier`, `diagnose_data_tiers.py`,
`join_cocpit_features.py` (both run, peak RSS 6.8 / 5.9 GB), `pytest test_si_bounds.py test_round_timestamp.py` (18 passed).

## Full validation output

- L1: `/Users/josephko/research/ICE-T/data/out/combined_env_data_L1.parquet` (4.99 GB)
- L2: `/Users/josephko/research/ICE-T/data/out/combined_env_data_L2.parquet` (3.07 GB)
- archive: `/Users/josephko/research/ICE-T/data/raw/SSL-Model-v3/cpi3m_campaign_cls_head_features_compressed.parquet`
- scope: all campaigns
- result: **44 PASS / 0 FAIL**; validator peak RSS 4.1 GB

| check | result | detail |
|---|---|---|
| archive campaign_file_id unique | PASS | 3,200,351 rows |
| L1 schema: cls_features | PASS | type=fixed_size_list<element: float>[384] |
| L1 schema: head_features | PASS | type=fixed_size_list<element: float>[64] |
| L1 schema: cpi_filename is string | PASS | type=large_string |
| L1 schema: campaign_file_id is string | PASS | type=large_string |
| L1 schema: all env columns present | PASS | 47 expected, missing=[] |
| L1 read_tier() default has no embedding columns | PASS | 48 columns |
| L1 rows == independent rebuild | PASS | file=2,997,443 rebuild=2,997,443 |
| L1 env columns bit-identical to rebuild | PASS | 47 columns compared; mismatches=[] |
| L1 rows == documented baseline | PASS | 2,997,443 vs 2,997,443 |
| L1 (Campaign, cpi_filename) unique | PASS | duplicates=0 |
| L1 cpi_filename / campaign_file_id non-null | PASS |  |
| L1 campaign_file_id == '<CPI campaign>/<cpi_filename>' | PASS |  |
| L1 every campaign_file_id exists in archive | PASS | unmatched=0 |
| L1 embeddings: row count matches keys | PASS | 2,997,443 vs 2,997,443 |
| L1 embeddings: no nulls | PASS | nulls=0 |
| L1 embeddings: all finite | PASS | non-finite values=0 |
| L1 embeddings: no all-zero vectors | PASS | zero rows=0 |
| L1 cls_features: full-pass bit checksum == archive | PASS | file=0x020bd76dbdc74ad5 archive=0x020bd76dbdc74ad5 |
| L1 cls_features: 20,024-row sample bit-exact vs archive | PASS |  |
| L1 head_features: full-pass bit checksum == archive | PASS | file=0x7186dd6fa0a68fc1 archive=0x7186dd6fa0a68fc1 |
| L1 head_features: 20,024-row sample bit-exact vs archive | PASS |  |
| L2 schema: cls_features | PASS | type=fixed_size_list<element: float>[384] |
| L2 schema: head_features | PASS | type=fixed_size_list<element: float>[64] |
| L2 schema: cpi_filename is string | PASS | type=large_string |
| L2 schema: campaign_file_id is string | PASS | type=large_string |
| L2 schema: all env columns present | PASS | 47 expected, missing=[] |
| L2 read_tier() default has no embedding columns | PASS | 48 columns |
| L2 rows == independent rebuild | PASS | file=1,828,034 rebuild=1,828,034 |
| L2 env columns bit-identical to rebuild | PASS | 47 columns compared; mismatches=[] |
| L2 rows == documented baseline | PASS | 1,828,034 vs 1,828,034 |
| L2 (Campaign, cpi_filename) unique | PASS | duplicates=0 |
| L2 cpi_filename / campaign_file_id non-null | PASS |  |
| L2 campaign_file_id == '<CPI campaign>/<cpi_filename>' | PASS |  |
| L2 every campaign_file_id exists in archive | PASS | unmatched=0 |
| L2 embeddings: row count matches keys | PASS | 1,828,034 vs 1,828,034 |
| L2 embeddings: no nulls | PASS | nulls=0 |
| L2 embeddings: all finite | PASS | non-finite values=0 |
| L2 embeddings: no all-zero vectors | PASS | zero rows=0 |
| L2 cls_features: full-pass bit checksum == archive | PASS | file=0xe20d7267e85e96fc archive=0xe20d7267e85e96fc |
| L2 cls_features: 20,022-row sample bit-exact vs archive | PASS |  |
| L2 head_features: full-pass bit checksum == archive | PASS | file=0x0ce780234e8de3cc archive=0x0ce780234e8de3cc |
| L2 head_features: 20,022-row sample bit-exact vs archive | PASS |  |
| L2 keys == L1 keys passing CORE_COLS (same order) | PASS | 1,828,034 rows |
