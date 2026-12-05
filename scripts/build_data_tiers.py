#!/usr/bin/env python3
"""
Build L0/L1/L2 data tiers
==========================
Derives the L1 and L2 data tiers from the combined env parquet (L0), per
GitHub issue #12: no merge tolerance anywhere in this pipeline, so a second
without a real measurement is NaN rather than a fabricated nearest-match
value.

  L0 - data/out/combined_env_data_L0.parquet itself: every whole second where
       *any* instrument in a campaign reported *anything* (the union of all
       instrument timestamps within that campaign, built by the parsers).
  L1 - one row per CPI particle image, joined to its exact-second L0 env
       record (parsers/cpi_timestamps.py's canonical CPI timestamp
       loader). Multiple images sharing a second each get their own row,
       with L0's env columns duplicated across them; a `cpi_filename`
       column keeps every row traceable to its source image. Images with
       no matching L0 second (no instrument reported anything then) are
       dropped.
  L2 - L1 filtered further to rows with a complete record: every column in
       CORE_COLS present (CPI presence is already guaranteed by L1).

Since 2026-12-04, L1 and L2 also carry, per image, the SSL-model-v3 CPI
embeddings (`cls_features` 384-d and `head_features` 64-d, float32 fixed-size
lists, bit-identical to the raw archive) and `campaign_file_id`
(`<CPI campaign>/<filename>`, the archive's unique image key -- `cpi_filename`
alone is NOT unique across campaigns). `cpi_filename` stays the original CPI
image filename. The archive is joined on (CPI campaign name, filename) and
streamed in one pass (L1 row order == archive row order, asserted), so peak
memory is the L1 env frame plus the archive reader, not 3.2M x 448 floats.
Read the tiers with scripts/tier_io.py::read_tier so env-only code never
loads the vectors; `--no-embeddings` restores the old env-only output.

The CPI join is done per campaign (not globally) so a CPI image from one
campaign can never spuriously match an L0 row from a different campaign
that happens to share the same wall-clock second.

Outputs:
  data/out/combined_env_data_L1.parquet
  data/out/combined_env_data_L2.parquet
  logs/build_data_tiers/<timestamp>/tier_summary.csv  (rows per tier per
    campaign, with a `latest` symlink)

Usage:
    python scripts/build_data_tiers.py
    python scripts/build_data_tiers.py --env data/out/combined_env_data_L0.parquet
    python scripts/build_data_tiers.py --no-embeddings        # env-only tiers
    python scripts/build_data_tiers.py --campaigns MACPEX \\
        --l1-out /tmp/L1.parquet --l2-out /tmp/L2.parquet     # trial run
"""

from __future__ import annotations

import argparse
import os
import resource
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parsers.cpi_timestamps import (
    CPI_TO_ENV_CAMPAIGN,
    load_cpi_embeddings_timestamps,
)
from parsers.utils import round_timestamp_to_second
from scripts.log_paths import timestamp as _run_timestamp, update_latest
from scripts.tier_io import EMBEDDING_DIMS, EMBEDDINGS_PATH

#: env-pipeline campaign name -> CPI archive campaign name.
ENV_TO_CPI_CAMPAIGN = {v: k for k, v in CPI_TO_ENV_CAMPAIGN.items()}

CPI_CSV = ROOT / "data" / "raw" / "cpi_embeddings_timestamps.csv"

# Core "complete record" columns for L2 -- the resolved/"best" variables,
# not per-instrument variants (Si_HW, qv_dlh, ...). Sw is excluded: it's
# derived from Si + Tair_C, so it adds no independent completeness signal.
# Campaigns with no Si/qv source at all (e.g. MPACE) will have zero L2 rows
# under this definition -- expected, not a bug.
CORE_COLS = ["Tair_C", "P_hPa", "Si", "qv", "Lat", "Lon", "Alt_m"]


def _parse_args() -> argparse.Namespace:
    ts = _run_timestamp()
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", type=Path,
                   default=ROOT / "data" / "out" / "combined_env_data_L0.parquet",
                   help="Path to the L0 combined parquet")
    p.add_argument("--cpi", type=Path, default=CPI_CSV,
                   help="Path to the CPI embeddings timestamp CSV")
    p.add_argument("--out", type=Path,
                   default=ROOT / "logs" / "build_data_tiers" / ts,
                   help="Directory for the tier-summary CSV")
    p.add_argument("--l1-out", type=Path,
                   default=ROOT / "data" / "out" / "combined_env_data_L1.parquet")
    p.add_argument("--l2-out", type=Path,
                   default=ROOT / "data" / "out" / "combined_env_data_L2.parquet")
    p.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH,
                   help="SSL-model-v3 CPI embeddings archive (parquet)")
    p.add_argument("--no-embeddings", action="store_true",
                   help="Write env-only L1/L2 (no embedding columns)")
    p.add_argument("--campaigns", nargs="+", default=None,
                   help="Restrict to these env campaign names (trial runs)")
    p.add_argument("--batch-rows", type=int, default=100_000,
                   help="Archive rows read per batch / parquet row-group size")
    p.add_argument("--force", action="store_true",
                   help="Skip the free-disk-space abort")
    return p.parse_args()


def build_l1(l0: pd.DataFrame, cpi: pd.DataFrame) -> pd.DataFrame:
    """One row per CPI image, joined to its exact-second L0 env record.

    This is a one-to-many inner merge, not a filter: every CPI image with
    a matching (Campaign, Timestamp) second in L0 gets its own L1 row,
    with L0's env columns duplicated across every image sharing that
    second. An image with no matching L0 second is dropped -- no
    instrument reported anything at that time, so there's nothing to
    join it to.

    CPI timestamps are whole-second (no sub-second precision), but L0
    itself is not always 1Hz-unique per (Campaign, Timestamp) -- e.g. ARM
    is a genuine native 4Hz stream (0.25s intervals), so rounding its
    Timestamp to the second produces up to 4 L0 rows per second. Since a
    CPI image can't be attributed to one specific sub-second reading over
    another, L0 is deduped to one row per (Campaign, rounded second) --
    keeping the first sample in that second -- *for this merge only* (L0
    itself, and its sub-second resolution, is untouched). Without this,
    each image would fan out across every sub-second L0 row sharing its
    second instead of getting exactly one matching env record.
    """
    l0 = l0.copy()
    l0["Timestamp"] = round_timestamp_to_second(l0["Timestamp"])
    l0 = l0.drop_duplicates(subset=["Campaign", "Timestamp"], keep="first")
    cpi = cpi.copy()
    cpi["datetime"] = round_timestamp_to_second(cpi["datetime"])

    l1_frames = []
    for env_campaign, cpi_sub in cpi.groupby("campaign_env"):
        l0_sub = l0[l0["Campaign"] == env_campaign]
        if l0_sub.empty:
            continue
        matched = pd.merge(
            cpi_sub[["filename", "datetime"]].rename(columns={"filename": "cpi_filename"}),
            l0_sub,
            left_on="datetime",
            right_on="Timestamp",
            how="inner",
        ).drop(columns=["datetime"])
        if not matched.empty:
            l1_frames.append(matched)

    if not l1_frames:
        empty = l0.iloc[0:0].copy()
        empty.insert(0, "cpi_filename", pd.Series(dtype=object))
        return empty
    return pd.concat(l1_frames, ignore_index=True)


def core_complete_mask(l1: pd.DataFrame) -> pd.Series:
    """True for L1 rows with every CORE_COLS variable present (the L2 filter)."""
    present = [c for c in CORE_COLS if c in l1.columns]
    return l1[present].notna().all(axis=1)


def build_l2(l1: pd.DataFrame) -> pd.DataFrame:
    """L1 rows with every CORE_COLS variable present."""
    return l1[core_complete_mask(l1)].copy()


def _peak_rss_gb() -> float:
    """Peak resident set size of this process (macOS reports bytes, Linux KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)


def map_l1_to_archive(l1: pd.DataFrame, embeddings_path: Path) -> pd.DataFrame:
    """Return, per L1 row (same order), the archive's `campaign_file_id` and
    `arrow_row` (position in the archive).

    Reads only the three key columns (cheap). Raises if any L1 row has no
    archive match, if the key is not 1:1, or if arrow_row is not strictly
    increasing in L1 order (the single-pass streaming writer relies on it).
    """
    import pyarrow.parquet as pq

    keys = pq.read_table(
        embeddings_path, columns=["campaign", "campaign_file_id", "filename"]
    ).to_pandas()
    keys["arrow_row"] = np.arange(len(keys))
    if keys.duplicated(["campaign", "filename"]).any():
        raise RuntimeError("archive (campaign, filename) is not unique")

    left = pd.DataFrame({
        "campaign": l1["Campaign"].map(ENV_TO_CPI_CAMPAIGN).to_numpy(),
        "filename": l1["cpi_filename"].to_numpy(),
    })
    merged = left.merge(keys, on=["campaign", "filename"], how="left")
    if len(merged) != len(l1):
        raise RuntimeError(f"archive join changed row count: {len(l1)} -> {len(merged)}")
    n_missing = int(merged["arrow_row"].isna().sum())
    if n_missing:
        raise RuntimeError(f"{n_missing:,} L1 rows have no embedding in the archive")
    merged["arrow_row"] = merged["arrow_row"].astype(np.int64)
    if not (np.diff(merged["arrow_row"].to_numpy()) > 0).all():
        raise RuntimeError(
            "L1 row order is not strictly increasing in archive order; the "
            "streaming writer needs that (or add a sort step).")
    return merged[["campaign_file_id", "arrow_row"]]


def write_tiers_with_embeddings(l1: pd.DataFrame, embeddings_path: Path,
                                l1_out: Path, l2_out: Path,
                                batch_rows: int) -> None:
    """Write L1 and L2 parquets with `campaign_file_id`, `cls_features` and
    `head_features` attached, in one streaming pass over the archive.

    Files are written to `<name>.tmp` and renamed only on success, so a
    failed/killed run never leaves a truncated tier or clobbers the old one.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    mapping = map_l1_to_archive(l1, embeddings_path)
    print(f"  All {len(l1):,} L1 rows matched an archive embedding "
          f"(1:1, archive order preserved)")

    l1w = l1.copy(deep=False)
    l1w.insert(l1w.columns.get_loc("cpi_filename") + 1, "campaign_file_id",
               mapping["campaign_file_id"].to_numpy())
    arrow_rows = mapping["arrow_row"].to_numpy()
    core_ok = core_complete_mask(l1w).to_numpy()

    env_schema = pa.Schema.from_pandas(l1w, preserve_index=False)
    full_schema = pa.schema(
        list(env_schema) + [pa.field(c, pa.list_(pa.float32(), d))
                            for c, d in EMBEDDING_DIMS.items()],
        metadata=env_schema.metadata,
    )

    l1_tmp = l1_out.with_name(l1_out.name + ".tmp")
    l2_tmp = l2_out.with_name(l2_out.name + ".tmp")
    w1 = pq.ParquetWriter(l1_tmp, full_schema, compression="zstd")
    w2 = pq.ParquetWriter(l2_tmp, full_schema, compression="zstd")
    n1 = n2 = 0
    try:
        pf = pq.ParquetFile(embeddings_path)
        ptr = 0
        global_row = 0
        for batch in pf.iter_batches(batch_size=batch_rows,
                                     columns=list(EMBEDDING_DIMS)):
            end = global_row + batch.num_rows
            hi = int(np.searchsorted(arrow_rows, end, side="left"))
            if hi > ptr:
                take = pa.array(arrow_rows[ptr:hi] - global_row)
                env = pa.Table.from_pandas(l1w.iloc[ptr:hi], schema=env_schema,
                                           preserve_index=False)
                for name, dim in EMBEDDING_DIMS.items():
                    sub = batch.column(batch.schema.get_field_index(name)).take(take)
                    if sub.null_count or not pc.all(
                            pc.equal(sub.value_lengths(), dim)).as_py():
                        raise RuntimeError(f"{name}: null or wrong-length vector in batch at row {global_row}")
                    flat = sub.flatten()
                    if flat.null_count:
                        raise RuntimeError(f"{name}: null element in batch at row {global_row}")
                    env = env.append_column(
                        pa.field(name, pa.list_(pa.float32(), dim)),
                        pa.FixedSizeListArray.from_arrays(flat, dim))
                w1.write_table(env)
                n1 += env.num_rows
                m = core_ok[ptr:hi]
                if m.any():
                    sel = env.filter(pa.array(m))
                    w2.write_table(sel)
                    n2 += sel.num_rows
                ptr = hi
                if ptr == len(arrow_rows):
                    break
            global_row = end
    except BaseException:
        w1.close(); w2.close()
        l1_tmp.unlink(missing_ok=True); l2_tmp.unlink(missing_ok=True)
        raise
    w1.close(); w2.close()
    if n1 != len(l1) or n2 != int(core_ok.sum()):
        l1_tmp.unlink(missing_ok=True); l2_tmp.unlink(missing_ok=True)
        raise RuntimeError(f"row-count mismatch: wrote L1={n1:,} (want {len(l1):,}), "
                           f"L2={n2:,} (want {int(core_ok.sum()):,})")
    os.replace(l1_tmp, l1_out)
    os.replace(l2_tmp, l2_out)
    print(f"  Wrote L1 {n1:,} rows ({l1_out.stat().st_size / 1e9:.2f} GB), "
          f"L2 {n2:,} rows ({l2_out.stat().st_size / 1e9:.2f} GB); "
          f"peak RSS {_peak_rss_gb():.1f} GB")


def main() -> None:
    args = _parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Loading L0 from {args.env} ...")
    l0 = pd.read_parquet(args.env)
    if args.campaigns:
        l0 = l0[l0["Campaign"].isin(args.campaigns)].reset_index(drop=True)
    print(f"  L0: {len(l0):,} records, {l0['Campaign'].nunique()} campaigns")

    print(f"Loading CPI timestamps from {args.cpi} ...")
    cpi = load_cpi_embeddings_timestamps(args.cpi)
    if args.campaigns:
        cpi = cpi[cpi["campaign_env"].isin(args.campaigns)].reset_index(drop=True)
    print(f"  CPI: {len(cpi):,} images across {cpi['campaign_env'].nunique()} campaigns")

    print("Building L1 (one row per CPI image) ...")
    l1 = build_l1(l0, cpi)
    print(f"  L1: {len(l1):,} records")

    print("Building L2 (complete records) ...")
    l2 = build_l2(l1)
    print(f"  L2: {len(l2):,} records")

    args.l1_out.parent.mkdir(parents=True, exist_ok=True)
    if args.no_embeddings:
        l1.to_parquet(args.l1_out, index=False)
        l2.to_parquet(args.l2_out, index=False)
    else:
        # fp32 vectors are ~incompressible: ~(384+64)*4 B per row in each tier.
        need = (len(l1) + len(l2)) * sum(EMBEDDING_DIMS.values()) * 4 * 1.1
        free = shutil.disk_usage(args.l1_out.parent).free
        print(f"Embedding output needs ~{need / 1e9:.1f} GB; {free / 1e9:.1f} GB free; "
              f"peak RSS so far {_peak_rss_gb():.1f} GB")
        if free < need and not args.force:
            sys.exit("Not enough free disk space (use --force to override).")
        print(f"Attaching embeddings from {args.embeddings} ...")
        write_tiers_with_embeddings(l1, args.embeddings, args.l1_out,
                                    args.l2_out, args.batch_rows)
    print(f"Saved {args.l1_out}")
    print(f"Saved {args.l2_out}")

    # --- per-campaign summary ---
    images_per_campaign = cpi.groupby("campaign_env").size()
    campaigns = sorted(set(l0["Campaign"].unique()) | set(CPI_TO_ENV_CAMPAIGN.values()))
    rows = []
    for camp in campaigns:
        n0 = int((l0["Campaign"] == camp).sum())
        n1 = int((l1["Campaign"] == camp).sum()) if not l1.empty else 0
        n2 = int((l2["Campaign"] == camp).sum()) if not l2.empty else 0
        n_images = int(images_per_campaign.get(camp, 0))
        rows.append({
            "Campaign": camp,
            "n_cpi_images": n_images,
            "n_L0": n0,
            "n_L1": n1,
            "n_L2": n2,
            "pct_images_matched": round(n1 / n_images * 100, 2) if n_images else 0.0,
            "pct_L2_of_L1": round(n2 / n1 * 100, 2) if n1 else 0.0,
        })
    summary = pd.DataFrame(rows)
    summary_path = args.out / "tier_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved {summary_path}")
    print("\n" + summary.to_string(index=False))

    update_latest(args.out.parent, args.out)
    print(f"\nLatest run: {args.out.parent / 'latest'} -> {args.out.name}")


if __name__ == "__main__":
    main()
