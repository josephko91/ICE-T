#!/usr/bin/env python3
"""
Validate that the L1/L2 parquets carry the CPI embeddings correctly
====================================================================
Checks the output of scripts/build_data_tiers.py (with embeddings) against
independent sources:

  1. schema          embedding columns are fixed_size_list<float>[384]/[64];
                     cpi_filename + campaign_file_id are non-null strings
  2. row counts      equal an independent in-memory rebuild from L0 + CPI CSV
                     (and, for a full run, the documented 2026-10-09 baseline)
  3. env columns     bit-identical to that independent rebuild (the embedding
                     step must not perturb or reorder env data)
  4. keys            (Campaign, cpi_filename) unique; campaign_file_id ==
                     "<CPI campaign>/<cpi_filename>" and exists in the archive;
                     L2 == L1 rows passing CORE_COLS, in the same order
  5. embeddings      no nulls / NaN / inf / all-zero vectors
  6. bit fidelity    full pass: a row-position-weighted checksum over the raw
                     float32 bit patterns of every vector in each tier equals
                     the same checksum over the archive rows those keys map to
                     (any wrong, swapped, or altered vector changes it); plus an
                     exact element-wise comparison of a random sample
  7. consumer API    tier_io.read_tier returns no embedding columns by default

Writes validation_report.md and CSVs to logs/validate_tier_embeddings/<ts>/.

Usage:
    python scripts/validate_tier_embeddings.py
    python scripts/validate_tier_embeddings.py --campaigns MACPEX ICE-L \\
        --l1 /tmp/L1.parquet --l2 /tmp/L2.parquet     # validate a trial build
"""

from __future__ import annotations

import argparse
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parsers.cpi_timestamps import load_cpi_embeddings_timestamps
from scripts.build_data_tiers import (
    CPI_CSV, ENV_TO_CPI_CAMPAIGN, build_l1, build_l2, core_complete_mask,
)
from scripts.log_paths import new_run_dir, timestamp
from scripts.tier_io import EMBEDDING_COLS, EMBEDDING_DIMS, EMBEDDINGS_PATH, read_tier

#: Documented row counts after the 2026-10-09 half-up-rounding rebuild.
BASELINE_ROWS = {"L1": 2_997_443, "L2": 1_828_034}

SAMPLE_PER_TIER = 20_000
CHUNK = 20_000   # rows per checksum chunk (bounds uint64 temporaries)

RESULTS: list[tuple[str, str, str]] = []   # (check, PASS/FAIL, detail)


def record(check: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((check, "PASS" if ok else "FAIL", detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {check}  {detail}")
    return ok


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--l0", type=Path, default=ROOT / "data/out/combined_env_data_L0.parquet")
    p.add_argument("--l1", type=Path, default=ROOT / "data/out/combined_env_data_L1.parquet")
    p.add_argument("--l2", type=Path, default=ROOT / "data/out/combined_env_data_L2.parquet")
    p.add_argument("--cpi", type=Path, default=CPI_CSV)
    p.add_argument("--embeddings", type=Path, default=EMBEDDINGS_PATH)
    p.add_argument("--campaigns", nargs="+", default=None,
                   help="Validate a trial build restricted to these env campaigns")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def check_schema(name: str, path: Path, env_cols_expected: list[str]) -> None:
    schema = pq.read_schema(path)
    for col, dim in EMBEDDING_DIMS.items():
        t = schema.field(col).type if col in schema.names else None
        record(f"{name} schema: {col}",
               t is not None and pa.types.is_fixed_size_list(t)
               and t.list_size == dim and pa.types.is_float32(t.value_type),
               f"type={t}")
    for col in ("cpi_filename", "campaign_file_id"):
        t = schema.field(col).type if col in schema.names else None
        record(f"{name} schema: {col} is string", t is not None and (
            pa.types.is_string(t) or pa.types.is_large_string(t)), f"type={t}")
    missing = [c for c in env_cols_expected if c not in schema.names]
    record(f"{name} schema: all env columns present", not missing,
           f"{len(env_cols_expected)} expected, missing={missing}")


def check_env_equal(name: str, got: pd.DataFrame, want: pd.DataFrame) -> None:
    record(f"{name} rows == independent rebuild", len(got) == len(want),
           f"file={len(got):,} rebuild={len(want):,}")
    if len(got) != len(want):
        return
    bad = []
    for col in want.columns:
        if col not in got.columns:
            bad.append(f"{col}(missing)")
            continue
        try:
            pd.testing.assert_series_equal(
                got[col].reset_index(drop=True), want[col].reset_index(drop=True),
                check_exact=True, check_names=False)
        except AssertionError as e:
            bad.append(f"{col}({str(e).splitlines()[0][:60]})")
    record(f"{name} env columns bit-identical to rebuild", not bad,
           f"{len(want.columns)} columns compared; mismatches={bad[:5]}")


MASK64 = (1 << 64) - 1


def bit_weighted_checksum(x: np.ndarray, weights: np.ndarray) -> int:
    """sum_i weights[i] * sum_j bits(x[i, j]) mod 2**64 (order independent).

    Array uint64 arithmetic wraps silently, which is exactly the modulus wanted.
    """
    bits = x.view(np.uint32).astype(np.uint64)
    row = bits.sum(axis=1, dtype=np.uint64) * weights.astype(np.uint64)
    return int(row.sum(dtype=np.uint64))


def vectors(arr: pa.Array, dim: int) -> np.ndarray:
    return arr.flatten().to_numpy(zero_copy_only=False).reshape(len(arr), dim)


def tier_embedding_checks(name: str, path: Path, arrow_row: np.ndarray,
                          campaigns: np.ndarray, archive: Path,
                          rng: np.random.Generator) -> pd.DataFrame:
    """File-side and archive-side passes; records checks and returns per-campaign stats."""
    n = len(arrow_row)
    sample = np.sort(rng.choice(n, size=min(SAMPLE_PER_TIER, n), replace=False))
    # always include first/last row of every campaign
    edges = [i for c in pd.unique(campaigns)
             for i in (np.flatnonzero(campaigns == c)[[0, -1]])]
    sample = np.unique(np.concatenate([sample, np.array(edges, dtype=int)]))

    # ---- file pass
    file_ck = {c: 0 for c in EMBEDDING_COLS}
    file_samples = {c: np.empty((len(sample), d), np.float32) for c, d in EMBEDDING_DIMS.items()}
    stats = {}
    nonfinite = zero_rows = nulls = 0
    pos = 0
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=CHUNK, columns=EMBEDDING_COLS):
        m = batch.num_rows
        w = arrow_row[pos:pos + m] + 1
        camp = campaigns[pos:pos + m]
        s_lo, s_hi = np.searchsorted(sample, [pos, pos + m])
        for col, dim in EMBEDDING_DIMS.items():
            arr = batch.column(batch.schema.get_field_index(col))
            nulls += arr.null_count
            x = vectors(arr, dim)
            file_ck[col] = (file_ck[col] + bit_weighted_checksum(x, w)) & MASK64
            nonfinite += int((~np.isfinite(x)).sum())
            zero_rows += int((~x.any(axis=1)).sum())
            if s_hi > s_lo:
                file_samples[col][s_lo:s_hi] = x[sample[s_lo:s_hi] - pos]
            if col == "cls_features":
                for c in np.unique(camp):
                    sel = camp == c
                    st = stats.setdefault(c, {"rows": 0, "cls_sum_f64": 0.0})
                    st["rows"] += int(sel.sum())
                    st["cls_sum_f64"] += float(x[sel].sum(dtype=np.float64))
        pos += m
    record(f"{name} embeddings: row count matches keys", pos == n, f"{pos:,} vs {n:,}")
    record(f"{name} embeddings: no nulls", nulls == 0, f"nulls={nulls}")
    record(f"{name} embeddings: all finite", nonfinite == 0, f"non-finite values={nonfinite}")
    record(f"{name} embeddings: no all-zero vectors", zero_rows == 0, f"zero rows={zero_rows}")

    # ---- archive pass (independent reader over the raw source)
    wanted = np.zeros(pq.ParquetFile(archive).metadata.num_rows, dtype=bool)
    wanted[arrow_row] = True
    arch_ck = {c: 0 for c in EMBEDDING_COLS}
    arch_samples = {c: np.empty((len(sample), d), np.float32) for c, d in EMBEDDING_DIMS.items()}
    sample_arrow = arrow_row[sample]
    order = np.argsort(sample_arrow)
    sorted_arrow = sample_arrow[order]
    g = 0
    for batch in pq.ParquetFile(archive).iter_batches(batch_size=CHUNK, columns=EMBEDDING_COLS):
        m = batch.num_rows
        sel = np.flatnonzero(wanted[g:g + m])
        s_lo, s_hi = np.searchsorted(sorted_arrow, [g, g + m])
        if len(sel):
            for col, dim in EMBEDDING_DIMS.items():
                arr = batch.column(batch.schema.get_field_index(col))
                x = vectors(arr, dim)
                arch_ck[col] = (arch_ck[col] + bit_weighted_checksum(x[sel], g + sel + 1)) & MASK64
                if s_hi > s_lo:
                    arch_samples[col][order[s_lo:s_hi]] = x[sorted_arrow[s_lo:s_hi] - g]
        g += m
    for col in EMBEDDING_COLS:
        record(f"{name} {col}: full-pass bit checksum == archive",
               file_ck[col] == arch_ck[col],
               f"file={file_ck[col]:#018x} archive={arch_ck[col]:#018x}")
        record(f"{name} {col}: {len(sample):,}-row sample bit-exact vs archive",
               np.array_equal(file_samples[col].view(np.uint32), arch_samples[col].view(np.uint32)))
    return pd.DataFrame([{"tier": name, "Campaign": c, **v} for c, v in sorted(stats.items())])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out = args.out or new_run_dir(ROOT / "logs" / "validate_tier_embeddings", timestamp())
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    full_run = not args.campaigns

    print("Independent rebuild of env tiers from L0 + CPI CSV ...")
    l0 = pd.read_parquet(args.l0)
    cpi = load_cpi_embeddings_timestamps(args.cpi)
    if args.campaigns:
        l0 = l0[l0["Campaign"].isin(args.campaigns)].reset_index(drop=True)
        cpi = cpi[cpi["campaign_env"].isin(args.campaigns)].reset_index(drop=True)
    want_l1 = build_l1(l0, cpi)
    del l0
    want_l2 = build_l2(want_l1)
    print(f"  rebuild: L1={len(want_l1):,} L2={len(want_l2):,}")

    print("Archive keys ...")
    akeys = pq.read_table(args.embeddings, columns=["campaign_file_id"]).column(0).to_pandas()
    aindex = pd.Index(akeys)
    record("archive campaign_file_id unique", aindex.is_unique, f"{len(aindex):,} rows")

    key_frames = {}
    for name, path, want in (("L1", args.l1, want_l1), ("L2", args.l2, want_l2)):
        print(f"\n=== {name}: {path} ({path.stat().st_size / 1e9:.2f} GB) ===")
        check_schema(name, path, list(want.columns))
        got = read_tier(path)                                    # env-only; also tests read_tier
        record(f"{name} read_tier() default has no embedding columns",
               not set(EMBEDDING_COLS) & set(got.columns), f"{len(got.columns)} columns")
        check_env_equal(name, got.drop(columns=["campaign_file_id"], errors="ignore"), want)
        if full_run:
            record(f"{name} rows == documented baseline", len(got) == BASELINE_ROWS[name],
                   f"{len(got):,} vs {BASELINE_ROWS[name]:,}")

        dup = got.duplicated(["Campaign", "cpi_filename"]).sum()
        record(f"{name} (Campaign, cpi_filename) unique", dup == 0, f"duplicates={dup}")
        record(f"{name} cpi_filename / campaign_file_id non-null",
               got["cpi_filename"].notna().all() and got["campaign_file_id"].notna().all())
        expect_id = got["Campaign"].map(ENV_TO_CPI_CAMPAIGN) + "/" + got["cpi_filename"]
        record(f"{name} campaign_file_id == '<CPI campaign>/<cpi_filename>'",
               bool((got["campaign_file_id"] == expect_id).all()))
        arrow_row = aindex.get_indexer(got["campaign_file_id"])
        record(f"{name} every campaign_file_id exists in archive", bool((arrow_row >= 0).all()),
               f"unmatched={(arrow_row < 0).sum()}")
        key_frames[name] = got[["campaign_file_id"]].copy()

        stats = tier_embedding_checks(name, path, arrow_row.astype(np.int64),
                                      got["Campaign"].to_numpy(), args.embeddings, rng)
        stats.to_csv(out / f"{name.lower()}_per_campaign.csv", index=False)
        del got

    l1_ids, l2_ids = key_frames["L1"]["campaign_file_id"], key_frames["L2"]["campaign_file_id"]
    exp = l1_ids[core_complete_mask(want_l1).to_numpy()].reset_index(drop=True)
    record("L2 keys == L1 keys passing CORE_COLS (same order)",
           l2_ids.reset_index(drop=True).equals(exp), f"{len(l2_ids):,} rows")

    n_pass = sum(r[1] == "PASS" for r in RESULTS)
    n_fail = len(RESULTS) - n_pass
    rss = peak_rss_gb()
    print(f"\n{n_pass} PASS, {n_fail} FAIL; peak RSS {rss:.1f} GB")

    pd.DataFrame(RESULTS, columns=["check", "result", "detail"]).to_csv(out / "checks.csv", index=False)
    with open(out / "validation_report.md", "w") as f:
        f.write(f"# Tier embedding validation\n\n- L1: `{args.l1}` ({args.l1.stat().st_size / 1e9:.2f} GB)\n"
                f"- L2: `{args.l2}` ({args.l2.stat().st_size / 1e9:.2f} GB)\n"
                f"- archive: `{args.embeddings}`\n- scope: {'all campaigns' if full_run else args.campaigns}\n"
                f"- result: **{n_pass} PASS / {n_fail} FAIL**; validator peak RSS {rss:.1f} GB\n\n"
                "| check | result | detail |\n|---|---|---|\n")
        for c, r, d in RESULTS:
            f.write(f"| {c} | {r} | {d.replace('|', '/')} |\n")
    print(f"Saved {out / 'validation_report.md'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
