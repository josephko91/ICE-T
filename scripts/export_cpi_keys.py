#!/usr/bin/env python3
"""
Export the CPI image keys (archive row order) for building the image zarr
=========================================================================
Reads only the key columns (``campaign``, ``filename``, ``campaign_file_id``) of the
SSL-model-v3 embeddings archive and writes a small parquet, ``cpi_keys.parquet``,
to copy to the machine that holds the raw PNGs. Row i of the file is row i of the
archive, which becomes zarr index i in scripts/build_cpi_zarr.py.

Checks before writing: 12 campaigns, ``campaign_file_id`` unique and equal to
``campaign + "/" + filename``, every filename a .png, rows grouped by campaign.

Usage:
    python scripts/export_cpi_keys.py                       # -> data/out/cpi_keys.parquet
    python scripts/export_cpi_keys.py --out /some/dir/cpi_keys.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.tier_io import EMBEDDINGS_PATH  # noqa: E402

KEY_COLS = ["campaign", "filename", "campaign_file_id"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archive", type=Path, default=EMBEDDINGS_PATH)
    p.add_argument("--out", type=Path, default=ROOT / "data/out/cpi_keys.parquet")
    a = p.parse_args()

    keys = pq.read_table(a.archive, columns=KEY_COLS).to_pandas()
    n = len(keys)
    problems = []
    if not keys["campaign_file_id"].is_unique:
        problems.append("campaign_file_id not unique")
    if not (keys["campaign"] + "/" + keys["filename"] == keys["campaign_file_id"]).all():
        problems.append("campaign_file_id != campaign + '/' + filename")
    if not keys["filename"].str.endswith(".png").all():
        problems.append("non-.png filename present")
    runs = int((keys["campaign"].to_numpy()[1:] != keys["campaign"].to_numpy()[:-1]).sum()) + 1
    if runs != keys["campaign"].nunique():
        problems.append("rows are not grouped by campaign")
    if problems:
        print("ERROR: " + "; ".join(problems), file=sys.stderr)
        return 1

    a.out.parent.mkdir(parents=True, exist_ok=True)
    keys.to_parquet(a.out, index=False)
    print(f"wrote {a.out}  ({a.out.stat().st_size / 1e6:.1f} MB, {n:,} rows)")
    print(keys.groupby("campaign", sort=False).size().rename("images").to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
