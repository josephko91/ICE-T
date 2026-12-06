#!/usr/bin/env python3
"""
Validate the CPI image zarr store
=================================
Checks the output of scripts/build_cpi_zarr.py (plan:
docs/plans/2026-12-06-cpi-image-zarr-store.md):

  1. layout        arrays/dtypes/shapes/chunks as documented; images are uint8 (N,256,256)
  2. keys          store ``campaign_file_id`` == the keys parquet rows ``archive_row`` selects
                   (a full build: all N rows, archive_row == 0..N-1); ids unique and equal to
                   "<campaign>/<filename>"
  3. completeness  ``valid`` present; every image valid (or the failures are listed and FAIL);
                   no all-zero image among valid rows in the checked sample
  4. pixels        for a random sample per campaign (+ first/last row): re-run the ssl_cpi recipe on
                   the source PNG (needs --root) and require exact equality with the stored image
  5. source files  the build manifest (orphans / missing files per campaign) is reported;
                   missing files FAIL, orphans are informational
  6. tiers         every campaign_file_id in L1/L2 exists in the store (and is valid)
  7. stats         per-campaign pixel mean/std of the sample vs the model's Normalize constants
                   (informational)

Writes validation_report.md, checks.csv and per_campaign.csv to
logs/validate_cpi_zarr/<ts>/ (latest symlink). Exit code 1 if any check FAILs.

Usage:
    python scripts/validate_cpi_zarr.py --store /path/cpi_gray256_v1.4.0.zarr \\
        --keys cpi_keys.parquet --root /home/vanessa/hulk/cocpit/cpi_data/campaigns
    python scripts/validate_cpi_zarr.py --store ... --keys ... --skip-pixels   # no PNG access
    python scripts/validate_cpi_zarr.py --index-only image_index.parquet        # laptop: tier coverage only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.cpi_images import (  # noqa: E402
    MODEL_MEAN, MODEL_STD, SIZE, png_to_gray256, source_path,
)
from scripts.log_paths import new_run_dir, timestamp  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []   # (check, PASS/FAIL/INFO, detail)


def record(check: str, ok: bool | None, detail: str = "") -> bool:
    status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    RESULTS.append((check, status, detail))
    print(f"  [{status}] {check}  {detail}")
    return bool(ok) if ok is not None else True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path)
    p.add_argument("--keys", type=Path, help="cpi_keys.parquet (archive order)")
    p.add_argument("--root", type=Path, help="raw PNG root (enables the pixel re-check)")
    p.add_argument("--subdir", default="single_imgs_v1.4.0")
    p.add_argument("--l1", type=Path, default=ROOT / "data/out/combined_env_data_L1.parquet")
    p.add_argument("--l2", type=Path, default=ROOT / "data/out/combined_env_data_L2.parquet")
    p.add_argument("--no-tiers", action="store_true", help="skip the L1/L2 key coverage check")
    p.add_argument("--skip-pixels", action="store_true", help="skip the PNG pixel re-check")
    p.add_argument("--sample-per-campaign", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--index-only", type=Path,
                   help="only check L1/L2 key coverage against this image_index.parquet (no zarr needed)")
    p.add_argument("--log-dir", type=Path, default=ROOT / "logs/validate_cpi_zarr")
    return p.parse_args()


# --------------------------------------------------------------------------- checks
def check_tiers(ids: pd.Index, valid: np.ndarray | None, a: argparse.Namespace, partial: bool) -> None:
    from scripts.tier_io import read_tier
    for name, path in (("L1", a.l1), ("L2", a.l2)):
        if not path.exists():
            record(f"tiers: {name} key coverage", None, f"{path} not found; skipped")
            continue
        tier = read_tier(path, columns=["campaign_file_id"])["campaign_file_id"]
        uniq = pd.Index(tier.unique())
        idx = ids.get_indexer(uniq)
        n_missing = int((idx < 0).sum())
        if partial:
            record(f"tiers: {name} key coverage", None,
                   f"subset store: {len(uniq) - n_missing:,} of {len(uniq):,} distinct tier keys present")
            continue
        ok = n_missing == 0
        detail = f"{len(uniq):,} distinct {name} keys, {n_missing} absent from store"
        if ok and valid is not None:
            n_bad = int((~valid[idx]).sum())
            ok = n_bad == 0
            detail += f", {n_bad} present but invalid"
        record(f"tiers: {name} every campaign_file_id has pixels", ok, detail)


def main() -> int:
    a = parse_args()
    ts = timestamp()
    run_dir = new_run_dir(a.log_dir, ts)
    t0 = time.perf_counter()
    per_campaign = pd.DataFrame()
    store_desc = str(a.store or a.index_only)
    attrs: dict = {}

    if a.index_only:
        print(f"index-only mode: {a.index_only}")
        ids = pd.Index(pd.read_parquet(a.index_only, columns=["campaign_file_id"])["campaign_file_id"])
        record("index: campaign_file_id unique", ids.is_unique, f"{len(ids):,} ids")
        if not a.no_tiers:
            check_tiers(ids, None, a, partial=False)
    else:
        if not (a.store and a.keys):
            raise SystemExit("--store and --keys are required (or use --index-only)")
        import zarr
        g = zarr.open_group(str(a.store), mode="r")
        attrs = dict(g.attrs)
        keys = pd.read_parquet(a.keys, columns=["campaign", "filename", "campaign_file_id"])
        img = g["images"]
        n = img.shape[0]
        trial = bool(attrs.get("trial"))

        # 1. layout
        record("layout: images uint8 (N,256,256)", img.dtype == np.uint8 and img.shape == (n, SIZE, SIZE),
               f"dtype {img.dtype}, shape {img.shape}, chunks {img.chunks}, "
               f"codec {attrs.get('codec')}, trial={trial}")
        for name in ("campaign_file_id", "archive_row", "valid"):
            record(f"layout: array '{name}' present with length N", name in g and g[name].shape[0] == n)

        # 2. keys
        ids_arr = g["campaign_file_id"][:]
        rows = g["archive_row"][:]
        ids = pd.Index(ids_arr)
        record("keys: campaign_file_id unique", ids.is_unique)
        record("keys: archive_row strictly increasing", bool((np.diff(rows) > 0).all()))
        expected = keys["campaign_file_id"].to_numpy()[rows]
        record("keys: store ids == keys parquet rows selected by archive_row",
               bool(np.array_equal(ids_arr, expected)))
        if not trial:
            record("keys: full build covers every archive row (archive_row == 0..N-1)",
                   n == len(keys) and bool(np.array_equal(rows, np.arange(len(keys)))),
                   f"store N={n:,}, keys N={len(keys):,}")
        sub = keys.iloc[rows].reset_index(drop=True)
        record("keys: campaign_file_id == campaign + '/' + filename",
               bool((sub["campaign"] + "/" + sub["filename"] == pd.Series(ids_arr)).all()))

        # 3. completeness
        valid = np.asarray(g["valid"][:], dtype=bool) if "valid" in g else None
        if valid is None:
            record("completeness: valid array", False, "missing: build not finalized?")
        else:
            nb = int((~valid).sum())
            record("completeness: every image valid", nb == 0,
                   f"{n - nb:,} valid, {nb} invalid" + (f"; first: {list(ids_arr[~valid][:5])}" if nb else ""))

        # 5. manifest
        mpath = Path(str(a.store) + ".progress") / "manifest.json"
        if mpath.exists():
            man = json.loads(mpath.read_text())
            if "note" in man:
                record("source files: manifest", None, man["note"])
            else:
                miss = sum(v["n_missing"] for v in man.values())
                orph = {k: v["n_orphans"] for k, v in man.items() if v["n_orphans"]}
                record("source files: no key without a file on disk", miss == 0, f"{miss} missing")
                record("source files: orphans (files on disk not in keys)", None,
                       ", ".join(f"{k}: {v}" for k, v in orph.items()) or "none")
        else:
            record("source files: manifest", None, f"{mpath} not found; skipped")

        # 4 + 7. pixels / stats on a per-campaign sample
        rng = np.random.default_rng(a.seed)
        sample_rows = []
        for camp, grp in pd.Series(sub["campaign"]).groupby(sub["campaign"], sort=False):
            pos = grp.index.to_numpy()
            k = min(len(pos), a.sample_per_campaign)
            pick = set(rng.choice(pos, size=k, replace=False).tolist()) | {int(pos[0]), int(pos[-1])}
            sample_rows += [(camp, i) for i in sorted(pick)]
        do_pixels = bool(a.root) and not a.skip_pixels
        if not do_pixels:
            record("pixels: re-check vs source PNG", None, "skipped (no --root or --skip-pixels)")
        stats, mism, zeros = {}, [], []
        for camp, i in sample_rows:
            if valid is not None and not valid[i]:
                continue
            stored = img[i]
            s = stats.setdefault(camp, {"n": 0, "sum": 0.0, "sumsq": 0.0, "mismatch": 0, "checked": 0})
            s["n"] += 1
            x = stored.astype(np.float64) / 255.0
            s["sum"] += x.mean()
            s["sumsq"] += x.std()
            if not stored.any():
                zeros.append(ids_arr[i])
            if do_pixels:
                s["checked"] += 1
                arr, _ = png_to_gray256(source_path(a.root, camp, sub.at[i, "filename"], a.subdir))
                if not np.array_equal(arr, stored):
                    s["mismatch"] += 1
                    mism.append(ids_arr[i])
        record("pixels: no all-zero image among valid sampled rows", not zeros,
               f"{len(zeros)} all-zero" + (f", first: {zeros[:3]}" if zeros else ""))
        if do_pixels:
            tot = sum(s["checked"] for s in stats.values())
            record("pixels: stored == recipe(source PNG), exact", not mism,
                   f"{tot:,} sampled images across {len(stats)} campaigns, {len(mism)} mismatches"
                   + (f", first: {mism[:3]}" if mism else ""))
        per_campaign = pd.DataFrame({
            c: {"sampled": s["n"], "pixel_checked": s["checked"], "mismatches": s["mismatch"],
                "mean_pixel_01": round(s["sum"] / max(s["n"], 1), 4),
                "mean_within_image_std_01": round(s["sumsq"] / max(s["n"], 1), 4)}
            for c, s in stats.items()}).T
        if len(per_campaign):
            pm = float(np.average(per_campaign["mean_pixel_01"], weights=per_campaign["sampled"]))
            record("stats: sample mean pixel vs model Normalize mean", None,
                   f"sample mean {pm:.4f} (model constants: mean {MODEL_MEAN}, std {MODEL_STD}; "
                   "informational, constants come from the training set)")

        # stored size
        nbytes = g["images"].nbytes_stored
        record("size: stored bytes", None,
               f"{nbytes / 1e9:.2f} GB for {n:,} images = {nbytes / n / 1024:.2f} KB/img "
               f"(raw {n * SIZE * SIZE / 1e9:.2f} GB)")

        # 6. tiers
        if not a.no_tiers:
            check_tiers(ids, valid, a, partial=trial)

    # ------------------------------------------------------------------ report
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    pd.DataFrame(RESULTS, columns=["check", "status", "detail"]).to_csv(run_dir / "checks.csv", index=False)
    if len(per_campaign):
        per_campaign.to_csv(run_dir / "per_campaign.csv")
    lines = [f"# CPI image zarr validation ({ts})", "",
             f"Store: `{store_desc}`", f"Result: **{n_pass} passed, {n_fail} failed** "
             f"({len(RESULTS) - n_pass - n_fail} informational); {time.perf_counter() - t0:.0f}s", ""]
    if attrs:
        lines += ["## Store attributes", "```json", json.dumps(attrs, indent=1, default=str), "```", ""]
    lines += ["## Checks", "", "| status | check | detail |", "|---|---|---|"]
    lines += [f"| {s} | {c} | {d.replace('|', '/')} |" for c, s, d in RESULTS]
    if len(per_campaign):
        lines += ["", "## Per-campaign sample", "", "```", per_campaign.to_string(), "```"]
    (run_dir / "validation_report.md").write_text("\n".join(lines) + "\n")
    print(f"\n{n_pass} passed, {n_fail} failed -> {run_dir}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
