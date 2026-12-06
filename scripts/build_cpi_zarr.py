#!/usr/bin/env python3
"""
Build the CPI image zarr (v2) store: gray 256x256, keyed by campaign_file_id
============================================================================
Converts the raw CPI PNGs (``<root>/<CAMPAIGN>/single_imgs_v1.4.0/<filename>``)
into one zarr v2 array in the exact form the SSL model v3 was trained on (see
scripts/cpi_images.py for the recipe and layout; plan in
docs/plans/2026-12-06-cpi-image-zarr-store.md).

Row order is the order of ``--keys`` (``cpi_keys.parquet`` from
scripts/export_cpi_keys.py = the SSL-v3 embeddings archive row order), so zarr
index i == archive row i for a full build.

Design
  * Blocks of ``--chunk`` (64) images are chunk-aligned and disjoint, so worker
    processes write whole chunks with no locking.
  * Only the main process appends progress records (one JSON line per finished
    block) to ``<out>.progress/``. A killed/timed-out job is resumed by running
    the same command again: finished blocks are skipped.
  * An unreadable/missing PNG never aborts the build: its row stays zero, it is
    recorded in the progress log, and ``valid`` is False for it (ssl_cpi's own
    preprocessing silently skipped such files). ``--retry-failed`` re-attempts them.
  * The same run also surveys source formats (PIL mode + size) and per-block
    compressed bytes, summarised per campaign in ``build_summary.json``.

Typical use (single node, all cores):
    python scripts/build_cpi_zarr.py --keys cpi_keys.parquet \\
        --root /home/vanessa/hulk/cocpit/cpi_data/campaigns \\
        --out /path/to/cpi_gray256_v1.4.0.zarr --workers 32
Trial on ~20k images spread evenly over all campaigns:
    python scripts/build_cpi_zarr.py ... --trial 20000 --out /scratch/trial.zarr
SLURM-array mode (only if one node is not enough):
    python scripts/build_cpi_zarr.py ... --setup-only            # once
    python scripts/build_cpi_zarr.py ... --block-range A:B       # per task (block indices)
    python scripts/build_cpi_zarr.py ... --finalize-only         # once, after all tasks

Needs: numpy, pandas, pyarrow, Pillow, zarr<3 (v2), numcodecs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.cpi_images import (  # noqa: E402
    IMG_SUBDIR, RECIPE, SIZE, library_versions, png_to_gray256, source_path,
)

KEY_COLS = ["campaign", "filename", "campaign_file_id"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keys", type=Path, required=True, help="cpi_keys.parquet (archive order)")
    p.add_argument("--root", type=Path, required=True,
                   help="dir holding <CAMPAIGN>/single_imgs_v1.4.0/ (e.g. .../cpi_data/campaigns)")
    p.add_argument("--out", type=Path, required=True, help="output zarr store directory")
    p.add_argument("--subdir", default=IMG_SUBDIR, help="per-campaign image subdirectory")
    p.add_argument("--workers", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    p.add_argument("--chunk", type=int, default=64, help="images per zarr chunk")
    p.add_argument("--zstd-level", type=int, default=10)
    p.add_argument("--no-delta", action="store_true", help="plain Zstd (no Delta filter)")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--limit", type=int, help="only the first N archive rows (smoke test)")
    sel.add_argument("--trial", type=int,
                     help="N archive rows spread evenly over all campaigns (trial/benchmark store)")
    p.add_argument("--block-range", help="A:B restrict to block indices [A,B) (array mode; skips finalize)")
    p.add_argument("--setup-only", action="store_true", help="create the store + manifest, then exit")
    p.add_argument("--finalize-only", action="store_true", help="only merge progress -> valid/summary")
    p.add_argument("--retry-failed", action="store_true",
                   help="re-process blocks that previously had failed images")
    return p.parse_args()


# --------------------------------------------------------------------------- keys / setup
def load_keys(a: argparse.Namespace) -> pd.DataFrame:
    keys = pd.read_parquet(a.keys, columns=KEY_COLS)
    if not keys["campaign_file_id"].is_unique:
        raise SystemExit("campaign_file_id is not unique in --keys")
    if not (keys["campaign"] + "/" + keys["filename"] == keys["campaign_file_id"]).all():
        raise SystemExit("campaign_file_id != campaign + '/' + filename for some rows")
    keys["archive_row"] = np.arange(len(keys), dtype=np.int64)
    if a.trial:
        sel = np.unique(np.linspace(0, len(keys) - 1, a.trial).round().astype(np.int64))
        keys = keys.iloc[sel]
    elif a.limit:
        keys = keys.iloc[: a.limit]
    return keys.reset_index(drop=True)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def progress_dir(out: Path) -> Path:
    return out.with_name(out.name + ".progress")


def setup_store(a: argparse.Namespace, keys: pd.DataFrame) -> None:
    """Create the store (idempotent; refuses to touch an existing one with different shape/keys)."""
    import zarr
    from numcodecs import Delta, VLenUTF8, Zstd

    if not zarr.__version__.startswith("2."):
        raise SystemExit(f"zarr<3 (v2 format) required; found {zarr.__version__}")
    n = len(keys)
    g = zarr.open_group(str(a.out), mode="a")
    ids = keys["campaign_file_id"].to_numpy(dtype=object)

    if "images" in g:
        img = g["images"]
        if img.shape != (n, SIZE, SIZE) or img.chunks[0] != a.chunk:
            raise SystemExit(f"existing store has shape {img.shape}/chunks {img.chunks}, "
                             f"this run wants N={n}/chunk={a.chunk}; use a new --out")
        if not np.array_equal(g["campaign_file_id"][:], ids):
            raise SystemExit("existing store's campaign_file_id does not match --keys; use a new --out")
        print(f"store exists, resuming: {a.out}")
        return

    filters = None if a.no_delta else [Delta(dtype="u1")]
    g.create_dataset("images", shape=(n, SIZE, SIZE), chunks=(a.chunk, SIZE, SIZE), dtype="u1",
                     filters=filters, compressor=Zstd(level=a.zstd_level), fill_value=0)
    g.create_dataset("campaign_file_id", data=ids, dtype=object, object_codec=VLenUTF8(),
                     chunks=(100_000,))
    g.create_dataset("archive_row", data=keys["archive_row"].to_numpy(), chunks=(1_000_000,))
    pd.DataFrame({"campaign_file_id": keys["campaign_file_id"],
                  "zarr_index": np.arange(n, dtype=np.int64),
                  "archive_row": keys["archive_row"]}).to_parquet(a.out / "image_index.parquet",
                                                                  index=False)
    g.attrs.update({
        "recipe": RECIPE,
        "model_input_after_load": "Resize(224, bicubic) -> CenterCrop(224) -> /255 -> Normalize(0.3318, 0.2567)",
        "source_root": str(a.root), "source_subdir": a.subdir,
        "n_images": n, "chunk_images": a.chunk,
        "codec": ("zstd%d" % a.zstd_level) + ("" if a.no_delta else "+delta(u1)"),
        "trial": bool(a.trial or a.limit),
        "versions": library_versions(), "builder_git_commit": git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    print(f"created store: {a.out}  images {(n, SIZE, SIZE)} chunks {(a.chunk, SIZE, SIZE)} "
          f"codec={g.attrs['codec']}")


def write_manifest(a: argparse.Namespace, keys: pd.DataFrame) -> None:
    """One listdir per campaign: files on disk vs keys (orphans / missing). Not meaningful for subsets."""
    pdir = progress_dir(a.out)
    pdir.mkdir(parents=True, exist_ok=True)
    if a.trial or a.limit:
        (pdir / "manifest.json").write_text(json.dumps({"note": "subset build: orphan check skipped"}))
        return
    manifest = {}
    for camp, sub in keys.groupby("campaign", sort=False):
        d = Path(source_path(a.root, camp, "", a.subdir))
        if not d.is_dir():
            raise SystemExit(f"missing source directory for {camp}: {d}")
        on_disk = set(os.listdir(d))
        want = set(sub["filename"])
        orphans, missing = sorted(on_disk - want), sorted(want - on_disk)
        manifest[camp] = {"n_keys": len(want), "n_on_disk": len(on_disk),
                          "n_orphans": len(orphans), "orphans_first50": orphans[:50],
                          "n_missing": len(missing), "missing_first50": missing[:50]}
        print(f"  {camp:20s} keys {len(want):>9,}  on disk {len(on_disk):>9,}  "
              f"orphans {len(orphans)}  missing {len(missing)}")
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=1))


# --------------------------------------------------------------------------- progress
def read_progress(out: Path) -> dict[int, dict]:
    """All block records from every progress file; the latest record per block wins."""
    recs: dict[int, dict] = {}
    pdir = progress_dir(out)
    for f in sorted(pdir.glob("blocks_*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["block"] not in recs or r["ts"] >= recs[r["block"]]["ts"]:
                recs[r["block"]] = r
    return recs


# --------------------------------------------------------------------------- workers
_W: dict = {}


def _init_worker(out: str) -> None:
    import numcodecs
    import zarr
    numcodecs.blosc.use_threads = False
    _W["images"] = zarr.open_group(out, mode="r+")["images"]


def _do_block(task: tuple) -> dict:
    b, s, e, items = task
    t0 = time.perf_counter()
    buf = np.zeros((e - s, SIZE, SIZE), dtype=np.uint8)
    failed, fmts = [], Counter()
    for j, (i, path) in enumerate(items):
        try:
            arr, info = png_to_gray256(path)
            buf[j] = arr
            fmts[info] += 1
        except Exception as err:   # noqa: BLE001 - any bad file is recorded, never fatal
            failed.append([int(i), f"{type(err).__name__}: {err}"])
    _W["images"][s:e] = buf        # one whole, chunk-aligned write
    return {"block": b, "start": s, "n": e - s, "failed": failed, "formats": dict(fmts),
            "secs": round(time.perf_counter() - t0, 4)}


def run_blocks(a: argparse.Namespace, keys: pd.DataFrame) -> None:
    n = len(keys)
    n_blocks = math.ceil(n / a.chunk)
    lo, hi = 0, n_blocks
    tag = "all"
    if a.block_range:
        lo, hi = (int(x) for x in a.block_range.split(":"))
        hi = min(hi, n_blocks)
        tag = f"{lo}_{hi}"
    recs = read_progress(a.out)
    done = {b for b, r in recs.items() if not (a.retry_failed and r["failed"])}
    todo = [b for b in range(lo, hi) if b not in done]
    print(f"blocks: range [{lo},{hi}) of {n_blocks}; already done {hi - lo - len(todo)}; "
          f"to do {len(todo)}  (workers={a.workers})")
    if not todo:
        return

    camp = keys["campaign"].to_numpy()
    fname = keys["filename"].to_numpy()

    def tasks():
        for b in todo:
            s, e = b * a.chunk, min((b + 1) * a.chunk, n)
            yield (b, s, e, [(i, source_path(a.root, camp[i], fname[i], a.subdir))
                             for i in range(s, e)])

    progress_dir(a.out).mkdir(parents=True, exist_ok=True)
    pfile = progress_dir(a.out) / f"blocks_{tag}.jsonl"
    t0, n_img, n_fail = time.perf_counter(), 0, 0
    # fork inherits nothing heavy (tasks carry their own paths); spawn also works.
    ctx = get_context("fork" if "fork" in __import__("multiprocessing").get_all_start_methods()
                      else "spawn")
    with ctx.Pool(a.workers, initializer=_init_worker, initargs=(str(a.out),)) as pool, \
            open(pfile, "a") as fh:
        for k, r in enumerate(pool.imap_unordered(_do_block, tasks(), chunksize=1), 1):
            try:
                r["stored_bytes"] = os.path.getsize(a.out / "images" / f"{r['block']}.0.0")
            except OSError:
                r["stored_bytes"] = None
            r["ts"] = time.time()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            n_img += r["n"]
            n_fail += len(r["failed"])
            if k % 100 == 0 or k == len(todo):
                el = time.perf_counter() - t0
                rate = n_img / el
                print(f"  {k}/{len(todo)} blocks  {n_img:,} imgs  {rate:,.0f} img/s  "
                      f"failed {n_fail}  ETA {(len(todo) - k) * a.chunk / rate / 60:.1f} min", flush=True)
    print(f"done: {n_img:,} images in {time.perf_counter() - t0:.0f}s, {n_fail} failed")


# --------------------------------------------------------------------------- finalize
def finalize(a: argparse.Namespace, keys: pd.DataFrame) -> int:
    import zarr
    n = len(keys)
    n_blocks = math.ceil(n / a.chunk)
    recs = read_progress(a.out)
    missing = [b for b in range(n_blocks) if b not in recs]
    if missing:
        print(f"ERROR: {len(missing)} of {n_blocks} blocks have no progress record "
              f"(first: {missing[:5]}); rerun the build, then finalize", file=sys.stderr)
        return 2

    valid = np.ones(n, dtype=bool)
    failures, formats = [], Counter()
    rows = []
    for b in range(n_blocks):
        r = recs[b]
        for i, err in r["failed"]:
            valid[i] = False
            failures.append({"zarr_index": i, "campaign_file_id": keys.at[i, "campaign_file_id"],
                             "error": err})
        formats.update(r["formats"])
        rows.append({"campaign": keys.at[r["start"], "campaign"], "n": r["n"],
                     "stored_bytes": r["stored_bytes"], "secs": r["secs"],
                     "n_failed": len(r["failed"])})
    g = zarr.open_group(str(a.out), mode="r+")
    g.create_dataset("valid", data=valid, chunks=(100_000,), overwrite=True)

    pdir = progress_dir(a.out)
    pd.DataFrame(failures, columns=["zarr_index", "campaign_file_id", "error"]).to_csv(
        pdir / "failures.csv", index=False)
    per = pd.DataFrame(rows).groupby("campaign", sort=False).agg(
        images=("n", "sum"), stored_bytes=("stored_bytes", "sum"),
        worker_secs=("secs", "sum"), failed=("n_failed", "sum"))
    per["kb_per_img"] = (per["stored_bytes"] / per["images"] / 1024).round(2)
    per["ms_per_img"] = (per["worker_secs"] / per["images"] * 1000).round(2)
    per.to_csv(pdir / "per_campaign.csv")
    summary = {"n_images": n, "n_valid": int(valid.sum()), "n_failed": int((~valid).sum()),
               "stored_bytes": int(sum(x["stored_bytes"] or 0 for x in rows)),
               "kb_per_img": round(sum(x["stored_bytes"] or 0 for x in rows) / n / 1024, 2),
               "projected_total_gb_if_full": round(sum(x["stored_bytes"] or 0 for x in rows)
                                                   / n * 3_200_351 / 1e9, 1),
               "source_formats": dict(formats), "worker_cpu_secs": round(sum(x["secs"] for x in rows), 1)}
    (pdir / "build_summary.json").write_text(json.dumps(summary, indent=1))
    g.attrs.update({"n_valid": summary["n_valid"], "n_failed": summary["n_failed"],
                    "finalized_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print("\nper-campaign:\n" + per.to_string())
    print("\nsummary:\n" + json.dumps(summary, indent=1))
    return 0


def main() -> int:
    a = parse_args()
    a.out = a.out.resolve()
    keys = load_keys(a)
    print(f"keys: {len(keys):,} rows, {keys['campaign'].nunique()} campaigns"
          + ("  [TRIAL/LIMIT subset]" if (a.trial or a.limit) else ""))
    if not a.finalize_only:
        if a.block_range and not a.out.exists():
            raise SystemExit("--block-range needs an existing store: run --setup-only first")
        if not a.block_range:
            setup_store(a, keys)
            write_manifest(a, keys)
        if a.setup_only:
            return 0
        run_blocks(a, keys)
        if a.block_range:
            return 0
    return finalize(a, keys)


if __name__ == "__main__":
    sys.exit(main())
