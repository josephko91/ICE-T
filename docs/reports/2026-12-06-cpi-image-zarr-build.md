# 2026-12-06 — CPI image zarr store: HPC build and validation

Plan: `docs/plans/2026-12-06-cpi-image-zarr-store.md`. Code: `scripts/build_cpi_zarr.py`,
`scripts/validate_cpi_zarr.py`, `scripts/cpi_images.py` (recipe unchanged), run with
`slurm/build_cpi_zarr.sbatch` at builder commit `0685d91`.

**Result:** all 3,200,351 CPI images packed into a zarr v2 store, with 0 failures. The validator
passed 13 of 13 checks on the cluster, and the L1/L2 tier check passed 3 of 3 on the laptop. The store is 41.37 GB, about 1.9× the 22 GB that the plan estimated
from 10 ARM images (see §3).

## 1. Where things are

| What | Path (cluster `xcite`) |
|---|---|
| Store | `data/cpi_zarr/cpi_gray256_v1.4.0.zarr` (50,006 chunk files; built at `/home/jko/cpi_zarr/`, moved into the repo's gitignored `data/` on 2026-12-08) |
| Build progress, summaries, manifest | `data/cpi_zarr/cpi_gray256_v1.4.0.zarr.progress/` |
| Key-to-row index | `data/cpi_zarr/cpi_gray256_v1.4.0.zarr/image_index.parquet` (43.8 MB) |
| Validation report | `logs/validate_cpi_zarr/20261206_234604/validation_report.md` |
| Job logs | `logs/slurm/cpi_zarr_23501.out` (trial), `logs/slurm/cpi_zarr_23504.out` (full) |
| Source PNGs | `/home/vanessa/hulk/cocpit/cpi_data/campaigns/<CAMPAIGN>/single_imgs_v1.4.0` |
| Keys | `data/out/cpi_keys.parquet` (3,200,351 rows) |

## 2. Environment

- **Node:** partition `a100` (node `dgx-a100`, 2 × 64 cores, 2 threads per core, 1 TB RAM), account
  `doe`, QOS `normal`, no GPU requested. Slurm allocates whole cores, so `--cpus-per-task=128` means
  64 physical cores.
- **Storage:** `/home` is a 60 TB ext4 disk on the login node `xcitemain`, NFS-mounted on the
  compute nodes (the server runs 8 `nfsd` threads). The cluster has no `/scratch`, so the trial store
  went to `/home/jko/cpi_zarr_trial/` too.
- **Conda:** env `cpi-zarr` at `/home/jko/miniforge/envs/cpi-zarr`, from conda-forge. Versions:
  Python 3.11, zarr 2.18.7, numcodecs 0.15.2, Pillow 13.0.0, numpy 2.4.6, pandas 3.1.2, pyarrow 26.0.1.
  Miniconda3's conda (23.9) has a broken libmamba solver here, so miniforge was used instead.
- **sbatch edits (CONFIG block only):** partition, account and QOS; 128 CPUs; 24 h walltime;
  `KEYS`/`OUT` defaults; conda activation (wrapped in `set +u`); log path under `logs/slurm/`. Also
  added `mkdir -p "$(dirname "$OUT")"`. Without it, `df` on a missing parent directory aborts the
  script under `pipefail`. The first two full submissions (23502, 23503) failed that way within 1 s.
  The second failure came from the compute node's stale NFS cache of the directory, after it had
  already been created on the login node.

## 3. Trial (job 23501, `--trial 20000`)

The trial took 20,000 rows evenly spaced over the archive, so each campaign appears in proportion
to its full size. 64 CPUs.

- **Speed:** 1,267 img/s.
- **Failures and formats:** 0 failed; every source was `RGB 1000x1000`.
- **Validator:** 11 of 11 checks passed (2,412 images checked against the recipe, 0 mismatches).
- **Size:** 12.79 KB/img, projecting 41.9 GB for the full set.
- **CPU efficiency:** `seff` reported 13%, but that covers the whole job, mostly single-threaded
  setup and validation. The 16 s build phase alone used about 93% of its CPU.

**Why the size is twice the plan's estimate:** the 6.7 KB/img figure was measured only on ARM, which
is among the most compressible campaigns (7.8 KB/img in the trial, 6.6 in the full build).
CRYSTAL_FACE_UND, 51% of all images, comes in at 12.6 KB/img. Six campaigns are at 19–27 KB/img.
Multiplying each campaign's trial KB/img by its full count gives the same projection (40.9 GB), so
the extra size comes from the campaign mix, not from the trial's sampling. The final full build
came in at 41.37 GB.

**Zstd level 19 vs 10:** to see whether level 19 was worth it, the trial chunks were re-encoded on
the login node (Delta filter kept, lossless round trip):

| | Level 10 (used) | Level 19 |
|---|---|---|
| Size per image | 12.79 KB | 11.75 KB (−8.1%; −6% for MPACE up to −11% for ARM/MACPEX) |
| Encode time | 2.85 ms/img | 32.95 ms/img |
| Decode time | 0.32 ms/img | 0.33 ms/img |
| Read one 64-image chunk | 20.3 ms | 21.0 ms |

Level 19 would have saved about 3.4 GB and added about 60% to the build time. Level 10 was kept.
The plan's ~1.5 ms/img encode estimate for level 19 does not hold for these 4 MiB, 64-image chunks.

## 4. Full build (job 23504)

128 CPUs (64 physical cores).

| | |
|---|---|
| Images | 3,200,351 stored, 3,200,351 valid, **0 failed** (`failures.csv` has only its header) |
| Source formats | `RGB 1000x1000`: 3,200,351 |
| Build time | 2,191 s at 1,461 img/s. The job took 38 min 36 s in total, including setup and an 82 s validation |
| Size | 41,367,348,139 bytes = **12.62 KB/img** (209.74 GB uncompressed). `du` shows 39 G (GiB) |
| CPU | `seff` 38.5%. Peak memory 6.55 GB of 48 GB |

**Speed was limited by reads, not CPU.** Doubling the CPUs from the trial gave only about 15% more
throughput (1,267 → about 1,460 img/s). During the run the NFS server showed about 11% I/O wait with
its `nfsd` threads busy, and the job's CPU efficiency was only 38%. The plan estimated 9.5 CPU-ms per
image. The workers' ~80–114 ms per image in `per_campaign.csv` is the time from start to finish of
each image, so it includes waiting on NFS reads and sharing cores between threads. It is not pure
CPU time. More cores or a job array would not help. Raising the NFS server's thread count (needs
root) or staging the PNGs onto a node-local disk would.

Per campaign (`per_campaign.csv`; image counts are rounded to whole 64-image blocks, so they differ
slightly from the key counts):

| Campaign | Images | KB/img | GB |
|---|---|---|---|
| CRYSTAL_FACE_UND | 1,617,856 | 12.63 | 20.92 |
| ISDAC | 505,792 | 7.71 | 4.00 |
| MC3E | 187,584 | 23.50 | 4.51 |
| ARM | 295,680 | 6.58 | 1.99 |
| AIRS_II | 92,224 | 18.93 | 1.79 |
| MIDCIX | 90,752 | 19.95 | 1.85 |
| ATTREX | 129,152 | 10.68 | 1.41 |
| CRYSTAL_FACE_NASA | 78,144 | 14.97 | 1.20 |
| ICE_L | 46,208 | 24.90 | 1.18 |
| IPHEX | 40,704 | 26.67 | 1.11 |
| MPACE | 35,999 | 23.60 | 0.87 |
| MACPEX | 80,256 | 6.54 | 0.54 |

**Manifest (keys vs files on disk):** every campaign has 0 keys without a file. There is one
orphan, a file on disk with no key: ICE_L `2007_1116_191702_830_43.png`. The plan expected it, and
it is informational only.

## 5. Validation (`logs/validate_cpi_zarr/20261206_234604/`)

13 passed, 0 failed, 3 informational:

- **Layout:** uint8 `(3200351, 256, 256)`, chunks `(64, 256, 256)`, codec Zstd 10 with a Delta
  filter. The `campaign_file_id`, `archive_row` and `valid` arrays all have length N.
- **Keys:** `campaign_file_id` is unique, `archive_row` is strictly increasing, the store's ids
  equal the keys parquet, `archive_row` covers 0..N−1, and every id is `campaign + '/' + filename`.
- **Completeness:** all 3,200,351 images are valid, and no key is missing its file.
- **Pixels:** 2,424 sampled images (202 per campaign, 12 campaigns) were re-run through the recipe
  from their source PNGs and match exactly. None of the sampled images is all zeros.
- **Spot check during the run:** 40 randomly chosen finished images matched the recipe exactly.
- **Brightness (informational):** the sample's mean pixel is 0.3757, against the model's Normalize
  mean of 0.3318. Per campaign it ranges from 0.255 (ICE_L) to 0.544 (ISDAC). The model's constants
  come from its own training set, so this is not a failure.

## 6. Zip for Zenodo (2026-12-08)

Zenodo allows at most 100 files per record, so the store was packed into one uncompressed zip:
`data/cpi_zarr/cpi_gray256_v1.4.0.zarr.zip`, 41,438,480,652 bytes, MD5
`4f56d90b4f9bdf9004c67a885a4dab55` (in `.zip.md5` next to it). It holds the store's 50,083
files unchanged, keys at the zip root, so zarr v2 opens the `.zip` path directly as a `ZipStore`
(`zarr.open_group(...zip)` or `CpiImageStore(...zip)`). Built in 218 s with Python `zipfile`
(`ZIP_STORED`, Zip64) on the login node.

**Checked against the store:** same file list and sizes; every member stored uncompressed; CRC
check over every byte OK; attributes, `campaign_file_id`, `archive_row` and `valid` identical;
500 random images and the last row identical. A dataset `README.md` for the Zenodo record sits
next to the zip. Logs: `logs/zip_cpi_zarr/`.

## 7. Remaining steps

1. ~~Laptop tier check.~~ **Done 2026-12-07:** with the `.progress/` folder and `image_index.parquet`
   copied to the laptop (`data/out/cpi_zarr/`), `python scripts/validate_cpi_zarr.py --index-only`
   passed 3 of 3 checks: 3,200,351 unique ids; all 2,997,443 distinct L1 keys and all 1,828,034
   distinct L2 keys have pixels in the store (0 absent). Laptop log:
   `logs/validate_cpi_zarr/20261207_165858/`. (It was skipped on the cluster with `--no-tiers`,
   because L1/L2 are not there.)
2. Keep the store on xcite in `~/ICE-T/data/cpi_zarr/`. Read it with `scripts/cpi_images.py::CpiImageStore`
   (zarr<3).
3. Optional: recompute embeddings for a sample with the SSL checkpoint, to confirm that the v1.4.0
   PNGs are the images the model was trained on.
4. ~~Delete the trial store.~~ **Done 2026-12-08:** `/home/jko/cpi_zarr_trial/` (252 MB, 20,000 images) removed.
