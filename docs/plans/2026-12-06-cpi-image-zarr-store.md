# Plan: CPI image zarr store (gray 256x256, keyed by `campaign_file_id`)

## Context
The L1/L2 parquets now carry the SSL-model-v3 embeddings and `campaign_file_id` (`<CAMPAIGN>/<filename>`, unique).
The raw CPI images (3.2M PNGs, 12 campaigns, `single_imgs_v1.4.0` dirs on a remote machine/HPC) are not available
alongside them. Goal: one zarr v2 store of the images, in the **exact form the SSL model was trained on**, addressable by the
same `campaign_file_id`, so any parquet row can be joined to its pixels.

## Settled decisions (from discussion)
- **Format: zarr v2** (`zarr<3`, legacy compatibility). No sharding in v2 -> several images per chunk.
- **Pixels match ssl_cpi training data** (github.com/harihp12/ssl_cpi `preprocessing/preprocess_cpi_data.py`):
  `Image.open(p).resize((256,256)).convert('L')`, stored as uint8 `(N,256,256)`. No normalization, no float.
  Default PIL resize = bicubic (Pillow >= 7). The model's own later steps (`Resize(224,bicubic)`, `CenterCrop(224)`,
  `ToTensor`, `Normalize(0.3318, 0.2567)`) are applied at read time, not stored. Model: ViT-small, patch 16, `in_chans=1`.
- Source PNGs are 1000x1000 RGB (verified on 130 local ARM images only); channels are NOT identical (blue-tinted colormap),
  so the gray conversion is a real reduction, justified by how the model was trained.
- **Order = archive row order** of `data/raw/SSL-Model-v3/cpi3m_campaign_cls_head_features_compressed.parquet`
  (grouped by campaign, filename-sorted; N = 3,200,351). Zarr index i == archive row i == `arrow_row` used by
  `scripts/build_data_tiers.py::map_l1_to_archive`.
- **Compression: Delta('u1') filter + Zstd(10)**, chunks `(64,256,256)`. Measured (zarr 2.18.7 / numcodecs 0.15.2, 10 ARM images):
  6.7 KB/img -> **~22 GB** total (raw 209.7 GB). Plain Zstd(10) 8.9 KB/img -> ~29 GB (faster random reads);
  Delta+LZMA 16.6 GB (slow decode). Blosc-lz4 (zarr default) is bad here: 52.6 GB. Estimates are +-30% (ARM-only sample).
  **Actual (2026-12-06 full build): 12.62 KB/img -> 41.37 GB**; ARM is among the most compressible campaigns, see
  `docs/reports/2026-12-06-cpi-image-zarr-build.md`.
- **Build on HPC, single node first** (all cores, process pool); SLURM array only if the trial shows I/O-bound or walltime-bound.
  CPU cost measured 9.5 ms/img (4.5 decode + 4.9 resize/L + 0.16 encode) = ~8.4 CPU-hours total; ~405 GB of PNG to read.

## Store layout: `cpi_gray256_v1.4.0.zarr`
| Node | Spec |
|---|---|
| `images` | uint8 `(3200351,256,256)`, chunks `(64,256,256)`, filters `[Delta('u1')]`, compressor `Zstd(10)`, fill 0 (~50,000 chunk files) |
| `campaign_file_id` | vlen-utf8 `(N,)` — the key, identical to the parquet column |
| `valid` | bool `(N,)`, False where the PNG was missing/unreadable |
| attrs | recipe string, Pillow/numpy/zarr/numcodecs versions, source root, N, build date, git commit of the builder |
| sidecar `image_index.parquet` | `campaign_file_id`, `zarr_index` (fast key lookup without opening zarr) |

No column is added to L1/L2: the join is on `campaign_file_id` (reader maps key -> index).

## Components (new files)
| File | Runs on | Role |
|---|---|---|
| `scripts/export_cpi_keys.py` | laptop | Read archive cols `campaign, filename, campaign_file_id` (reuse `scripts/tier_io.py::EMBEDDINGS_PATH`), assert unique and `== campaign+"/"+filename`, write `cpi_keys.parquet` (archive order) to copy to HPC |
| `scripts/build_cpi_zarr.py` | HPC | setup + parallel fill + finalize (below) |
| `slurm/build_cpi_zarr.sbatch` | HPC | 1 node, `--cpus-per-task=32`, `--mem=48G`, `--time=04:00:00`, `OMP_NUM_THREADS=1`; runs build then validate |
| `scripts/validate_cpi_zarr.py` | HPC then laptop | checks below; writes `logs/validate_cpi_zarr/<ts>/` + `latest` via `scripts/log_paths.py` |
| `scripts/cpi_images.py` | anywhere | `open_store(path)`, `get_images(ids)` (key -> index via `image_index.parquet`), `to_model_input(arr)` (Resize 224 bicubic + Normalize) |
| docs | repo | `CLAUDE.md` file table row + "Data tiers" note on the image store; the report `docs/reports/<date>-cpi-image-zarr-validation.md` after the real run |

### `build_cpi_zarr.py` logic
```
args: --keys --root /home/vanessa/hulk/cocpit/cpi_data/campaigns --out --workers --chunk 64 --limit N --block-range a:b
path_i = f"{root}/{campaign_i}/single_imgs_v1.4.0/{filename_i}"
setup (idempotent): create store/arrays/attrs/image_index.parquet if missing; never mode='w' on an existing store
manifest: one listdir per campaign (not per worker) -> log orphans (files not in keys; expect ICE_L: 1) and missing files
resume: skip blocks listed in progress.jsonl
fill: Pool(workers).imap_unordered(do_block, blocks); main process is the ONLY writer of progress.jsonl
do_block(s,e): buf=zeros((e-s,256,256),u1); for each i: try buf[j]=asarray(Image.open(p).resize((256,256)).convert('L'))
               except -> record (i, err), leave zeros;   images[s:e]=buf   # whole, chunk-aligned write
finalize: build `valid` from the log, write failures.csv, final attrs (n_valid, n_failed, elapsed)
```
Safety: blocks are chunk-aligned and disjoint (no locks); in-worker codec threads off (`numcodecs.blosc.use_threads=False`,
`OMP_NUM_THREADS=1`); same pinned Pillow for all workers; failures are logged, not retried in the hot loop; killed job = resubmit.

## Execution order
1. Laptop: `export_cpi_keys.py`; write builder/validator/reader/sbatch; unit-test the recipe locally on the 10 ARM images
   (`/Users/josephko/research/cocpit/cpi_data/ARM/single_imgs_v1.4.0/`, key = `ARM/<filename>`) incl. a mini end-to-end build into the scratchpad.
2. HPC trial: `--limit 20000`; record ms/img, CPU utilisation, throughput. Decide single-node vs `--block-range` array.
   Run a header survey (size/mode of every file) to confirm 1000x1000 RGB PNG everywhere (flag P/RGBA: `resize` on palette images is nearest-neighbour).
3. HPC full run (resumable); then validate; copy the ~22 GB store to persistent storage if built on scratch.
4. Write the validation report to `docs/reports/`; update `CLAUDE.md`.

## Validation (`validate_cpi_zarr.py`; exit 1 on any failure)
- Store `campaign_file_id` == archive keys, same order, no gaps; `valid.sum() == N` (or listed failures); orphan list reported.
- Key set equals L1/L2 `campaign_file_id` sets (read via `scripts/tier_io.py::read_tier`, columns only) -> every tier row has pixels.
- 200 random images per campaign: redo the recipe from the PNG, `np.array_equal` vs store; plus first/last per campaign.
- Per-campaign pixel mean/std vs the 0.3318 / 0.2567 normalization constants (sanity, not a pass/fail on equality).
- Optional full checksum vs re-read of all PNGs (405 GB re-read; off by default).
- Strongest (needs `checkpoint.pth`): recompute `cls_features` for a sample via the ssl_cpi extract transforms and compare with the archive.

## Risks / open items
- **Unconfirmed:** the remote v1.4.0 PNGs are the images the 3M embeddings were computed from (local v0.0.0 images are tiny native crops). Only the checkpoint recompute proves it.
- Pillow version used for the original preprocessing is unknown; a different version can shift pixels by a level or two. Pin and record ours.
- HPC filesystem type, cores/node, walltime, and whether the PNGs are on the cluster FS are unknown; the trial run resolves them (if a copy is needed it will cost more than the build).
- Size estimate is from 10 ARM images; CRYSTAL_FACE_UND is 50% of the data and unsampled. The trial run should also measure compressed KB/img on a spread of campaigns.
- ICE_L has 1 extra remote file (46,237 vs 46,236 archive rows): likely an image ssl_cpi's `except: pass` skipped; confirm by opening it.
- Scratch purge policies: final store must end up on persistent storage; check inode quota (~50k files).

## Verification (end-to-end)
Local mini build on the 10 ARM images passes the recipe + round-trip checks; HPC trial (`--limit 20000`) passes the same validator; full run passes all checks above and `validate_cpi_zarr.py` exits 0; `cpi_images.get_images(["ARM/2000_0309_203354_134_24.png"])` returns a `(1,256,256)` uint8 array equal to the recipe applied to that PNG.

---

## Status (2026-12-06): laptop phase DONE, HPC phase pending

Written (all uncommitted at the time of writing): `scripts/export_cpi_keys.py`, `scripts/build_cpi_zarr.py`,
`scripts/validate_cpi_zarr.py`, `scripts/cpi_images.py`, `slurm/build_cpi_zarr.sbatch`, `slurm/requirements-cpi-zarr.txt`,
`scripts/tests/test_cpi_zarr.py`, `CLAUDE.md` file-table row. Generated (gitignored): `data/out/cpi_keys.parquet` (32.6 MB, 3,200,351 rows, 12 campaigns).

Laptop verification (zarr 2.18.7, numcodecs 0.15.2):
- `pytest scripts/tests/test_cpi_zarr.py` 6/6 pass on synthetic PNGs: build + exact recipe round-trip, reader order/KeyError/model input,
  missing + corrupt files recorded not fatal, array mode + resume (incl. refusing to finalize an incomplete build, refusing a different
  chunking), validator detects a tampered image, `--trial` subset. Skipped automatically in the repo's `cpi-thermo` env (no zarr).
- Real mini build on the 10 local ARM PNGs: 10/10 valid, stored image == recipe(PNG) exactly, **6.66 KB/img** (matches the 6.7 KB benchmark),
  source format survey `RGB 1000x1000` x10, projected full store **21.8 GB**. Real L1/L2 `campaign_file_id` coverage path works
  (8 of these 10 ARM images are in L1, 2 in L2).
- Pillow 12.2.0 vs 13.0.0: recipe output bit-identical on those 10 images (reduces, but does not remove, the Pillow-version caveat).
- Not implemented yet: the optional SSL-checkpoint embedding recompute check (needs `checkpoint.pth` + ssl_cpi code).

## HPC runbook (what to do next)

1. **Find out and note**: cores per node, partitions/account, walltime limit, filesystem type of the PNG location and of the output
   location, whether `/home/vanessa/hulk/cocpit/cpi_data/campaigns` is mounted on the cluster, free space/inode quota (~25 GB, ~50k files).
2. **Copy to the HPC**: `scripts/` and `slurm/` from this repo (git or `rsync -av scripts slurm user@hpc:~/ICE-T/`) and
   `data/out/cpi_keys.parquet` -> `~/ICE-T/cpi_keys.parquet`.
3. **Environment**: `python -m venv ~/cpi-zarr && source ~/cpi-zarr/bin/activate && pip install -r slurm/requirements-cpi-zarr.txt`
   (zarr must be <3). Uncomment/adapt the activate line in the sbatch CONFIG block; set `REPO`, `KEYS`, `IMG_ROOT`, `OUT`.
4. **Trial** (~20k images spread over all campaigns; use a throw-away `OUT`):
   `EXTRA_ARGS="--trial 20000" OUT=/scratch/$USER/cpi_trial.zarr sbatch slurm/build_cpi_zarr.sbatch`
   Read `<OUT>.progress/build_summary.json` + `per_campaign.csv` and `seff <jobid>`. Decide:
   - `source_formats`: must be only `RGB 1000x1000` (anything else = stop and tell me: palette/RGBA images resize differently).
   - `failed` should be 0; `kb_per_img` per campaign -> `projected_total_gb_if_full` (expect ~20-30 GB).
   - throughput (img/s in the log): full run takes ~3.2M / rate. If CPU efficiency < ~70% the job is I/O-bound: keep one node but
     raise `--workers` above the core count, or move to the array mode below.
5. **Full run**: `sbatch slurm/build_cpi_zarr.sbatch` (no `EXTRA_ARGS`; `OUT` on persistent storage). If it times out, `sbatch` again (resumes).
   It runs the validator at the end; check `logs/validate_cpi_zarr/latest/validation_report.md` (expect all PASS; ICE_L orphan = 1 informational).
   Array mode only if needed: `--setup-only` once, one `--block-range A:B` per task (block = 64 images, 50,006 blocks), `--finalize-only` once.
6. **Bring back to the laptop** (small): `<OUT>.progress/` (manifest.json, build_summary.json, per_campaign.csv, failures.csv),
   the validation report, and `<OUT>/image_index.parquet`. Then here:
   `python scripts/validate_cpi_zarr.py --index-only image_index.parquet` to confirm every L1/L2 `campaign_file_id` has pixels.
7. Keep the ~22 GB store on the HPC/persistent storage; read it with `scripts/cpi_images.py::CpiImageStore` (zarr<3).
8. Then: write `docs/reports/<date>-cpi-image-zarr-validation.md` from the results; optionally recompute embeddings for a sample
   with the SSL checkpoint to prove the v1.4.0 PNGs are the model's source images.
