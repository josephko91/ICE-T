"""
End-to-end tests for the CPI image zarr store (build, resume, failures, reader,
validator) on synthetic PNGs. Needs zarr<3 + numcodecs + Pillow, so it is skipped
in environments without them (run with the scratch/HPC env that has zarr 2.x).
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

zarr = pytest.importorskip("zarr")
pytest.importorskip("numcodecs")
from PIL import Image  # noqa: E402

if not zarr.__version__.startswith("2."):
    pytest.skip("zarr<3 (v2 format) required", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cpi_images import (  # noqa: E402
    SIZE, CpiImageStore, png_to_gray256, to_model_input,
)

CAMPAIGNS = {"CAMP_A": 7, "CAMP_B": 6}   # 13 images -> with chunk 4: 4 blocks, last one partial


def _make_png(path: Path, seed: int) -> None:
    """1000x1000 RGB, blocky (nearest-upscaled n x n) with a blue colormap, like the real crops."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 60))
    small = rng.random((n, n))
    rgb = np.stack([small * 120, 80 + small * 100, 140 + small * 115], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).resize((1000, 1000), Image.NEAREST).save(path)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    base = tmp_path_factory.mktemp("cpi")
    root = base / "campaigns"
    rows = []
    seed = 0
    for camp, n in CAMPAIGNS.items():
        d = root / camp / "single_imgs_v1.4.0"
        d.mkdir(parents=True)
        for k in range(n):
            fn = f"2000_0101_00{k:02d}00_{k}_{k}.png"
            _make_png(d / fn, seed)
            seed += 1
            rows.append((camp, fn, f"{camp}/{fn}"))
    keys = pd.DataFrame(rows, columns=["campaign", "filename", "campaign_file_id"])
    keys_path = base / "cpi_keys.parquet"
    keys.to_parquet(keys_path, index=False)
    return {"base": base, "root": root, "keys": keys, "keys_path": keys_path}


def _run(script: str, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True)


def _build(ds, out: Path, *extra) -> subprocess.CompletedProcess:
    return _run("build_cpi_zarr.py", "--keys", ds["keys_path"], "--root", ds["root"], "--out", out,
                "--chunk", 4, "--workers", 2, *extra)


def _validate(ds, out: Path, tmp: Path, *extra) -> subprocess.CompletedProcess:
    return _run("validate_cpi_zarr.py", "--store", out, "--keys", ds["keys_path"], "--root", ds["root"],
                "--no-tiers", "--sample-per-campaign", 50, "--log-dir", tmp / "vlogs", *extra)


def test_build_roundtrip_and_validator(dataset, tmp_path):
    out = tmp_path / "s.zarr"
    r = _build(dataset, out)
    assert r.returncode == 0, r.stdout + r.stderr

    store = CpiImageStore(out)
    assert len(store) == 13
    assert store.images.dtype == np.uint8 and store.images.shape == (13, SIZE, SIZE)
    assert store.images.chunks == (4, SIZE, SIZE)
    assert store.valid.all()
    assert list(store.ids) == list(dataset["keys"]["campaign_file_id"])      # archive order
    assert store.attrs["n_valid"] == 13 and store.attrs["n_failed"] == 0

    # every stored image is exactly the ssl_cpi recipe applied to the source PNG
    for i, row in dataset["keys"].iterrows():
        expect, info = png_to_gray256(dataset["root"] / row.campaign / "single_imgs_v1.4.0" / row.filename)
        assert info == "RGB 1000x1000"
        assert np.array_equal(store.images[i], expect)

    v = _validate(dataset, out, tmp_path)
    assert v.returncode == 0, v.stdout + v.stderr
    assert "0 failed" in v.stdout


def test_reader_order_and_model_input(dataset, tmp_path):
    out = tmp_path / "s.zarr"
    assert _build(dataset, out).returncode == 0
    store = CpiImageStore(out)
    ids = ["CAMP_B/" + dataset["keys"].query("campaign == 'CAMP_B'").filename.iloc[2],
           dataset["keys"].campaign_file_id.iloc[0],
           dataset["keys"].campaign_file_id.iloc[12]]                      # spans chunks, out of order
    got = store.get_images(ids)
    for k, cid in enumerate(ids):
        assert np.array_equal(got[k], store.images[int(store.ids.get_loc(cid))])
    with pytest.raises(KeyError):
        store.get_images(["CAMP_A/nope.png"])
    x = store.get_images(ids, model_input=True)
    assert x.shape == (3, 1, 224, 224) and x.dtype == np.float32
    assert np.allclose(to_model_input(got), x)


def test_failures_are_recorded_not_fatal(dataset, tmp_path):
    keys = dataset["keys"]
    root = tmp_path / "campaigns"
    import shutil
    shutil.copytree(dataset["root"], root)
    bad_missing, bad_corrupt = keys.iloc[2], keys.iloc[9]
    (root / bad_missing.campaign / "single_imgs_v1.4.0" / bad_missing.filename).unlink()
    (root / bad_corrupt.campaign / "single_imgs_v1.4.0" / bad_corrupt.filename).write_bytes(b"not a png")
    ds = {**dataset, "root": root}
    out = tmp_path / "s.zarr"
    r = _build(ds, out)
    assert r.returncode == 0, r.stdout + r.stderr
    store = CpiImageStore(out)
    assert list(np.flatnonzero(~store.valid)) == [2, 9]
    assert not store.images[2].any() and not store.images[9].any()
    fails = pd.read_csv(tmp_path / "s.zarr.progress" / "failures.csv")
    assert list(fails.zarr_index) == [2, 9]
    with pytest.raises(ValueError):
        store.get_images([bad_missing.campaign_file_id])
    assert store.get_images([bad_missing.campaign_file_id], allow_invalid=True).shape == (1, SIZE, SIZE)
    v = _validate(ds, out, tmp_path)
    assert v.returncode == 1                                               # invalid images -> FAIL
    assert "every image valid" in v.stdout and "FAIL" in v.stdout


def test_resume_and_array_mode(dataset, tmp_path):
    ref = tmp_path / "ref.zarr"
    assert _build(dataset, ref).returncode == 0

    out = tmp_path / "arr.zarr"
    assert _build(dataset, out, "--setup-only").returncode == 0
    assert _build(dataset, out, "--block-range", "0:2").returncode == 0        # "task 1"
    assert _build(dataset, out, "--finalize-only").returncode == 2             # incomplete -> refuses
    assert _build(dataset, out, "--block-range", "2:99").returncode == 0       # "task 2"
    r = _build(dataset, out, "--finalize-only")
    assert r.returncode == 0, r.stdout + r.stderr
    assert np.array_equal(zarr.open_group(str(out), "r")["images"][:], zarr.open_group(str(ref), "r")["images"][:])

    again = _build(dataset, out)                                               # nothing left to do
    assert again.returncode == 0 and "to do 0" in again.stdout

    wrong = _run("build_cpi_zarr.py", "--keys", dataset["keys_path"], "--root", dataset["root"],
                 "--out", out, "--chunk", 8, "--workers", 1)                   # different chunking
    assert wrong.returncode != 0


def test_validator_detects_tampering(dataset, tmp_path):
    out = tmp_path / "s.zarr"
    assert _build(dataset, out).returncode == 0
    g = zarr.open_group(str(out), "r+")
    g["images"][5] = 255 - g["images"][5]                                      # corrupt one image
    v = _validate(dataset, out, tmp_path, "--sample-per-campaign", 50)
    assert v.returncode == 1
    assert "stored == recipe(source PNG)" in v.stdout


def test_trial_subset(dataset, tmp_path):
    out = tmp_path / "t.zarr"
    r = _build(dataset, out, "--trial", 5)
    assert r.returncode == 0, r.stdout + r.stderr
    g = zarr.open_group(str(out), "r")
    assert g["images"].shape[0] == 5 and g.attrs["trial"] is True
    rows = g["archive_row"][:]
    assert rows[0] == 0 and rows[-1] == 12 and (np.diff(rows) > 0).all()       # evenly spread, ends included
    summary = json.loads((tmp_path / "t.zarr.progress" / "build_summary.json").read_text())
    assert summary["n_images"] == 5 and summary["source_formats"] == {"RGB 1000x1000": 5}
    v = _validate(dataset, out, tmp_path)
    assert v.returncode == 0, v.stdout + v.stderr
