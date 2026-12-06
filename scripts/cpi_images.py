"""
CPI image store: shared recipe + reader for the gray 256x256 zarr (v2) store.
============================================================================
The store holds every CPI particle image (3,200,351 PNGs from the 12 CPI
campaigns) in the exact form the SSL model v3 was trained on, addressable by the
same ``campaign_file_id`` ("<CAMPAIGN>/<filename>") that L1/L2 carry.
Plan: docs/plans/2026-12-06-cpi-image-zarr-store.md

Recipe (github.com/harihp12/ssl_cpi, preprocessing/preprocess_cpi_data.py)::

    Image.open(png).resize((256, 256)).convert("L")     # default resample = bicubic

stored as uint8, unnormalized. The model's own later steps (Resize(224, bicubic),
CenterCrop(224), ToTensor, Normalize(0.3318, 0.2567)) are NOT stored; use
:func:`to_model_input` to apply them.

Store layout (``cpi_gray256_v1.4.0.zarr``, built by scripts/build_cpi_zarr.py)::

    images            uint8 (N, 256, 256)  chunks (64, 256, 256), Delta+Zstd
    campaign_file_id  vlen-utf8 (N,)       the key
    archive_row       int64 (N,)           row in the SSL-v3 embeddings archive
    valid             bool (N,)            False where the PNG was missing/unreadable
    image_index.parquet                    campaign_file_id, zarr_index, archive_row

Usage::

    from scripts.cpi_images import CpiImageStore
    store = CpiImageStore("/path/to/cpi_gray256_v1.4.0.zarr")
    imgs = store.get_images(l2["campaign_file_id"].iloc[:100])       # (100, 256, 256) uint8
    x = store.get_images(ids, model_input=True)                      # (n, 1, 224, 224) float32

The reader needs ``zarr<3`` (v2 format), numcodecs, numpy, pandas and Pillow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence, Union

import numpy as np
import pandas as pd
from PIL import Image

SIZE = 256            # stored image side (px)
MODEL_SIZE = 224      # ViT input side after the model's Resize(224)
MODEL_MEAN = 0.3318   # Normalize constants used by ssl_cpi feature extraction
MODEL_STD = 0.2567
IMG_SUBDIR = "single_imgs_v1.4.0"
RECIPE = ("PIL Image.open(png).resize((256,256)).convert('L'), default (bicubic) resample; "
          "uint8, unnormalized; ssl_cpi preprocessing/preprocess_cpi_data.py")


def source_path(root: Union[str, Path], campaign: str, filename: str,
                subdir: str = IMG_SUBDIR) -> str:
    """Path of a raw PNG: <root>/<CPI campaign>/<subdir>/<filename>."""
    return f"{root}/{campaign}/{subdir}/{filename}"


def png_to_gray256(path: Union[str, Path]) -> tuple[np.ndarray, str]:
    """Apply the ssl_cpi preprocessing recipe to one PNG.

    Returns (uint8 array (256, 256), "<mode> <w>x<h>" of the source file). The
    source format string lets callers survey modes/sizes (note: PIL resizes
    palette-mode images with nearest-neighbour, so non-RGB sources matter).
    """
    with Image.open(path) as im:
        info = f"{im.mode} {im.size[0]}x{im.size[1]}"
        arr = np.asarray(im.resize((SIZE, SIZE)).convert("L"), dtype=np.uint8)
    return arr, info


def to_model_input(arr: np.ndarray) -> np.ndarray:
    """Stored uint8 images -> the float32 tensor the SSL model saw.

    (n, 256, 256) or (256, 256) uint8  ->  (n, 1, 224, 224) float32, via
    Resize(224, bicubic) -> /255 -> (x - 0.3318) / 0.2567 (CenterCrop(224) is a
    no-op on a square image). Mirrors ssl_cpi/extract_unlab_cls_features.py; not
    verified bit-for-bit against torchvision.
    """
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    out = np.empty((len(arr), 1, MODEL_SIZE, MODEL_SIZE), dtype=np.float32)
    for k, a in enumerate(arr):
        im = Image.fromarray(a).resize((MODEL_SIZE, MODEL_SIZE), Image.BICUBIC)
        out[k, 0] = (np.asarray(im, dtype=np.float32) / 255.0 - MODEL_MEAN) / MODEL_STD
    return out


def library_versions() -> dict:
    """Versions that can influence pixel values / on-disk format (recorded in store attrs)."""
    import numcodecs
    import zarr
    return {"pillow": Image.__version__, "numpy": np.__version__,
            "zarr": zarr.__version__, "numcodecs": numcodecs.__version__}


class CpiImageStore:
    """Read-only access to the image store, keyed by ``campaign_file_id``."""

    def __init__(self, path: Union[str, Path]):
        import zarr
        if not zarr.__version__.startswith("2."):
            raise RuntimeError(f"zarr<3 required (store is zarr v2); found {zarr.__version__}")
        self.path = Path(path)
        self.group = zarr.open_group(str(self.path), mode="r")
        self.images = self.group["images"]
        self.chunk = self.images.chunks[0]
        self._index: pd.Index | None = None
        self._valid: np.ndarray | None = None

    def __len__(self) -> int:
        return self.images.shape[0]

    @property
    def attrs(self) -> dict:
        return dict(self.group.attrs)

    @property
    def ids(self) -> pd.Index:
        """campaign_file_id of every zarr row, in store order (lazy; ~3.2M strings)."""
        if self._index is None:
            sidecar = self.path / "image_index.parquet"
            if sidecar.exists():
                ids = pd.read_parquet(sidecar, columns=["campaign_file_id"])["campaign_file_id"]
            else:
                ids = pd.Series(self.group["campaign_file_id"][:])
            self._index = pd.Index(ids)
        return self._index

    @property
    def valid(self) -> np.ndarray:
        if self._valid is None:
            self._valid = np.asarray(self.group["valid"][:], dtype=bool)
        return self._valid

    def index_of(self, ids: Union[Iterable[str], Sequence[str]]) -> np.ndarray:
        """zarr row index of each campaign_file_id; KeyError listing any that are absent."""
        ids = pd.Index(list(ids))
        idx = self.ids.get_indexer(ids)
        if (idx < 0).any():
            bad = list(ids[idx < 0][:5])
            raise KeyError(f"{int((idx < 0).sum())} campaign_file_id(s) not in store, e.g. {bad}")
        return idx

    def get_images(self, ids: Union[Iterable[str], Sequence[str]], model_input: bool = False,
                   allow_invalid: bool = False) -> np.ndarray:
        """Images for ``ids`` in the given order. Each zarr chunk is decoded once.

        Raises ValueError if any requested image was missing/unreadable at build
        time (``valid`` False) unless ``allow_invalid`` (those rows are zeros).
        """
        idx = self.index_of(ids)
        if not allow_invalid and not self.valid[idx].all():
            raise ValueError(f"{int((~self.valid[idx]).sum())} requested image(s) are invalid "
                             "(source PNG missing/unreadable); pass allow_invalid=True to get zeros")
        out = np.empty((len(idx), SIZE, SIZE), dtype=np.uint8)
        chunk_of = idx // self.chunk
        for c in np.unique(chunk_of):
            rows = np.flatnonzero(chunk_of == c)
            start = int(c) * self.chunk
            block = self.images[start:start + self.chunk]
            out[rows] = block[idx[rows] - start]
        return to_model_input(out) if model_input else out
