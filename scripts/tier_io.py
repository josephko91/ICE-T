"""
Shared reader for the L1/L2 tier parquets.

Since 2026-12-04 the L1/L2 parquets carry the SSL-model-v3 CPI embeddings
(`cls_features`, 384-d, and `head_features`, 64-d; float32 fixed-size lists).
A bare ``pd.read_parquet(L2)`` would materialize ~1.8M-3.0M numpy vectors
(3-5 GB) just to look at env columns, so whole-file readers should go
through :func:`read_tier`, which drops the embedding columns unless asked.

    from scripts.tier_io import read_tier
    l2 = read_tier(path)                          # env columns only
    l2 = read_tier(path, columns=["Campaign", "Si"])
    l2 = read_tier(path, with_embeddings=True)    # loads vectors (big!)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

#: Raw SSL-model-v3 CPI embeddings archive (campaign, filename, cls/head vectors).
EMBEDDINGS_PATH = (ROOT / "data" / "raw" / "SSL-Model-v3"
                   / "cpi3m_campaign_cls_head_features_compressed.parquet")

#: Embedding column -> vector length.
EMBEDDING_DIMS: dict[str, int] = {"cls_features": 384, "head_features": 64}
EMBEDDING_COLS: list[str] = list(EMBEDDING_DIMS)


def tier_columns(path: Union[str, Path], with_embeddings: bool = False) -> list[str]:
    """Column names in a tier parquet, optionally without the embedding columns."""
    names = pq.read_schema(path).names
    return names if with_embeddings else [c for c in names if c not in EMBEDDING_COLS]


def read_tier(path: Union[str, Path],
              columns: Optional[Sequence[str]] = None,
              with_embeddings: bool = False) -> pd.DataFrame:
    """Read a tier parquet; embedding columns are skipped unless requested.

    ``columns`` (if given) is used verbatim, so explicitly naming an embedding
    column loads it regardless of ``with_embeddings``.
    """
    if columns is None:
        columns = tier_columns(path, with_embeddings=with_embeddings)
    return pd.read_parquet(path, columns=list(columns))
