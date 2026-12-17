"""Load Elliptic v1 from the publisher. No fabricated amounts, accounts or labels."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "raw" / "elliptic.zip"
SOURCE = "https://api.kaggle.com/v1/datasets/download/ellipticco/elliptic-data-set?datasetVersionNumber=1"
TRAIN_END, VAL_END = 29, 34
COLS = 93  # Local columns excluding transaction ID and time step. No future aggregates.
EXPECTED = (203769, 234355, 4545, 42019)
FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path: Path = ARCHIVE) -> Path:
    """Download the public Kaggle archive, validate before replacing the cache."""
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        req = Request(SOURCE, headers={"User-Agent": "Sentinel-Elliptic/1.0"})
        with urlopen(req, timeout=180) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        with ZipFile(tmp) as z:
            members(z)
            if z.testzip() is not None:
                raise ValueError("Elliptic ZIP checksum failure")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def members(z: ZipFile) -> list[str]:
    names = []
    for filename in FILES:
        matches = [name for name in z.namelist() if Path(name).name == filename]
        if len(matches) != 1:
            raise ValueError(f"Expected a single {filename} in the Elliptic ZIP")
        names.append(matches[0])
    return names


def build_graph(features: pd.DataFrame, classes: pd.DataFrame, edges: pd.DataFrame) -> Data:
    """Key joins use transaction IDs, not row order. Unknown nodes remain in the graph."""
    ids = pd.Index(features.iloc[:, 0], dtype="int64")
    if not ids.is_unique or ids.hasnans or not classes["txId"].is_unique:
        raise ValueError("Invalid or duplicate transaction IDs")
    target = classes.set_index("txId")["class"].astype(str).reindex(ids)
    if len(classes) != len(ids) or not target.isin(["unknown", "1", "2"]).all():
        raise ValueError("Unmatched or unexpected class labels")
    y = torch.as_tensor(target.map({"unknown": -1, "1": 1, "2": 0}).to_numpy(), dtype=torch.long)
    time = torch.tensor(features.iloc[:, 1].to_numpy(), dtype=torch.long)
    if not ((time >= 1) & (time <= 49)).all():
        raise ValueError("Invalid time step")
    edge_index = torch.from_numpy(np.stack([ids.get_indexer(edges[c]) for c in ("txId1", "txId2")]))
    if (edge_index < 0).any():
        raise ValueError("Edge endpoint missing from features")
    src, dst = edge_index
    if (time[src] != time[dst]).any():
        raise ValueError("Cross-period edge would compromise split isolation")
    raw = features.iloc[:, 2 : 2 + COLS].to_numpy(dtype=np.float32, copy=True)
    if raw.shape[1] != COLS or not np.isfinite(raw).all():
        raise ValueError("Expected 93 finite local features")
    x = torch.from_numpy(np.ascontiguousarray(raw))
    past = x[time <= TRAIN_END]
    if past.numel() == 0:
        raise ValueError("No training observations")
    mu, sigma = past.mean(0), past.std(0, unbiased=False).clamp_min(1e-6)
    x = ((x - mu) / sigma).clamp(-10, 10)
    known = y >= 0
    return Data(
        x=x,
        edge_index=edge_index.long(),
        y=y,
        time=time,
        tx_id=torch.tensor(ids.to_numpy(copy=True), dtype=torch.long),
        train_mask=known & (time <= TRAIN_END),
        val_mask=known & (time > TRAIN_END) & (time <= VAL_END),
        test_mask=known & (time > VAL_END),
        mean=mu,
        scale=sigma,
    )


def load_graph(path: Path = ARCHIVE) -> Data:
    with ZipFile(path) as z:
        feature_path, label_path, edge_path = members(z)
        with z.open(feature_path) as f:
            features = pd.read_csv(
                f, header=None, usecols=range(COLS + 2), dtype={i: np.float32 for i in range(2, COLS + 2)}
            )
        with z.open(label_path) as f:
            classes = pd.read_csv(f, dtype={"class": str})
        with z.open(edge_path) as f:
            edges = pd.read_csv(f)
    graph = build_graph(features, classes, edges)
    observed = (graph.num_nodes, graph.num_edges, int((graph.y == 1).sum()), int((graph.y == 0).sum()))
    if observed != EXPECTED or graph.time.unique().numel() != 49:
        raise ValueError(f"Unexpected Elliptic v1 dimensions: {observed}")
    for mask in (graph.train_mask, graph.val_mask, graph.test_mask):
        if graph.y[mask].unique().numel() != 2:
            raise ValueError("Both classes required in each evaluation split")
    return graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    print(load_graph(download(args.data)))
