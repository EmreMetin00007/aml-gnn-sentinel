"""Temporally separated two-layer directed GraphSAGE and a tabular baseline."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from xgboost import XGBClassifier

from .data_generator import (
    ARCHIVE,
    ROOT,
    TRAIN_END,
    VAL_END,
    digest,
    download,
    load_graph,
)

MODEL_DIR = ROOT / "models"


class GraphSAGE(nn.Module):
    """Messages flow from earlier transactions to their recipients."""

    def __init__(self, in_channels: int = 93, hidden: int = 64, dropout: float = 0.30) -> None:
        super().__init__()
        self.first = SAGEConv(in_channels, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.last = SAGEConv(hidden, 1)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = self.norm(self.first(x, edge_index)).relu()
        return self.last(self.dropout(h), edge_index).squeeze(-1)


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    if not np.isfinite(score).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Evaluation requires known labels and finite scores")
    pred = score > threshold
    p, r, _ = precision_recall_curve(y, score)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(auc(r, p)),
        "average_precision": float(average_precision_score(y, score)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def validation_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    p, r, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    # sklearn's cutoffs are inclusive. The application uses strict > everywhere.
    cutoff = float(thresholds[np.argmax(f1)])
    return float(np.nextafter(cutoff, -np.inf))


def partition(g: Data, nodes: Tensor, device: torch.device) -> Data:
    """Induce a split before message passing, retaining unlabelled neighbours."""
    ix = torch.full((g.num_nodes,), -1, dtype=torch.long)
    ix[nodes] = torch.arange(int(nodes.sum()))
    keep = nodes[g.edge_index[0]] & nodes[g.edge_index[1]]
    return Data(x=g.x[nodes], y=g.y[nodes], edge_index=ix[g.edge_index[:, keep]]).to(device)


@torch.inference_mode()
def predict(model: GraphSAGE, g: Data) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(g.x, g.edge_index)).cpu().numpy().astype(np.float64)


def scores_for_test(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    return {"test": evaluate(y, scores, threshold), "test_080": evaluate(y, scores, 0.8)}


def train(
    g: Data, output: Path, device: torch.device, epochs: int = 100, seed: int = 42, source_hash: str = ""
) -> dict[str, Any]:
    if epochs < 1:
        raise ValueError("Expected at least one epoch")
    start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    train_nodes = g.time <= TRAIN_END
    val_nodes = (g.time > TRAIN_END) & (g.time <= VAL_END)
    test_nodes = g.time > VAL_END
    tr = partition(g, train_nodes, device)
    va = partition(g, val_nodes, device)
    known = tr.y >= 0
    y_tr = tr.y[known].float()
    y_va = g.y[g.val_mask].numpy()
    va_known = (va.y >= 0).cpu().numpy()
    weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    model = GraphSAGE(g.num_features).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.001)
    best_ap = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(tr.x, tr.edge_index)[known], y_tr)
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss is not finite")
        loss.backward()
        opt.step()
        if epoch % 10 == 0 or epoch in (1, epochs):
            metrics = evaluate(y_va, predict(model, va)[va_known])
            history.append({"epoch": epoch, "loss": float(loss.detach()), **metrics})
            print(
                f"Epoch {epoch:3} loss={history[-1]['loss']:.4f} | validation "
                f"ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
                f"F1@0.5={metrics['f1']:.4f} AP={metrics['average_precision']:.4f}",
                flush=True,
            )
            if metrics["average_precision"] > best_ap:
                best_ap = metrics["average_precision"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    va_scores = predict(model, va)
    cutoff = validation_threshold(y_va, va_scores[va_known])
    baseline = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.85,
        tree_method="hist",
        scale_pos_weight=float(weight),
        random_state=seed,
        n_jobs=4,
    )
    baseline.fit(g.x[g.train_mask].numpy(), g.y[g.train_mask].numpy())
    bx_val = baseline.predict_proba(g.x[g.val_mask].numpy())[:, 1].astype(np.float64)
    bx_cutoff = validation_threshold(y_va, bx_val)
    # Test data enter only after both model choices and cutoffs are fixed.
    te = partition(g, test_nodes, device)
    scores = torch.empty(g.num_nodes, dtype=torch.float64)
    scores[train_nodes] = torch.from_numpy(predict(model, tr))
    scores[val_nodes] = torch.from_numpy(va_scores)
    scores[test_nodes] = torch.from_numpy(predict(model, te))
    y_test = g.y[g.test_mask].numpy()
    gnn_test = scores[g.test_mask].numpy()
    bx_test = baseline.predict_proba(g.x[g.test_mask].numpy())[:, 1].astype(np.float64)
    report = {
        "source": "ellipticco/elliptic-data-set v1",
        "sha256": source_hash,
        "seed": seed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "epochs": epochs,
        "best_epoch": best_epoch,
        "pos_weight": float(weight),
        "nodes": int(g.num_nodes),
        "edges": int(g.num_edges),
        "features": int(g.num_features),
        "unknown": int((g.y < 0).sum()),
        "train_end": TRAIN_END,
        "val_end": VAL_END,
        "split_counts": {
            name: {"total": int(nodes.sum()), "labeled": int(mask.sum()), "positive": int(g.y[mask].sum())}
            for name, nodes, mask in (
                ("train", train_nodes, g.train_mask),
                ("validation", val_nodes, g.val_mask),
                ("test", test_nodes, g.test_mask),
            )
        },
        "graphsage": {
            "validation": evaluate(y_va, va_scores[va_known], cutoff),
            **scores_for_test(y_test, gnn_test, cutoff),
        },
        "xgboost": {
            "validation": evaluate(y_va, bx_val, bx_cutoff),
            **scores_for_test(y_test, bx_test, bx_cutoff),
        },
        "history": history,
        "train_eval_seconds": round(time.perf_counter() - start, 2),
    }
    model.cpu()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "mean": g.mean,
            "scale": g.scale,
            "threshold": cutoff,
            "in_channels": g.num_features,
            "hidden": 64,
            "train_end": TRAIN_END,
            "val_end": VAL_END,
            "sha256": source_hash,
        },
        output / "gnn_aml_model.pt",
    )
    baseline.save_model(output / "xgboost.ubj")
    torch.save(
        {
            "x": g.x,
            "tx_id": g.tx_id,
            "time": g.time,
            "edge_index": g.edge_index,
            "y": g.y,
            "score": scores,
            "test_mask": g.test_mask,
            "sha256": source_hash,
            "val_end": VAL_END,
            "test_auc": report["graphsage"]["test"]["roc_auc"],
        },
        output / "inference_snapshot.pt",
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("device", "best_epoch", "graphsage", "xgboost")}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for --device cuda. Check the runtime.")
    print(f"Device: {device}", flush=True)
    path = download(args.data)
    train(load_graph(path), args.output, device, args.epochs, args.seed, digest(path))


if __name__ == "__main__":
    main()
