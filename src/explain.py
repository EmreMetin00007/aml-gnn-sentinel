"""Post-hoc, local explanations of a saved directed GraphSAGE prediction."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import k_hop_subgraph

from .gnn_model import MODEL_DIR, GraphSAGE

EPOCHS = 100
SEEDS = (17, 42, 73)
TOP = 5
# PyG initialises masks via the CPU random generator. Serialise its use across sessions.
_LOCK = threading.Lock()


class ExplanationError(ValueError):
    """The requested prediction cannot be reproduced from this model and snapshot."""


def incoming_graph(focus: int, snapshot: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor, int, int]:
    """Return the complete two-layer receptive field, before any UI truncation."""
    ids, edges, period = snapshot["tx_id"], snapshot["edge_index"], snapshot["time"]
    rows = (ids == focus).nonzero().flatten()
    if rows.numel() != 1 or int(period[rows.item()]) <= snapshot["val_end"]:
        raise ExplanationError("Seçilen işlem test döneminde bulunamadı veya kimliği benzersiz değil.")
    row = int(rows.item())
    subset, local_edges, mapping, _ = k_hop_subgraph(
        row, 2, edges, relabel_nodes=True, num_nodes=ids.numel(), flow="source_to_target"
    )
    if (period[subset] != period[row]).any():
        raise ExplanationError("Farklı dönemleri bağlayan bir kenar bulundu.")
    center = int(mapping.item())
    # An induced subgraph can also include edges INTO second-hop-only nodes.
    # Those would require a third layer to influence the selected logit.
    senders, recipients = local_edges
    destinations = torch.zeros(len(subset), dtype=torch.bool)
    destinations[center] = True
    destinations[senders[recipients == center]] = True
    return snapshot["x"][subset], local_edges[:, destinations[recipients]], ids[subset], center, row


@torch.no_grad()
def _score(model: GraphSAGE, x: Tensor, edges: Tensor, center: int) -> float:
    return float(model(x, edges)[center].sigmoid())


def _masks(model: GraphSAGE, x: Tensor, edges: Tensor, center: int, epochs: int) -> tuple[Tensor, Tensor]:
    feature_masks, edge_masks = [], []
    # Explain the model's own binary decision. No labels or analyst thresholds are used.
    for seed in SEEDS:
        torch.random.default_generator.manual_seed(seed)
        explainer = Explainer(
            model=model,
            algorithm=GNNExplainer(epochs=epochs, lr=0.03),
            explanation_type="model",
            node_mask_type="common_attributes",
            edge_mask_type="object" if edges.numel() else None,
            model_config={"mode": "binary_classification", "task_level": "node", "return_type": "raw"},
        )
        exp = explainer(x, edges, index=center)
        feature_masks.append(exp.node_mask.detach().flatten())
        edge_masks.append(exp.edge_mask.detach().flatten() if edges.numel() else x.new_empty(0))
    features = torch.stack(feature_masks).median(dim=0).values
    links = torch.stack(edge_masks).median(dim=0).values
    if not (torch.isfinite(features).all() and torch.isfinite(links).all()):
        raise ExplanationError("Açıklama ağırlıkları sonlu değil.")
    return features, links


def _rank(weights: Tensor) -> list[int]:
    return [int(i) for i in weights.argsort(descending=True, stable=True)[:TOP] if weights[i] > 0]


def explain_transaction(focus: int, folder: Path = MODEL_DIR, *, epochs: int = EPOCHS) -> dict[str, Any]:
    """Reproduce the saved score, learn masks, then perturb each top item separately."""
    if epochs <= 0:
        raise ExplanationError("Pozitif bir optimizasyon adımı sayısı gerekli.")
    path = folder / "gnn_aml_model.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    snap = torch.load(folder / "inference_snapshot.pt", map_location="cpu", weights_only=True, mmap=True)
    if (
        not ck["sha256"]
        or ck["sha256"] != snap["sha256"]
        or ck["val_end"] != snap["val_end"]
        or ck["in_channels"] != snap["x"].size(1)
    ):
        raise ExplanationError("Ağırlıklar ve tahmin dosyası uyumlu değil.")
    x, edges, ids, center, row = incoming_graph(focus, snap)
    expected = float(snap["score"][row])
    # Use a private frozen CPU instance. GNNExplainer temporarily installs masks on each layer.
    with _LOCK, torch.random.fork_rng(devices=[]), torch.enable_grad():
        model = GraphSAGE(ck["in_channels"], ck["hidden"])
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval().requires_grad_(False)
        score = _score(model, x, edges, center)
        if not math.isclose(score, expected, abs_tol=5e-5):
            raise ExplanationError("Seçilen işlemin kayıtlı skoru bu ağırlıklarla doğrulanamadı.")
        feature_mask, edge_mask = _masks(model, x, edges, center, epochs)
        if not math.isclose(score, _score(model, x, edges, center), abs_tol=1e-6):
            raise ExplanationError("Açıklama sonrasında model skoru değişti.")

    features, links = [], []
    for index in _rank(feature_mask):
        alt = x.clone()
        alt[:, index] = 0  # training mean of the standardised feature, shared across the neighbourhood
        after = _score(model, alt, edges, center)
        features.append(
            {
                "feature": f"F{index + 1:02d}",
                "mask": float(feature_mask[index]),
                "score_without": after,
                "delta": after - score,
            }
        )
    for index in _rank(edge_mask):
        u, v = edges[:, index].tolist()
        # Removing a link recomputes SAGE mean aggregation. This is distinct from a learned soft mask.
        after = _score(model, x, edges[:, torch.arange(edges.size(1)) != index], center)
        links.append(
            {
                "source": int(ids[u]),
                "target": int(ids[v]),
                "hop": 1 if v == center else 2,
                "mask": float(edge_mask[index]),
                "score_without": after,
                "delta": after - score,
            }
        )
    return {
        "method": "GNNExplainer",
        "model": "GraphSAGE",
        "transaction_id": int(focus),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dataset_sha256": ck["sha256"],
        "time_step": int(snap["time"][row]),
        "snapshot_score": expected,
        "score": score,
        "predicted_class": int(score > 0.5),
        "nodes": len(ids),
        "edges": edges.size(1),
        "input_features": x.size(1),
        "epochs": epochs,
        "seeds": list(SEEDS),
        "aggregation": "median",
        "feature_baseline": "training_mean_all_receptive_field_nodes",
        "delta_definition": "score_without - score",
        "features": features,
        "links": links,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transaction_id", type=int)
    parser.add_argument("--models", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    print(json.dumps(explain_transaction(args.transaction_id, args.models), indent=2, allow_nan=False))
