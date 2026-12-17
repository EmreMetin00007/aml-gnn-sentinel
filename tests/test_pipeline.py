from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.data_generator import COLS, ROOT, build_graph
from src.gnn_model import GraphSAGE, evaluate, partition, validation_threshold


def tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Tiny fixtures test invariants; they are never used for model performance.
    ids = np.arange(100, 109)
    times = np.repeat([1, 31, 40], 3)
    feats = np.arange(9 * COLS).reshape(9, COLS)
    x = pd.DataFrame(np.column_stack((ids, times, feats)))
    classes = pd.DataFrame({"txId": ids, "class": ["1", "unknown", "2"] * 3})
    edges = pd.DataFrame({"txId1": ids[[0, 1, 3, 4, 6, 7]], "txId2": ids[[1, 2, 4, 5, 7, 8]]})
    return x, classes.iloc[::-1].copy(), edges


def test_join_masks_and_unknown_context() -> None:
    g = build_graph(*tables())
    assert g.x.shape == (9, 93) and g.edge_index.shape == (2, 6)
    assert g.y.tolist() == [1, -1, 0] * 3
    assert (g.train_mask.long() + g.val_mask + g.test_mask).tolist() == [1, 0, 1] * 3
    assert g.time[g.train_mask].max() < g.time[g.val_mask].min()
    assert g.time[g.val_mask].max() < g.time[g.test_mask].min()
    tr = partition(g, g.time < 30, torch.device("cpu"))
    assert tr.y.tolist() == [1, -1, 0] and tr.edge_index.tolist() == [[0, 1], [1, 2]]


def test_future_does_not_affect_normalization() -> None:
    x, classes, edges = tables()
    original = build_graph(x, classes, edges)
    x.iloc[3:, 2:] += 100_000
    x[COLS + 2] = 99  # a withheld future aggregate
    changed = build_graph(x, classes, edges)
    assert torch.equal(changed.mean, original.mean)
    assert torch.equal(changed.scale, original.scale)
    assert torch.equal(changed.x[:3], original.x[:3])


@pytest.mark.parametrize("bad", ["id", "edge", "class", "time"])
def test_corrupt_input_rejected(bad: str) -> None:
    x, classes, edges = tables()
    if bad == "edge":
        edges.iloc[0, 1] = 99999
    elif bad == "time":
        edges.iloc[0, 1] = 104
    elif bad == "class":
        classes.iloc[0, 1] = "not-known"
    else:
        x.iloc[1, 0] = x.iloc[0, 0]
    with pytest.raises(ValueError):
        build_graph(x, classes, edges)


def test_graphsage_shape_and_gradient() -> None:
    g = build_graph(*tables())
    model = GraphSAGE(g.num_features, hidden=8)
    logits = model(g.x, g.edge_index)
    assert logits.shape == (g.num_nodes,)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0))(
        logits[g.train_mask], g.y[g.train_mask].float()
    )
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_threshold_reproduces_validation_f1_and_is_strict() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.8, 0.91])
    assert evaluate(y, p, validation_threshold(y, p))["f1"] == 1
    assert evaluate(y, p, 0.8)["tp"] == 1
    with pytest.raises(ValueError):
        evaluate(np.array([-1, 0, 1, 1]), p)


def test_notebook_sources_are_current() -> None:
    nb = json.loads((ROOT / "notebooks/train_gnn_colab.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert nb["metadata"]["colab"]["gpuType"] == "T4"
    for name in ("gnn_model.py", "data_generator.py"):
        assert (ROOT / "src" / name).read_text(encoding="utf-8") in code


def test_saved_outputs_when_trained() -> None:
    folder = ROOT / "models"
    if not (folder / "inference_snapshot.pt").exists():
        pytest.skip("Integration check runs after training")
    snap = torch.load(folder / "inference_snapshot.pt", weights_only=True, map_location="cpu")
    ckpt = torch.load(folder / "gnn_aml_model.pt", weights_only=True, map_location="cpu")
    report = json.loads((folder / "metrics.json").read_text())
    assert snap["sha256"] == ckpt["sha256"] == report["sha256"]
    assert snap["x"].shape == (203769, 93)
    mask = (snap["time"] > 34) & (snap["y"] >= 0)
    assert torch.equal(mask, snap["test_mask"])
    actual = evaluate(snap["y"][mask].numpy(), snap["score"][mask].numpy(), ckpt["threshold"])
    for key, value in actual.items():
        assert value == pytest.approx(report["graphsage"]["test"][key])
    model = GraphSAGE(ckpt["in_channels"], ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    # Forward pass on an independent time slice, avoiding a second full-graph allocation.
    keep = snap["time"] == 35
    edge = snap["edge_index"]
    sub_edges = keep.long().cumsum(0)[edge[:, keep[edge[0]]]] - 1
    with torch.no_grad():
        pred = model(snap["x"][keep], sub_edges).sigmoid()
    assert torch.allclose(pred.double(), snap["score"][keep], atol=5e-5)


def test_xgboost_artifact_when_trained() -> None:
    from xgboost import XGBClassifier

    folder = ROOT / "models"
    if not (folder / "inference_snapshot.pt").exists():
        pytest.skip("Full benchmark check runs after training")
    snapshot = torch.load(folder / "inference_snapshot.pt", map_location="cpu", weights_only=True)
    baseline = XGBClassifier(n_jobs=2)
    baseline.load_model(folder / "xgboost.ubj")
    mask = snapshot["test_mask"]
    pred = baseline.predict_proba(snapshot["x"][mask].numpy())[:, 1].astype(np.float64)
    expected = json.loads((folder / "metrics.json").read_text())["xgboost"]["test"]
    actual = evaluate(snapshot["y"][mask].numpy(), pred, expected["threshold"])
    assert actual["roc_auc"] == pytest.approx(expected["roc_auc"], abs=1e-5)
    assert actual["pr_auc"] == pytest.approx(expected["pr_auc"], abs=1e-5)
    assert actual["f1"] == pytest.approx(expected["f1"], abs=1e-5)
