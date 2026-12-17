from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest
import torch

from src.explain import ExplanationError, explain_transaction, incoming_graph
from src.explanation_panel import _change_note
from src.gnn_model import MODEL_DIR, GraphSAGE
from src.graph_viz import EXPLANATION_COLOR, network_figure, visible_network


@pytest.fixture
def artifacts(tmp_path: Path) -> Path:
    # TX 37 receives 12 -> 29 -> 37 and 88 -> 37. Exclude 95 -> 12 and 37 -> 42.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3)
        x = torch.randn(6, 7)
        model = GraphSAGE(7, 8).eval()
    edge = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 5, 3]])
    ids = torch.tensor([95, 12, 29, 37, 88, 42])
    score = model(x, edge).sigmoid().detach()
    shared = {"val_end": 34, "sha256": "fixture"}
    torch.save(
        {"x": x, "edge_index": edge, "tx_id": ids, "time": torch.full((6,), 38), "score": score, **shared},
        tmp_path / "inference_snapshot.pt",
    )
    torch.save(
        {"state_dict": model.state_dict(), "in_channels": 7, "hidden": 8, **shared},
        tmp_path / "gnn_aml_model.pt",
    )
    return tmp_path


def test_receptive_field_and_score(artifacts: Path) -> None:
    snap = torch.load(artifacts / "inference_snapshot.pt", weights_only=True)
    _, edges, ids, center, _ = incoming_graph(37, snap)
    assert ids[center] == 37
    assert set(map(tuple, ids[edges].T.tolist())) == {(12, 29), (29, 37), (88, 37)}
    state = torch.get_rng_state()
    result = explain_transaction(37, artifacts, epochs=5)
    assert torch.equal(state, torch.get_rng_state())
    assert result == explain_transaction(37, artifacts, epochs=5)
    assert result["score"] == pytest.approx(result["snapshot_score"], abs=1e-6)
    assert result["features"] and result["links"]
    assert all(a["source"] != 37 and a["target"] != 12 for a in result["links"])
    for entries in [result["links"], result["features"]]:
        weights = [row["mask"] for row in entries]
        assert 0 < len(entries) <= 5 and weights == sorted(weights, reverse=True)
        assert all(0 < w <= 1 for w in weights)
        for row in entries:
            assert row["delta"] == pytest.approx(row["score_without"] - result["score"])
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_independent_perturbations(artifacts: Path) -> None:
    s = torch.load(artifacts / "inference_snapshot.pt", weights_only=True)
    model = GraphSAGE(7, 8).eval()
    model.load_state_dict(torch.load(artifacts / "gnn_aml_model.pt", weights_only=True)["state_dict"])
    result = explain_transaction(37, artifacts, epochs=5)
    for item in result["features"]:
        x = s["x"].clone()
        x[:, int(item["feature"][1:]) - 1] = 0
        assert model(x, s["edge_index"])[3].sigmoid().item() == pytest.approx(item["score_without"], abs=1e-6)
    for item in result["links"]:
        src, dst = s["tx_id"][s["edge_index"]]
        remove = (src == item["source"]) & (dst == item["target"])
        pred = model(s["x"], s["edge_index"][:, ~remove])[3].sigmoid().item()
        assert pred == pytest.approx(item["score_without"], abs=1e-6)


def test_no_incoming_edges(artifacts: Path) -> None:
    result = explain_transaction(95, artifacts, epochs=4)
    assert result["nodes"] == 1 and result["edges"] == 0 and not result["links"]
    assert result["features"]


@pytest.mark.parametrize("field", ["score", "sha256", "time", "missing_id"])
def test_refuses_unverified_scores(artifacts: Path, field: str) -> None:
    path = artifacts / "inference_snapshot.pt"
    snap = torch.load(path, weights_only=True)
    if field == "score":
        snap["score"][3] = 0.0
    if field == "time":
        snap["time"][2] = 35
    if field == "sha256":
        snap["sha256"] = "different"
    torch.save(snap, path)
    with pytest.raises(ExplanationError):
        explain_transaction(8888 if field == "missing_id" else 37, artifacts, epochs=2)


def test_threshold_note_uses_largest_change_and_strict_comparison() -> None:
    rows = [
        {"feature": "F01", "mask": 0.98, "delta": -0.02, "score_without": 0.88},
        {"feature": "F02", "mask": 0.42, "delta": -0.1, "score_without": 0.80},
    ]
    note = _change_note(rows, 0.90, 0.8)
    assert "F02" in note and "eşiği aşmıyor" in note
    assert "eşik üstünde kalıyor" in _change_note(rows, 0.90, 0.7)


def test_highlight_preserves_path_and_depth() -> None:
    g = nx.DiGraph([(11, 12), (12, 13), (13, 14), (13, 15), (13, 16)])
    for n in g:
        g.nodes[n].update(score=n / 20, hop=nx.shortest_path_length(g.to_undirected(), n, 13))
    marked = frozenset({(11, 12)})
    view = visible_network(g, 13, 2, limit=3, highlighted=marked)
    assert set(view) == {11, 12, 13} and nx.is_weakly_connected(view)
    assert 11 not in visible_network(g, 13, 1, highlighted=marked)
    fig = network_figure(view, 13, 0.6, highlighted=marked)
    assert sum(a.arrowcolor == EXPLANATION_COLOR for a in fig.layout.annotations) == 1


def test_real_unlabelled_and_labelled_inputs() -> None:
    if not (MODEL_DIR / "inference_snapshot.pt").exists():
        pytest.skip("Requires the Elliptic snapshot")
    snap = torch.load(MODEL_DIR / "inference_snapshot.pt", weights_only=True, mmap=True)
    for labeled in (True, False):
        rows = (snap["time"] > snap["val_end"]) & ((snap["y"] >= 0) == labeled)
        tx = int(snap["tx_id"][rows][0])
        result = explain_transaction(tx, epochs=5)
        assert result["score"] == pytest.approx(result["snapshot_score"], abs=5e-5)
        assert result["input_features"] == 93
