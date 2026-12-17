from __future__ import annotations

import json
from pathlib import Path
from typing import Self

import networkx as nx
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.graph_viz import Ledger, network_figure, network_payload, visible_network
from src.llm_analyst import Draft, generate_report, summarize

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ledger() -> Ledger:
    graph = nx.DiGraph([(11, 12), (12, 13), (13, 14), (15, 12), (12, 16), (12, 17), (12, 18)])
    frame = pd.DataFrame(
        {
            "time": [36] * 8,
            "score": [0.80, 0.92, 0.75, 0.3, 0.81, 0.22, 0.4, 0.76],
            "label": [0, 1, -1, 1, 1, -1, 0, 1],
        },
        index=range(11, 19),
    )
    return Ledger(frame, graph, 0.8, "test")


def test_two_hops_and_direction(ledger: Ledger) -> None:
    sub = ledger.neighborhood(11)
    assert set(sub) == {11, 12, 13, 15, 16, 17, 18}
    assert sub.has_edge(15, 12) and not sub.has_edge(12, 15)
    assert len(visible_network(sub, 11, 1)) == 2
    clipped = visible_network(sub, 11, 2, limit=4)
    assert len(clipped) == 4 and nx.is_weakly_connected(clipped)
    fig = network_figure(clipped, 11, 0.80)
    assert len(fig.layout.annotations) == clipped.number_of_edges()


def test_map_preserves_real_degrees_when_cropped(ledger: Ledger) -> None:
    graph = ledger.neighborhood(12)
    summary = summarize(graph, 12, 0.80)
    view = visible_network(graph, 12, 1, limit=3)
    payload = network_payload(
        ledger, view, 12, 0.80, 1, summary["nodes"], summary["alerts"], frozenset({(15, 12)})
    )
    center = next(n for n in payload["nodes"] if n["id"] == 12)
    assert center["inbound"] == 2 and center["outbound"] == 4
    assert len(payload["nodes"]) == 3 and payload["total"] == 8
    assert payload["alerts"] == 2 and payload["period"] == 36
    assert {"source": 15, "target": 12, "marked": True} in payload["edges"]
    assert {(e["source"], e["target"]) for e in payload["edges"]} == set(view.edges)
    assert "label" not in json.dumps(payload, allow_nan=False)


def test_map_single_transaction(ledger: Ledger) -> None:
    view = visible_network(ledger.neighborhood(12), 12, 2, limit=1)
    payload = network_payload(ledger, view, 12, 0.80, 2, 8, 2, frozenset())
    assert payload["edges"] == [] and payload["nodes"][0]["hop"] == 0


def test_summary_and_mock(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    s = summarize(ledger.neighborhood(12), 12, 0.8)
    assert s["pattern"] == "Çoklu çıkış (fan-out)" and s["alerts"] == 2
    assert s["volume_btc"] is None and "label" not in json.dumps(s)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    draft, source = generate_report(s)
    assert "Yerel" in source and str(s["transaction_id"]) in draft.summary
    assert len(draft.model_dump()) == 4
    with pytest.raises(ValueError):
        generate_report(summarize(ledger.neighborhood(11), 11, 0.7))


def test_provider_is_optional_and_masked(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from google import genai

    captured = {}

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = self

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def generate_content(self, **kwargs: object) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(
                text=Draft(
                    summary="Özet bilgi", pattern="Çoklu çıkış", risks="İnceleme", action="Kontrol et"
                ).model_dump_json()
            )

    monkeypatch.setenv("GEMINI_API_KEY", "offline-test")
    monkeypatch.setattr(genai, "Client", FakeClient)
    evidence = summarize(ledger.neighborhood(12), 12, 0.8)
    assert generate_report(evidence)[1] == "Gemini"
    sent = str(captured["contents"])
    assert "transaction_id" not in sent and '"id": 12' not in sent and "TX00" in sent
    monkeypatch.setattr(genai, "Client", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("sensitive")))
    draft, origin = generate_report(evidence)
    assert "Yerel" in origin and "sensitive" not in draft.summary + origin


def test_dashboard() -> None:
    if not (ROOT / "models/inference_snapshot.pt").exists():
        pytest.skip("Dashboard smoke test runs after training")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=100).run()
    assert not at.exception
    assert at.slider[0].value == 0.80
    assert len(at.selectbox[1].options) > 0
    assert not any("Skor açıklaması" in item.value for item in at.markdown)
    at.toggle(key="explain_score").set_value(True).run(timeout=150)
    assert not at.exception and not at.warning
    assert any("Skor açıklaması" in item.value for item in at.markdown)
    assert any("Anonim özellikler" in item.value for item in at.markdown)
    assert any("Açıklamayı indir" in item.label for item in at.get("download_button"))
    at.toggle(key="explain_score").set_value(False).run()
    assert not at.exception and not any("Skor açıklaması" in item.value for item in at.markdown)
    at.button[0].click().run()
    assert not at.exception and "last_draft" in at.session_state
    assert at.session_state["last_draft"][-1] == "Yerel taslak"
    at.radio[0].set_value(1).run()
    assert not at.exception
    at.slider[0].set_value(1.0).run()
    assert not at.exception and len(at.info) == 1
    at.slider[0].set_value(0.85).run()
    assert not at.exception and not any("Uzman onayı" in c.value for c in at.caption)
