"""Directed neighbourhoods, bounded visualisation, and score-based work queues."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .llm_analyst import describe_pattern

RED = "#ff647c"
BLUE = "#57aaff"
MINT = "#54e0c1"
EXPLANATION_COLOR = "#ffc569"
PANEL = "#101d2e"
LIMIT = 54


@dataclass
class Ledger:
    transactions: pd.DataFrame
    graph: nx.DiGraph
    test_auc: float
    source: str

    @classmethod
    def load(cls, path: Path) -> Ledger:
        import torch

        snap = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        ids = snap["tx_id"].numpy()
        period = snap["time"].numpy()
        mask = period > snap["val_end"]
        src, dst = snap["edge_index"].numpy()
        if not np.array_equal(mask[src], mask[dst]):
            raise ValueError("Time boundary crossed")
        selected = mask[src]
        g = nx.DiGraph()
        g.add_nodes_from(ids[mask].tolist())
        g.add_edges_from(zip(ids[src[selected]].tolist(), ids[dst[selected]].tolist()))
        df = pd.DataFrame(
            {
                "id": ids[mask],
                "time": period[mask],
                "score": snap["score"].numpy()[mask],
                "label": snap["y"].numpy()[mask],
            }
        ).set_index("id")
        df["incoming"] = pd.Series(dict(g.in_degree()))
        df["outgoing"] = pd.Series(dict(g.out_degree()))
        return cls(df, g, snap["test_auc"], snap["sha256"])

    def neighborhood(self, focus: int) -> nx.DiGraph:
        # Walk both ways for review. Preserve the original directions on the induced subgraph.
        distances = nx.single_source_shortest_path_length(
            self.graph.to_undirected(as_view=True), focus, cutoff=2
        )
        group = self.graph.subgraph(distances).copy()
        for n, row in self.transactions.loc[list(group), ["time", "score"]].iterrows():
            group.nodes[n].update(time=int(row["time"]), score=float(row["score"]), hop=distances[n])
        return group


def demo_focus(ordered: pd.DataFrame) -> int:
    """Default to a high-score case with readable connectivity, never using ground truth."""
    degrees = ordered["incoming"] + ordered["outgoing"]
    connected = ordered.loc[degrees.between(5, 15)]
    return int((connected if not connected.empty else ordered).index[0])


def visible_network(
    graph: nx.DiGraph,
    focus: int,
    depth: int,
    limit: int = LIMIT,
    *,
    highlighted: frozenset[tuple[int, int]] = frozenset(),
) -> nx.DiGraph:
    if depth not in (1, 2) or limit < 1:
        raise ValueError("Invalid depth or limit")
    # Include both endpoints of each explanatory link before filling the remaining places.
    priority = {focus}
    for u, v in highlighted:
        if graph.has_edge(u, v) and max(graph.nodes[u]["hop"], graph.nodes[v]["hop"]) <= depth:
            priority.update((u, v))
    ordered = sorted(
        graph, key=lambda n: (n not in priority, graph.nodes[n]["hop"], -graph.nodes[n]["score"], n)
    )
    keep = [n for n in ordered if graph.nodes[n]["hop"] <= depth][:limit]
    if not keep or keep[0] != focus:
        raise ValueError("Invalid focal node")
    return graph.subgraph(keep).copy()


def network_payload(
    ledger: Ledger,
    view: nx.DiGraph,
    focus: int,
    threshold: float,
    depth: int,
    total: int,
    alerts: int,
    highlighted: frozenset[tuple[int, int]],
) -> dict[str, Any]:
    """Send only the bounded view, with exact degrees from the complete ledger."""
    nodes = []
    for tx, attrs in view.nodes(data=True):
        incoming, outgoing = ledger.graph.in_degree(tx), ledger.graph.out_degree(tx)
        nodes.append(
            {
                "id": tx,
                "score": attrs["score"],
                "hop": attrs["hop"],
                "inbound": incoming,
                "outbound": outgoing,
                "pattern": describe_pattern(incoming, outgoing),
            }
        )
    return {
        "focus": focus,
        "threshold": threshold,
        "period": view.nodes[focus]["time"],
        "depth": depth,
        "total": total,
        "alerts": alerts,
        "nodes": nodes,
        "edges": [{"source": a, "target": b, "marked": (a, b) in highlighted} for a, b in view.edges],
    }


def _layout(g: nx.DiGraph, focus: int) -> dict[int, np.ndarray]:
    """A seeded layout with x/y normalisation and a visual bias toward the direction of flow."""
    if len(g) == 1:
        return {focus: np.zeros(2)}
    net = g.to_undirected()
    ordered = sorted(n for n in g if n != focus)
    angles = np.linspace(0.25, 2 * math.pi + 0.25, len(ordered), endpoint=False)
    pos = {focus: np.zeros(2)}
    for n, a in zip(ordered, angles):
        radius = g.nodes[n]["hop"]
        pos[n] = radius * np.array([math.cos(a), math.sin(a)])
    pos = nx.spring_layout(net, seed=19, pos=pos, fixed=[focus], k=1.6 / math.sqrt(len(g)), iterations=90)
    xy = np.array(list(pos.values()))
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    scale = np.maximum(np.ptp(xy, axis=0), 0.20)
    return {n: (point - center) / scale * [1.64, 1.52] for n, point in pos.items()}


def network_figure(
    g: nx.DiGraph,
    focus: int,
    threshold: float,
    *,
    highlighted: frozenset[tuple[int, int]] = frozenset(),
) -> go.Figure:
    pos = _layout(g, focus)
    fig = go.Figure()
    for u, v in sorted(g.edges, key=lambda edge: edge in highlighted):
        direct = focus in (u, v)
        important = (u, v) in highlighted
        fig.add_annotation(
            x=pos[v][0],
            y=pos[v][1],
            ax=pos[u][0],
            ay=pos[u][1],
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.3,
            arrowwidth=2.8 if important else 1.75 if direct else 1.1,
            arrowcolor=EXPLANATION_COLOR if important else "#839dbb" if direct else "#49617f",
            standoff=16 if v == focus else 9,
            startstandoff=14 if u == focus else 8,
        )
    fx, fy = pos[focus]
    for size, color in [(55, "rgba(255,100,124,.10)"), (41, "rgba(255,100,124,.19)")]:
        fig.add_trace(
            go.Scatter(
                x=[fx],
                y=[fy],
                mode="markers",
                hoverinfo="skip",
                marker={"size": size, "color": color, "line_width": 0},
            )
        )
    for flagged, color, symbol in ((False, BLUE, "circle"), (True, RED, "diamond")):
        nodes = [n for n in g if (g.nodes[n]["score"] > threshold) == flagged]
        if not nodes:
            continue
        labels = [f"TX {n}" if len(g) <= 10 and g.nodes[n]["hop"] < 2 else "" for n in nodes]
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text",
                text=labels,
                textposition=["bottom center" if pos[n][1] < 0.65 else "top center" for n in nodes],
                textfont={"color": "#d6e3f6", "size": 11, "family": "Consolas, monospace"},
                marker={
                    "symbol": symbol,
                    "color": color,
                    "opacity": 1,
                    "size": [24 if n == focus else 15 if g.nodes[n]["hop"] == 1 else 11 for n in nodes],
                    "line": {"color": "#ffe4e9" if flagged else "#b3d9ff", "width": 1},
                },
                customdata=[[str(n), g.nodes[n]["score"], g.nodes[n]["hop"]] for n in nodes],
                hovertemplate="<b>TX %{customdata[0]}</b><br>Risk skoru %{customdata[1]:.4f}"
                "<br>Uzaklık %{customdata[2]} adım<extra></extra>",
            )
        )
    axis = {"visible": False, "range": [-1.12, 1.12], "fixedrange": False}
    fig.update_layout(
        template=None,
        xaxis=axis,
        yaxis=axis,
        showlegend=False,
        height=365,
        margin={"l": 8, "r": 8, "t": 4, "b": 6},
        dragmode="pan",
        hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel={"bgcolor": "#162842", "font_color": "#f0f6ff", "bordercolor": "#49617f"},
    )
    return fig
