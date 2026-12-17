"""Streamlit transaction review console for local Elliptic snapshots."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.explanation_panel import explanation_control, explanation_panel
from src.graph_viz import Ledger, demo_focus, network_payload, visible_network
from src.llm_analyst import REPORT_FLOOR, Draft, generate_report, summarize

BASE = Path(__file__).resolve().parent
SNAPSHOT = BASE / "models/inference_snapshot.pt"
METRICS = BASE / "models/metrics.json"
st.set_page_config(
    page_title="Sentinel · İşlem inceleme",
    page_icon=":material/hub:",
    layout="wide",
)


def number(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def decimal(value: float, places: int = 3) -> str:
    return f"{value:.{places}f}".replace(".", ",")


@st.cache_resource(show_spinner="İşlem ağı yükleniyor…")
def load(version: tuple[int, int]) -> tuple[Ledger, dict[str, Any]]:
    ledger = Ledger.load(SNAPSHOT)
    report = json.loads(METRICS.read_text(encoding="utf-8"))
    if ledger.source != report["sha256"] or ledger.test_auc != report["graphsage"]["test"]["roc_auc"]:
        raise ValueError("Tahmin dosyası ile doğrulama raporu farklı eğitimlerden geliyor.")
    return ledger, report


def html(body: str) -> None:
    st.markdown(body, unsafe_allow_html=True)


def masthead() -> None:
    html("""<header class="mast">
      <div class="brand"><svg viewBox="0 0 40 40" fill="currentColor" aria-hidden="true">
      <path d="M3 11 20 1l17 10-7 4-10-6-10 6 20 12-7 4L3 19Z"/>
      <path d="M37 29 20 39 3 29l7-4 10 6 10-6-20-12 7-4 20 12Z" opacity=".8"/>
      </svg>Sentinel</div>
      <h1>İşlem ağı</h1>
      <div class="context"><span><b>₿</b> Bitcoin</span><span>Elliptic v1</span>
      <span class="model"><i></i> GraphSAGE</span></div></header>""")


def filters(df: pd.DataFrame) -> tuple[float, pd.DataFrame, int | None, int, pd.Series, Any]:
    with st.container(key="filters"):
        period_col, tx_col, risk_col, depth_col, explain_col = st.columns(
            [1.05, 1.48, 1.26, 1.04, 0.86], vertical_alignment="center"
        )
        with risk_col:
            threshold = st.slider(
                "Risk eşiği",
                0.01,
                1.00,
                0.80,
                0.01,
                format="%.2f",
            )
        candidates = df[df.score > threshold].sort_values("score", ascending=False)
        counts = candidates.groupby("time").size().reindex(range(35, 50), fill_value=0)
        with period_col:
            selected = st.selectbox(
                "Test dönemi",
                [0] + list(range(35, 50)),
                format_func=lambda t: "Tüm dönemler" if t == 0 else f"Dönem {t}",
            )
        if selected:
            candidates = candidates[candidates.time == selected]
        focus = None
        with tx_col:
            if not candidates.empty:
                ids = candidates.index.tolist()
                # A new option list needs a new widget identity. Otherwise the browser
                # can retain a transaction that no longer belongs to the active period.
                previous_key = st.session_state.get("selector_key", "transaction")
                current = st.session_state.get(previous_key)
                default = current if current in candidates.index else demo_focus(candidates)
                selector_key = f"transaction-{selected}-{threshold:.2f}"
                st.session_state.selector_key = selector_key
                scores = candidates.score.to_dict()
                focus = st.selectbox(
                    "İşlem kimliği",
                    ids,
                    key=selector_key,
                    index=ids.index(default),
                    format_func=lambda n: f"{n}  ·  {decimal(scores[n], 4)}",
                )
            else:
                st.caption("Bu aralıkta eşik üstü işlem yok.")
        with depth_col:
            depth = st.radio(
                "Ağ derinliği",
                [1, 2],
                index=1,
                horizontal=True,
                format_func=lambda n: f"{n} adım",
                width="stretch",
            )
        return threshold, candidates, focus, depth, counts, explain_col


def bars(counts: pd.Series, title: str, selected: int | None = None) -> str:
    peak = max(1, int(counts.max()))
    columns = ""
    for i, (period, count) in enumerate(counts.items()):
        height = 38 * int(count) / peak
        opacity = 1 if selected is None or selected == period else 0.32
        columns += (
            f'<rect x="{i * 7}" y="{40 - height:.2f}" width="4.3" height="{height:.2f}" '
            f'rx="1.5" fill="currentColor" opacity="{opacity}">'
            f"<title>Dönem {period} · {number(count)}</title></rect>"
        )
    return f'<svg viewBox="0 0 105 42" role="img" aria-label="{title}">{columns}</svg>'


@st.cache_data(show_spinner=False, max_entries=2)
def curves(scores: pd.Series, labels: pd.Series) -> tuple[str, str]:
    """Render miniature test curves at distinct thresholds, with tied scores grouped."""
    known = labels != -1
    ranked = scores[known].sort_values(ascending=False)
    positive = labels.loc[ranked.index].eq(1)
    last = ~ranked.duplicated(keep="last")
    tp = positive.cumsum()[last]
    fp = (~positive).cumsum()[last]
    if not len(tp) or not tp.iloc[-1] or not fp.iloc[-1]:
        return "", ""
    recall = tp / tp.iloc[-1]
    result = []
    for name, x, y, start in (
        ("ROC", fp / fp.iloc[-1], recall, 39),
        ("PR", recall, tp / (tp + fp), 3),
    ):
        # Preserve the envelope of each pixel column, including vertical steps.
        points = pd.DataFrame({"x": (x * 100).round(), "y": 39 - y * 36})
        path = f"M2 {start}"
        for px, group in points.groupby("x"):
            for py in (group.y.min(), group.y.max()):
                path += f" L{px + 2:.0f} {py:.1f}"
        result.append(
            f'<svg viewBox="0 0 105 42" role="img" aria-label="Test {name} eğrisi">'
            f"<title>Etiketli test işlemleri · {name} eğrisi</title>"
            f'<defs><linearGradient id="fill-{name}" x2="0" y2="1">'
            '<stop stop-color="currentColor" stop-opacity=".26"/>'
            '<stop offset="1" stop-color="currentColor" stop-opacity=".01"/></linearGradient></defs>'
            f'<path d="{path} V41 H2 Z" fill="url(#fill-{name})"/>'
            f'<path d="{path}" stroke="currentColor" fill="none" stroke-width="1.9" '
            'stroke-linejoin="round" stroke-linecap="round"/></svg>'
        )
    return result[0], result[1]


def metrics(df: pd.DataFrame, alerts: pd.DataFrame, counts: pd.Series, report: dict[str, Any]) -> None:
    gnn = report["graphsage"]["test"]
    roc, pr = curves(df.score, df.label)
    period = int(alerts.time.iloc[0]) if len(alerts) and len(alerts) < counts.sum() else None
    cards = [
        (
            "Toplam işlem",
            number(report["nodes"]),
            f"{number(len(df))} test işlemi",
            bars(df.groupby("time").size(), "Dönemlere göre test işlemleri"),
            "blue",
        ),
        (
            "Eşik üstü işlem",
            number(len(alerts)),
            f"{number(int((alerts.label == -1).sum()))} etiketsiz",
            bars(counts, "Dönemlere göre uyarılar", period),
            "danger",
        ),
        ("ROC-AUC", decimal(gnn["roc_auc"], 4), "Tüm test dönemleri", roc, "lime"),
        ("PR-AUC", decimal(gnn["pr_auc"], 4), f"{number(gnn['n'])} etiketli işlem", pr, "violet"),
    ]
    content = "".join(
        f'<div class="kpi {color}"><div><span>{name}</span><b>{value}</b><small>{note}</small></div>'
        f"{chart}</div>"
        for name, value, note, chart, color in cards
    )
    html(f'<section class="metrics">{content}</section>')


def show_network(payload: dict[str, Any]) -> None:
    """Only a deliberate refocus on an eligible transaction changes the report target."""

    def refocus() -> None:
        value = st.session_state.network_map.refocus
        if any(n["id"] == value and n["score"] > payload["threshold"] for n in payload["nodes"]):
            st.session_state[st.session_state.selector_key] = value

    component = st.components.v2.component(
        "sentinel_network",
        html='<div class="workspace"></div>',
        js=(BASE / "src/network.js").read_text(encoding="utf-8"),
        css=(BASE / "src/network.css").read_text(encoding="utf-8"),
    )
    component(key="network_map", data=payload, on_refocus_change=refocus)


def reports(s: dict[str, Any], source: str) -> None:
    focus = s["transaction_id"]
    key = (source, focus, s["threshold"], s["score"])
    with st.container(border=True, key="report"):
        html(
            f'<div class="heading"><h2>Uyumluluk raporu</h2><span class="small">STR / SAR · TX {focus}</span></div>'
        )
        if s["score"] <= REPORT_FLOOR:
            st.info("Taslak yalnızca risk skoru 0,80 üzerinde olan işlemler için hazırlanır.")
            return
        left, right = st.columns([1.2, 1], vertical_alignment="center")
        with left:
            remote = st.checkbox(
                "Gemini ile hazırla",
                value=False,
                help="Yalnızca anonim ağ özeti gönderilir. API anahtarı .env dosyasından okunur.",
            )
            st.caption(
                "Kimlikleri maskelenmiş özet Google Gemini'ye gönderilir."
                if remote
                else "Yerel şablon kullanılır. Ağ verisi cihazdan çıkmaz."
            )
        with right:
            if st.button(
                ("Gemini ile taslak oluştur" if remote else "Taslak oluştur"),
                type="primary",
                width="stretch",
                icon=":material/description:",
            ):
                with st.spinner("Taslak hazırlanıyor…"):
                    draft, origin = generate_report(s, use_gemini=remote)
                    st.session_state["last_draft"] = (key, remote, draft.model_dump(), origin)
        current = st.session_state.get("last_draft")
        if current and current[:2] == (key, remote):
            draft = Draft.model_validate(current[2])
            st.caption(f"{current[3]}  ·  TX {focus}  ·  Uzman onayı gerekir")
            blocks = [
                ("Özet", draft.summary),
                ("Tespit edilen desen", draft.pattern),
                ("Risk faktörleri", draft.risks),
                ("Önerilen aksiyon", draft.action),
            ]
            cols = st.columns(2)
            for i, (heading, body) in enumerate(blocks):
                with cols[i % 2]:
                    html(f'<div class="kicker">{heading}</div><div class="copy">{escape(body)}</div>')
            document = f"STR / SAR TASLAĞI • TX {focus} • {current[3]}\n\n" + "\n\n".join(
                f"{title}\n{value}" for title, value in blocks
            )
            st.download_button(
                "Taslağı indir",
                document,
                file_name=f"taslak-{focus}.txt",
                mime="text/plain",
                icon=":material/download:",
            )


def benchmarks(report: dict[str, Any]) -> None:
    with st.expander("Model karşılaştırması ve hata analizi"):
        st.caption("Eğitim 1–29 · Doğrulama 30–34 · Test 35–49. Eşikler doğrulama F1 skoruna göre seçildi.")
        rows = []
        for name, key, split in [
            ("GraphSAGE", "graphsage", "test"),
            ("XGBoost", "xgboost", "test"),
            ("GraphSAGE · 0,80", "graphsage", "test_080"),
        ]:
            r = report[key][split]
            rows.append(
                {
                    "Model": name,
                    "Eşik": r["threshold"],
                    "ROC-AUC": r["roc_auc"],
                    "PR-AUC": r["pr_auc"],
                    "F1": r["f1"],
                    "Kesinlik": r["precision"],
                    "Duyarlılık": r["recall"],
                    "Yanlış alarm": r["fp"],
                    "Kaçırılan": r["fn"],
                }
            )
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
        st.caption(
            "PR-AUC, kesinlik ve duyarlılık eğrisinin trapez alanıdır. Yalnızca etiketli işlemler "
            "değerlendirildi. Bilinmeyen etiketler performansı farklılaştırabilir."
        )
        st.download_button(
            "Metrikleri indir", json.dumps(report, indent=2), "metrics.json", "application/json"
        )


def main() -> None:
    html(f"<style>{(BASE / 'src/style.css').read_text(encoding='utf-8')}</style>")
    if not (SNAPSHOT.is_file() and METRICS.is_file()):
        masthead()
        st.info(
            "Model çıktıları henüz yok. Colab defterini çalıştırıp models klasörünü buraya kopyalayın "
            "veya proje dizininde aşağıdaki komutu çalıştırın."
        )
        st.code("python -m src.gnn_model --device auto", language="bash")
        return
    ledger, report = load((SNAPSHOT.stat().st_mtime_ns, METRICS.stat().st_mtime_ns))
    masthead()
    summary = st.empty()
    threshold, alerts, focus, depth, counts, explain_col = filters(ledger.transactions)
    with summary.container():
        metrics(ledger.transactions, alerts, counts, report)
    if focus is None:
        st.info("Bu filtrelerle incelenecek işlem yok. Eşiği düşürün veya başka bir dönem seçin.")
        benchmarks(report)
        return
    graph = ledger.neighborhood(focus)
    s = summarize(graph, focus, threshold)
    with explain_col:
        explanation = explanation_control(SNAPSHOT, focus, s["score"])
    links = explanation["links"] if explanation else []
    highlighted = frozenset((item["source"], item["target"]) for item in links)
    view = visible_network(graph, focus, depth, highlighted=highlighted)
    hidden = sum(not view.has_edge(u, v) for u, v in highlighted)
    show_network(
        network_payload(
            ledger,
            view,
            focus,
            threshold,
            depth,
            s["nodes"],
            s["alerts"],
            highlighted,
        )
    )
    if explanation:
        explanation_panel(explanation, hidden, threshold)
    reports(s, ledger.source)
    with st.expander("İşlem kayıtları ve ağ özeti"):
        st.caption(
            "Harita, merkeze en yakın en fazla 54 işlemi gösterir. Profildeki ağ toplamları ve rapor "
            "iki adımın tamamını kapsar. Her düğüm bir Bitcoin işlemidir. Tutar verisi yoktur. "
            "Skor bir inceleme önceliğidir ve suç kanıtı sunmaz. "
            "Çoklu giriş ve çıkış için en az dört bağlantı aranır. Bu kural yalnızca ağ yapısını betimler."
        )
        rows = [
            {
                "İşlem": str(n),
                "Adım": a["hop"],
                "Skor": round(a["score"], 5),
                "Eşik üstü": a["score"] > threshold,
            }
            for n, a in graph.nodes(data=True)
        ]
        st.dataframe(
            pd.DataFrame(rows).sort_values(["Adım", "Skor"], ascending=[True, False]),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Ağ özetini indir",
            json.dumps(s, indent=2, ensure_ascii=False),
            file_name=f"tx-{focus}.json",
            mime="application/json",
        )
    benchmarks(report)


if __name__ == "__main__":
    main()
