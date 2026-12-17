"""Streamlit transaction review console for local Elliptic snapshots."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.explanation_panel import explanation_control, explanation_panel
from src.graph_viz import LIMIT, Ledger, demo_focus, network_figure, visible_network
from src.llm_analyst import REPORT_FLOOR, Draft, generate_report, summarize

BASE = Path(__file__).resolve().parent
SNAPSHOT = BASE / "models/inference_snapshot.pt"
METRICS = BASE / "models/metrics.json"
st.set_page_config(
    page_title="Sentinel · İşlem inceleme",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="auto",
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
    html(
        '<div class="mast"><div><div class="kicker">Bitcoin &nbsp; / &nbsp; Elliptic</div>'
        "<h1>İşlem ağı incelemesi</h1></div>"
        '<div class="period">GraphSAGE &nbsp;·&nbsp; Test dönemleri 35–49</div></div>'
    )


def filters(df: pd.DataFrame) -> tuple[float, pd.DataFrame, int | None, int]:
    with st.sidebar:
        html("""<div class="brand"><svg width="43" height="44" viewBox="0 0 44 44" aria-hidden="true">
        <path fill="#133e43" stroke="#58dac4" stroke-width="2" d="M22 2 39 11v18L22 41 5 29V11Z"/>
        <path stroke="#58dac4" stroke-width="2" fill="none" d="m13 26 9-12 9 12H13"/>
        <g fill="#8bf9e4"><circle cx="13" cy="26" r="3.5"/><circle cx="22" cy="14" r="3.5"/>
        <circle cx="31" cy="26" r="3.5"/></g></svg>
        <div><strong>SENTINEL</strong><small>Finansal suç analizi</small></div></div>
        <div class="kicker">İnceleme kuyruğu</div>""")
        threshold = st.slider(
            "Risk eşiği",
            0.01,
            1.00,
            0.80,
            0.01,
            format="%.2f",
            help="Yalnızca skoru eşikten yüksek işlemler listelenir.",
        )
        candidates = df[df.score > threshold].sort_values("score", ascending=False)
        counts = candidates.groupby("time").size().reindex(range(35, 50), fill_value=0)
        selected = st.selectbox(
            "Test dönemi",
            [0] + list(range(35, 50)),
            format_func=lambda t: "Tüm dönemler" if t == 0 else f"Dönem {t}",
        )
        if selected:
            candidates = candidates[candidates.time == selected]
        focus = None
        if not candidates.empty:
            ids = candidates.index.tolist()
            default = demo_focus(candidates)
            score_map = candidates.score.to_dict()
            focus = st.selectbox(
                "İşlem kimliği",
                ids,
                index=ids.index(default),
                format_func=lambda n: f"{n}  ·  {decimal(score_map[n], 4)}",
            )
        else:
            st.caption("Bu aralıkta eşik üstü işlem yok.")
        depth = st.radio("Ağ derinliği", [1, 2], index=1, horizontal=True, format_func=lambda n: f"{n} adım")
        st.divider()
        html('<div class="title">Dönemlere göre uyarı</div>')
        peak = max(1, int(counts.max()))
        bars = "".join(
            f'<div title="Dönem {t} · {count} uyarı" '
            f'style="height:{100 * count / peak:.1f}%;background:'
            f'{"#5adcc3" if t == selected or not selected else "#42637b"}"></div>'
            for t, count in counts.items()
        )
        html(
            f'<div class="series">{bars}</div><div class="ticks"><span>35</span>'
            "<span>42</span><span>49</span></div>"
        )
        st.caption(
            f"En çok uyarı  ·  Dönem {counts.idxmax()}  ·  {number(peak)} işlem"
            if counts.sum()
            else "Uyarı yok"
        )
        html(
            '<div class="note">Kaynak &nbsp;·&nbsp; Elliptic v1<br>'
            "Her düğüm anonim bir Bitcoin işlemini temsil eder. Tutar bilgisi paylaşılmamıştır.</div>"
        )
        return threshold, candidates, focus, depth


def metrics(df: pd.DataFrame, alerts: pd.DataFrame, report: dict[str, Any]) -> None:
    gnn = report["graphsage"]["test"]
    cards = [
        ("Toplam işlem", number(report["nodes"]), f"{number(len(df))} test işlemi", ""),
        (
            "Eşik üstü işlem",
            number(len(alerts)),
            f"{number(int((alerts.label == -1).sum()))} etiketsiz",
            "danger",
        ),
        ("ROC-AUC", decimal(gnn["roc_auc"], 4), "GraphSAGE · tüm test", "teal"),
        ("PR-AUC", decimal(gnn["pr_auc"], 4), f"{number(gnn['n'])} etiketli test işlemi", ""),
    ]
    content = "".join(
        f'<div class="kpi"><div>{name}</div><b class="{color}">{value}</b><small>{note}</small></div>'
        for name, value, note, color in cards
    )
    html(f'<div class="metrics">{content}</div>')


def detail(s: dict[str, Any]) -> None:
    score, threshold = s["score"], s["threshold"]
    html(f"""<div class="heading"><h2>İşlem profili</h2><span class="small">Dönem {s["time_step"]}</span></div>
    <div class="score danger">{decimal(score, 4)}</div>
    <div class="track"><div style="width:{score * 100:.3f}%"></div><i style="left:{threshold * 100:.1f}%"></i></div>
    <div class="small">Risk skoru &nbsp;·&nbsp; Eşik {decimal(threshold, 2)}</div>""")
    rows = [
        ("Gelen bağlantı", s["inbound"]),
        ("Giden bağlantı", s["outbound"]),
        ("İki adımda işlem", number(s["nodes"])),
        ("Eşik üstü", number(s["alerts"])),
    ]
    html(
        "".join(
            f'<div class="detail"><span>{key}</span><strong>{value}</strong></div>' for key, value in rows
        )
        + f'<div class="observation"><b>{s["pattern"]}</b></div>'
    )
    st.caption("Skor inceleme önceliğini gösterir. Etiket veya suç kanıtı olarak kullanılamaz.")


def reports(s: dict[str, Any], source: str) -> None:
    focus = s["transaction_id"]
    key = (source, focus, s["threshold"], s["score"])
    with st.container(border=True, key="report"):
        html(
            '<div class="heading"><h2>Uyumluluk raporu</h2><span class="small">STR / SAR · Ön inceleme</span></div>'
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
                "AI Uyumluluk Raporu Oluştur", type="primary", width="stretch", icon=":material/description:"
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
    threshold, alerts, focus, depth = filters(ledger.transactions)
    masthead()
    metrics(ledger.transactions, alerts, report)
    if focus is None:
        st.info("Bu filtrelerle incelenecek işlem yok. Eşiği düşürün veya başka bir dönem seçin.")
        benchmarks(report)
        return
    graph = ledger.neighborhood(focus)
    s = summarize(graph, focus, threshold)
    left, right = st.columns([2.3, 1], gap="medium")
    with right, st.container(border=True, key="details"):
        detail(s)
        explanation = explanation_control(SNAPSHOT, focus, s["score"])
    links = explanation["links"] if explanation else []
    highlighted = frozenset((item["source"], item["target"]) for item in links)
    view = visible_network(graph, focus, depth, highlighted=highlighted)
    hidden = sum(not view.has_edge(u, v) for u, v in highlighted)
    with left, st.container(border=True, key="network"):
        html(f'<div class="heading"><h2>Bağlantı haritası</h2><span class="teal">TX {focus}</span></div>')
        fig = network_figure(view, focus, threshold, highlighted=highlighted)
        st.plotly_chart(
            fig,
            theme=None,
            width="stretch",
            key=f"graph-{focus}-{depth}",
            config={
                "displaylogo": False,
                "scrollZoom": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
            },
        )
        highlight_label = (
            '<span><i class="highlight">→</i> GNNExplainer</span>' if len(highlighted) > hidden else ""
        )
        html(
            '<div class="legend"><span><i class="hot">◆</i> Eşik üstü</span>'
            "<span><i>●</i> Eşik altı veya eşit</span><span>→ BTC akışı</span>"
            f"{highlight_label}<span>{len(view)} işlem · {view.number_of_edges()} bağlantı</span></div>"
        )
    if sum(graph.nodes[n]["hop"] <= depth for n in graph) > LIMIT:
        st.caption(f"Harita {LIMIT} işlemle sınırlı. Profil ve rapor iki adımın tamamını kapsıyor.")
    if explanation:
        explanation_panel(explanation, hidden, threshold)
    reports(s, ledger.source)
    with st.expander("İşlem kayıtları ve ağ özeti"):
        st.caption(
            "Oklar veri setindeki akış yönünü, kalın çizgiler merkezle doğrudan bağlantıyı gösterir. "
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
