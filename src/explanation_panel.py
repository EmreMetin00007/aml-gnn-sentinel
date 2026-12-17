"""On-demand local model explanations, kept separate from report generation."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

import streamlit as st


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_result(folder: Path, focus: int, version: tuple[int, int]) -> dict[str, Any]:
    # Loading PyG and the checkpoint is only necessary on the first explanation request.
    from .explain import explain_transaction

    return explain_transaction(focus, folder)


def explanation_control(snapshot: Path, focus: int, expected: float) -> dict[str, Any] | None:
    checkpoint = snapshot.with_name("gnn_aml_model.pt")
    if not checkpoint.is_file():
        st.caption("Skor açıklaması için models/gnn_aml_model.pt dosyası gerekli.")
        return None
    if not st.toggle(
        "Skoru açıkla",
        key="explain_score",
        help="GNNExplainer, seçilen işlemin skorunu yerel olarak inceler. Veri dışarı gönderilmez.",
    ):
        return None
    try:
        version = (snapshot.stat().st_mtime_ns, checkpoint.stat().st_mtime_ns)
        with st.spinner("GNNExplainer bağlantıları ve özellikleri inceliyor…"):
            result = _cached_result(snapshot.parent, focus, version)
        if not math.isclose(expected, result["score"], abs_tol=5e-5):
            raise ValueError("Score mismatch")
        return result
    except (
        OSError,
        EOFError,
        ImportError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        pickle.UnpicklingError,
    ):
        st.warning(
            "Açıklama doğrulanamadı. Model ve tahmin dosyalarının aynı eğitime ait olduğunu kontrol edin."
        )
        return None


def _fmt(value: float, *, signed: bool = False) -> str:
    return format(value, "+.4f" if signed else ".4f").replace(".", ",")


def _ranking(rows: list[dict[str, Any]], *, links: bool) -> str:
    heading = "Öncül işlemlerin bağlantıları" if links else "Anonim özellikler"
    body = []
    for item in rows:
        label = f"{item['source']} → {item['target']}" if links else item["feature"]
        amount = item["mask"]
        body.append(
            f'<tr><th scope="row">{label}</th><td><span class="mask-meter"><i style="width:{amount * 100:.2f}%">'
            f"</i></span>{_fmt(amount)}</td><td>{_fmt(item['delta'], signed=True)}</td></tr>"
        )
    panel = "edges" if links else "features"
    return (
        f'<table class="xai-table {panel}"><caption>{heading}</caption><thead><tr>'
        f"<th>{'Kaynak → Hedef' if links else 'Sütun'}</th><th>Maske</th><th>Δ skor</th>"
        "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
    )


def _change_note(rows: list[dict[str, Any]], before: float, threshold: float) -> str:
    """Describe the largest observed absolute shift among the displayed interventions."""
    item = max(rows, key=lambda row: abs(row["delta"]))
    after = item["score_without"]
    change = (
        f"{item['feature']} eğitim ortalamasına getirildiğinde"
        if "feature" in item
        else f"{item['source']} → {item['target']} bağlantısı çıkarıldığında"
    )
    verdict = "eşik üstünde kalıyor" if after > threshold else "eşiği aşmıyor"
    return f"{change} skor {_fmt(before)} → **{_fmt(after)}**. Yeni skor {verdict}."


def explanation_panel(data: dict[str, Any], hidden: int, threshold: float) -> None:
    links = data["links"]
    focus = data["transaction_id"]
    with st.container(border=True, key="explanation"):
        st.markdown(
            f'<div class="heading"><h2>Skor açıklaması</h2><span class="kicker">GNNExplainer · TX {focus}</span></div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Doğrulanan skor {_fmt(data['score'])} · {data['nodes']} işlem · "
            f"{data['edges']} yönlü bağlantı · {data['input_features']} özellik"
        )
        left, right = st.columns([1.2, 1], gap="medium")
        with left:
            if links:
                st.markdown(_ranking(links, links=True), unsafe_allow_html=True)
                st.markdown(_change_note(links, data["score"], threshold))
                if hidden:
                    st.caption(f"{hidden} bağlantı harita dışında. İki adımlı görünümü seçebilirsiniz.")
            elif not data["edges"]:
                st.info(
                    "Bu işleme gelen bağlantı yok. GraphSAGE skoru yalnızca işlemin kendi "
                    "özelliklerinden hesapladı. Giden bağlantılar bu skoru etkilemiyor."
                )
            else:
                st.caption("Pozitif bağlantı ağırlığı bulunmadı.")
        with right:
            if data["features"]:
                st.markdown(_ranking(data["features"], links=False), unsafe_allow_html=True)
                st.markdown(_change_note(data["features"], data["score"], threshold))
            else:
                st.caption("Pozitif özellik ağırlığı bulunmadı.")
        st.markdown(
            '<div class="note"><strong>Maske</strong> modelin sınıf kararını korumak için seçtiği ağırlıktır '
            "(0–1). <strong>Δ skor</strong> tek bir bağlantı çıkarıldığında ya da bir özellik eğitim "
            "ortalamasına getirildiğinde oluşan değişimdir. Eksi değer skorun düştüğünü gösterir. "
            "Her tablonun altında listelenen en büyük mutlak değişim gösterilir.</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Açıklama nasıl hesaplandı?"):
            st.write(
                f"İki katmanlı GraphSAGE için yalnızca seçilen işleme ulaşan en fazla iki adımlık "
                f"yollar incelendi. Görüntü filtresi ve risk eşiği bu hesabı değiştirmez. "
                f"Modelin 0,50 kesimindeki sınıfı açıklanır. Her biri {data['epochs']} adımlık "
                f"{len(data['seeds'])} çalışmanın ortanca maske değerlerinden en yüksek beşi gösterilir."
            )
            st.write(
                "F01–F93, model girdisindeki anonim sütunlardır. Özellik deneyi aynı sütunu tüm "
                "öncüllerde ve merkezde değiştirir. Maske büyüklüğü yüzde katkı vermez. "
                "Değişimler toplanamaz ve suç veya nedensellik kanıtı oluşturmaz."
            )
        st.download_button(
            "Açıklamayı indir",
            json.dumps(
                {**data, "review_threshold": threshold}, ensure_ascii=False, indent=2, allow_nan=False
            ),
            file_name=f"gnnexplainer-{focus}.json",
            mime="application/json",
            icon=":material/download:",
            on_click="ignore",
        )
