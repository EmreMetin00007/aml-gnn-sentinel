"""Describe two-hop evidence. Only an explicit UI request may call Gemini."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import networkx as nx
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
REPORT_FLOOR = 0.80


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    summary: str = Field(min_length=5, max_length=1200)
    pattern: str = Field(min_length=5, max_length=900)
    risks: str = Field(min_length=5, max_length=1000)
    action: str = Field(min_length=5, max_length=1000)


def describe_pattern(inbound: int, outbound: int) -> str:
    if inbound >= 4 and outbound >= 4:
        return "Çoklu giriş ve çıkış"
    if inbound >= 4:
        return "Çoklu giriş (fan-in)"
    if outbound >= 4:
        return "Çoklu çıkış (fan-out)"
    if inbound and outbound:
        return "Ara işlem"
    return "Sınırlı bağlantı"


def summarize(graph: nx.DiGraph, focus: int, threshold: float) -> dict[str, Any]:
    """graph is the entire induced two-hop graph. Bound LLM input without hiding totals."""
    tx = graph.nodes[focus]
    inbound, outbound = graph.in_degree(focus), graph.out_degree(focus)
    ranked = sorted(graph, key=lambda n: (graph.nodes[n]["hop"], -graph.nodes[n]["score"], n))
    return {
        "transaction_id": int(focus),
        "time_step": int(tx["time"]),
        "score": float(tx["score"]),
        "threshold": threshold,
        "inbound": inbound,
        "outbound": outbound,
        "pattern": describe_pattern(inbound, outbound),
        "nodes": len(graph),
        "edges": graph.number_of_edges(),
        "alerts": sum(int(graph.nodes[n]["score"] > threshold) for n in graph),
        "volume_btc": None,
        "amounts_available": False,
        "sample_omitted": max(0, len(graph) - 30),
        "transactions": [
            {
                "id": int(n),
                "hop": int(graph.nodes[n]["hop"]),
                "score": round(float(graph.nodes[n]["score"]), 6),
            }
            for n in ranked[:30]
        ],
    }


def local_draft(s: dict[str, Any]) -> Draft:
    return Draft(
        summary=(
            f"{s['time_step']}. dönemdeki {s['transaction_id']} numaralı işlemin "
            f"GraphSAGE risk skoru {s['score']:.4f}. İki adımlık ağda "
            f"{s['nodes']} işlem ve {s['edges']} yönlü bağlantı var."
        ),
        pattern=(
            f"{s['pattern']}. Seçilen işleme {s['inbound']} işlemden giriş, "
            f"{s['outbound']} işleme çıkış gözlendi. İşlem tutarları ve hesap sahipleri bilinmiyor."
        ),
        risks=(
            f"Merkez işlem dahil {s['alerts']} işlem {s['threshold']:.2f} eşiğini aşıyor. "
            "Skor inceleme önceliğini gösterir. Suç isnadı veya kalibre edilmiş olasılık olarak yorumlanamaz."
        ),
        action=(
            "Önce giriş ve çıkışların kaynak kayıtlarını doğrulayın. Bağımsız kanıtları "
            "ve işlem bağlamını inceleyin. Bildirim kararını yetkili uyum uzmanına bırakın."
        ),
    )


def generate_report(s: dict[str, Any], use_gemini: bool = True) -> tuple[Draft, str]:
    if s["score"] <= max(REPORT_FLOOR, s["threshold"]):
        raise ValueError("İşlem rapor eşiğini aşmıyor.")
    load_dotenv(ROOT / ".env", override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not use_gemini or not key:
        return local_draft(s), "Yerel taslak" if not use_gemini else "Yerel taslak · API anahtarı yok"
    # Do not send labels, raw features or original transaction identifiers to the provider.
    safe = {k: v for k, v in s.items() if k not in {"transaction_id", "transactions"}}
    safe["transactions"] = [dict(row, id=f"TX{i:02d}") for i, row in enumerate(s["transactions"])]
    prompt = (
        "Bir uyum uzmanına Türkçe bir STR/SAR ön inceleme taslağı hazırla. "
        "TX00 merkez işlem. Yalnızca verilen JSON içindeki sayıları ve topolojiyi kullan. "
        "summary özeti, pattern ağ yapısını, risks belirsizliği ve riskleri, action manuel "
        "doğrulama adımlarını içersin. Her alan en fazla iki kısa cümle olsun. "
        "Tutar, kişi, kesin suç, yasal zorunluluk veya aklama yöntemi uydurma. "
        "Model skoru kalibre edilmiş olasılık değildir. Otomatik bildirim önermeden yaz.\n"
        + json.dumps(safe, ensure_ascii=False, allow_nan=False)
    )
    try:
        from google import genai

        with genai.Client(api_key=key, http_options={"timeout": 25000}) as client:
            response = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL") or "gemini-flash-latest",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": Draft.model_json_schema(),
                },
            )
        return Draft.model_validate_json(response.text or ""), "Gemini"
    except Exception:  # noqa: BLE001 - external provider is an optional boundary
        # Never render provider errors, which may include request details.
        return local_draft(s), "Yerel taslak · Gemini yanıtı alınamadı veya doğrulanamadı"
