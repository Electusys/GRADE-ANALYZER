"""Gemini API ile semantik kod incelemesi; 503'te retry + yedek model; API yoksa ML yedek."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

from modules.analyzer import CodeSummary, PairReport

# Önce 3.8 Flash; yoğunlukta sırayla yedek modellere düş
MODEL_CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-2.0-flash",
    "gemini-flash-latest",
]

MAX_RETRIES = 3
RETRY_WAIT_SEC = 2.0


@dataclass
class AIReviewBundle:
    """AI / yedek yorum paketi."""

    aktif: bool
    kaynak: str  # "gemini" | "ml_fallback"
    ogrenci_yorumlari: dict[str, str]
    cift_yorumlari: dict[tuple[str, str], str]
    sinif_ozeti: str
    hata: str | None = None
    kullanilan_model: str | None = None


def _ml_fallback_student(summary: CodeSummary, kume_etiketi: str | None = None) -> str:
    parcalar = [
        f"{summary.uygunluk}.",
        f"Yapı: {summary.yapi_ozeti}.",
        f"Kalite: {summary.kalite}.",
    ]
    if kume_etiketi:
        parcalar.append(f"ML kümesi: {kume_etiketi}.")
    parcalar.append(
        "Gemini şu an yoğun veya anahtar yok; ML tabanlı yedek yorum gösteriliyor."
    )
    return " ".join(parcalar)


def _ml_fallback_pair(pair: PairReport) -> str:
    return (
        f"ML/AST analizi: genel %{pair.genel}, algoritma (AST) %{pair.algoritma}, "
        f"TF-IDF cosine %{pair.ml_cosine:.1f}, isim %{pair.isimler}. "
        f"{pair.aciklama} "
        "Gemini yoğunluk/hata nedeniyle canlı LLM yorumu alınamadı."
    )


def _ml_fallback_class(summaries: list[CodeSummary], clusters: dict[int, list[str]]) -> str:
    n = len(summaries)
    uygun = sum(1 for s in summaries if s.uygunluk == "Ödeve uygun")
    kume_metin = "; ".join(
        f"Küme {k + 1}: {', '.join(v)}" for k, v in sorted(clusters.items())
    ) or "küme oluşmadı"
    return (
        f"Sınıfta {n} ödev incelendi; {uygun} tanesi ödeve uygun göründü. "
        f"scikit-learn kümeleme sonucu → {kume_metin}. "
        "Gemini yanıt vermezse bu ML özeti kullanılır."
    )


def _is_retryable(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("503", "unavailable", "high demand", "resource_exhausted", "429", "quota")
    )


def _call_gemini(api_key: str, prompt: str) -> tuple[str, str]:
    """Retry + model yedeği ile Gemini çağrısı. (metin, kullanılan_model) döner."""
    from google import genai

    client = genai.Client(api_key=api_key)
    last_error: BaseException | None = None

    for model in MODEL_CANDIDATES:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "temperature": 0.3,
                        "max_output_tokens": 2048,
                    },
                )
                text = (response.text or "").strip()
                if not text:
                    raise RuntimeError("Gemini boş yanıt döndürdü.")
                return text, model
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if _is_retryable(exc) and attempt < MAX_RETRIES:
                    time.sleep(RETRY_WAIT_SEC * attempt)
                    continue
                # Bu modelde kalıcı hata / retry bitti → sıradaki modele geç
                if _is_retryable(exc):
                    break
                # Retry edilemeyen hatalarda da diğer modele dene (model not found vb.)
                break

    raise RuntimeError(
        f"Tüm Gemini modelleri başarısız. Son hata: {last_error}"
    ) from last_error


def _extract_json_object(text: str) -> dict:
    """Model çıktısından JSON nesnesini ayıklar."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        data = json.loads(match.group(0))
        if isinstance(data, dict):
            return data
    raise ValueError("Gemini yanıtından JSON okunamadı.")


def review_with_ai(
    files: dict[str, str],
    summaries: list[CodeSummary],
    alerts: list[PairReport],
    clusters: dict[int, list[str]],
    api_key: str | None = None,
) -> AIReviewBundle:
    """Gemini ile yorum üretir; anahtar yoksa veya hata olursa ML yedeğine düşer."""
    key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()

    file_to_cluster: dict[str, str] = {}
    for cid, members in clusters.items():
        etiket = f"Küme {cid + 1}"
        for m in members:
            file_to_cluster[m] = etiket

    if not key:
        return AIReviewBundle(
            aktif=False,
            kaynak="ml_fallback",
            ogrenci_yorumlari={
                s.dosya: _ml_fallback_student(s, file_to_cluster.get(s.dosya))
                for s in summaries
            },
            cift_yorumlari={(p.dosya_a, p.dosya_b): _ml_fallback_pair(p) for p in alerts},
            sinif_ozeti=_ml_fallback_class(summaries, clusters),
            hata=None,
        )

    # Tek (veya az) istekte toplu üretim → 503 riskini azaltır
    ogrenci_blok = []
    for s in summaries:
        kod = files.get(s.dosya, "")[:2000]
        ogrenci_blok.append(
            f"### {s.dosya}\nÖzet: {s.yapi_ozeti} | {s.uygunluk} | {s.kalite}\n"
            f"```python\n{kod}\n```"
        )

    cift_blok = []
    for p in alerts:
        cift_blok.append(
            f"### {p.dosya_a} vs {p.dosya_b}\n"
            f"Skorlar: genel %{p.genel}, AST %{p.algoritma}, "
            f"TF-IDF %{p.ml_cosine}, isim %{p.isimler}\n"
            f"--- A ---\n```python\n{p.kod_a[:1500]}\n```\n"
            f"--- B ---\n```python\n{p.kod_b[:1500]}\n```"
        )

    kume_satir = "\n".join(
        f"- Küme {k + 1}: {', '.join(v)}" for k, v in sorted(clusters.items())
    )

    prompt = (
        "Sen bir programlama dersi asistanısın. Türkçe yanıt ver.\n"
        "Aşağıdaki öğrenci ödevlerini incele ve SADECE geçerli bir JSON nesnesi döndür "
        "(markdown kod çiti kullanma).\n"
        "Şema:\n"
        "{\n"
        '  "ogrenci_yorumlari": {"dosya_adi.py": "1-2 cümlelik değerlendirme ve öneri"},\n'
        '  "cift_yorumlari": {"dosyaA.py||dosyaB.py": "kopya şüphesi açıklaması 2-3 cümle"},\n'
        '  "sinif_ozeti": "tek paragraf sınıf genel değerlendirmesi"\n'
        "}\n"
        "Kurallar: Cevabı hazır kod olarak verme; kopya için 'kanıt değil, inceleme sinyali' de.\n\n"
        f"## Öğrenci kodları\n{chr(10).join(ogrenci_blok)}\n\n"
        f"## Yüksek riskli çiftler\n{chr(10).join(cift_blok) if cift_blok else '(yok)'}\n\n"
        f"## ML kümeleri\n{kume_satir}\n"
    )

    try:
        raw, model_used = _call_gemini(key, prompt)
        data = _extract_json_object(raw)

        ogrenci_yorumlari = {
            s.dosya: str(
                (data.get("ogrenci_yorumlari") or {}).get(s.dosya)
                or _ml_fallback_student(s, file_to_cluster.get(s.dosya))
            )
            for s in summaries
        }

        raw_ciftler = data.get("cift_yorumlari") or {}
        cift_yorumlari: dict[tuple[str, str], str] = {}
        for p in alerts:
            key_ab = f"{p.dosya_a}||{p.dosya_b}"
            key_ba = f"{p.dosya_b}||{p.dosya_a}"
            text = raw_ciftler.get(key_ab) or raw_ciftler.get(key_ba) or _ml_fallback_pair(p)
            cift_yorumlari[(p.dosya_a, p.dosya_b)] = str(text)

        sinif_ozeti = str(data.get("sinif_ozeti") or _ml_fallback_class(summaries, clusters))

        return AIReviewBundle(
            aktif=True,
            kaynak="gemini",
            ogrenci_yorumlari=ogrenci_yorumlari,
            cift_yorumlari=cift_yorumlari,
            sinif_ozeti=sinif_ozeti,
            hata=None,
            kullanilan_model=model_used,
        )
    except Exception as exc:  # noqa: BLE001
        return AIReviewBundle(
            aktif=False,
            kaynak="ml_fallback",
            ogrenci_yorumlari={
                s.dosya: _ml_fallback_student(s, file_to_cluster.get(s.dosya))
                for s in summaries
            },
            cift_yorumlari={(p.dosya_a, p.dosya_b): _ml_fallback_pair(p) for p in alerts},
            sinif_ozeti=_ml_fallback_class(summaries, clusters),
            hata=(
                f"Gemini şu an yoğun veya geçici hata verdi ({type(exc).__name__}). "
                "ML yedek moda geçildi — birkaç dakika sonra 'Analizi Başlat' ile tekrar deneyin."
            ),
        )
