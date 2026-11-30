"""
Ödev Kod Analizi ve Kopya Kontrol Sistemi
AST + scikit-learn (TF-IDF / Kümeleme) + opsiyonel Gemini AI
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from modules.analyzer import analyze_submission, attach_ai_review

# Proje kökündeki .env (varsa)
load_dotenv(Path(__file__).resolve().parent / ".env")

st.set_page_config(
    page_title="Ödev Kod Analizi ve Kopya Kontrol",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _excel_bytes(
    ozet_df: pd.DataFrame,
    rapor_df: pd.DataFrame | None,
    alerts_df: pd.DataFrame | None,
    kume_df: pd.DataFrame | None = None,
) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        ozet_df.to_excel(writer, index=False, sheet_name="Kod Ozeti")
        if rapor_df is not None and not rapor_df.empty:
            rapor_df.to_excel(writer, index=False, sheet_name="Benzerlik Raporu")
        if alerts_df is not None and not alerts_df.empty:
            alerts_df.to_excel(writer, index=False, sheet_name="Yuksek Risk")
        if kume_df is not None and not kume_df.empty:
            kume_df.to_excel(writer, index=False, sheet_name="ML Kumeler")
    return buffer.getvalue()


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Source+Sans+3:wght@400;600&display=swap');

    .stApp {
        background: linear-gradient(180deg, #0b1220 0%, #111827 40%, #0f172a 100%);
        color: #e5e7eb;
    }
    html, body, [class*="css"] {
        font-family: 'Source Sans 3', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'IBM Plex Sans', sans-serif !important;
        color: #f8fafc !important;
        letter-spacing: -0.02em;
    }
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #134e4a 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
    }
    .hero h1 { margin: 0 0 0.4rem 0; font-size: 1.7rem; font-weight: 650; }
    .hero p { margin: 0; color: #cbd5e1; font-size: 1rem; }
    .warn-card {
        background: rgba(220, 38, 38, 0.14);
        border: 1px solid #ef4444;
        border-left: 5px solid #ef4444;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin: 0.75rem 0;
        color: #fee2e2;
    }
    .ok-card {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid #10b981;
        border-left: 5px solid #10b981;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin: 0.75rem 0;
        color: #d1fae5;
    }
    .info-card {
        background: rgba(37, 99, 235, 0.14);
        border: 1px solid #3b82f6;
        border-left: 5px solid #3b82f6;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin: 0.75rem 0;
        color: #dbeafe;
    }
    .muted { color: #94a3b8; font-size: 0.92rem; }
    div[data-testid="stFileUploader"] {
        background: #0f172a;
        border-radius: 12px;
        padding: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Ödev Kod Analizi ve Kopya Kontrol Sistemi</h1>
      <p>AST · scikit-learn (TF-IDF + Cosine + Kümeleme) · Opsiyonel Gemini 3.8 Flash LLM yorumu</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# API anahtarı
# ---------------------------------------------------------------------------

env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
with st.expander("Gemini API Key (Opsiyonel — Canlı LLM Yorumu İçin)", expanded=False):
    st.caption(
        "Anahtar girmezseniz uygulama çökmez; scikit-learn motoru çalışır ve "
        "ML tabanlı yedek yorumlar gösterilir. `.env` içindeki `GEMINI_API_KEY` otomatik okunur."
    )
    api_key_input = st.text_input(
        "Gemini API Key",
        value=env_key,
        type="password",
        placeholder="AIza...",
        help="google-genai ile gemini-3.8-flash kullanılır.",
    )

# ---------------------------------------------------------------------------
# Yükleme + öncelik
# ---------------------------------------------------------------------------

st.markdown("### 1) Ödev Dosyalarını Yükle")
st.caption("Masaüstündeki `ornek_odevler` klasöründen birden fazla `.py` dosyası seçin.")

uploaded = st.file_uploader(
    "Python dosyaları",
    type=["py"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

st.markdown("### 2) Hoca Kontrol Önceliği")

mod = st.radio(
    "Hazır mod",
    options=[
        "Algoritma Yapısı Odaklı (70/30)",
        "Dengeli (50/50)",
        "Değişken İsimleri Odaklı (30/70)",
        "Özel ağırlık",
    ],
    horizontal=True,
    index=0,
)

if mod.startswith("Algoritma"):
    structure_w, name_w = 70, 30
elif mod.startswith("Dengeli"):
    structure_w, name_w = 50, 50
elif mod.startswith("Değişken"):
    structure_w, name_w = 30, 70
else:
    structure_w = st.slider("Algoritma Şablonu / Yapısı Ağırlığı (%)", 0, 100, 70, 5)
    name_w = 100 - structure_w
    st.caption(f"Değişken ve Fonksiyon İsimleri Benzerliği: **%{name_w}**")

c1, c2, c3 = st.columns(3)
c1.metric("Yapı ağırlığı", f"%{structure_w}")
c2.metric("İsim ağırlığı", f"%{name_w}")
c3.metric("Yüklenen dosya", len(uploaded) if uploaded else 0)

alert_threshold = st.slider("Yüksek risk eşiği (genel benzerlik %)", 50, 95, 70, 5)
baslat = st.button("Analizi Başlat", type="primary")

# ---------------------------------------------------------------------------
# Analiz
# ---------------------------------------------------------------------------

if baslat:
    if not uploaded:
        st.warning("Lütfen en az bir `.py` dosyası yükleyin.")
        st.stop()

    files: dict[str, str] = {}
    for f in uploaded:
        try:
            files[f.name] = f.read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            st.error(f"{f.name} okunamadı: {exc}")

    if len(files) < 2:
        st.info("Kopya karşılaştırması için en az 2 dosya gerekir.")

    with st.spinner("AST + ML analizi çalışıyor; Gemini varsa yorumlar üretiliyor..."):
        result = analyze_submission(
            files,
            structure_weight=float(structure_w),
            name_weight=float(name_w),
            alert_threshold=float(alert_threshold),
        )
        result = attach_ai_review(
            result,
            files,
            api_key=api_key_input.strip() or None,
        )

    ozet_df = pd.DataFrame(
        [
            {
                "Dosya": s.dosya,
                "Satır": s.satir,
                "ML Küme": f"Küme {(s.kume or 0) + 1}" if s.kume is not None else "—",
                "Ödeve Uygunluk": s.uygunluk,
                "Kullandığı Yapı": s.yapi_ozeti,
                "Kod Kalitesi": s.kalite,
                "AI Değerlendirme Yorumu": s.ai_yorum,
            }
            for s in result.summaries
        ]
    )
    rapor_df = pd.DataFrame(
        [
            {
                "Dosya A": p.dosya_a,
                "Dosya B": p.dosya_b,
                "Genel Benzerlik (%)": p.genel,
                "Algoritma AST (%)": p.algoritma,
                "TF-IDF Cosine (%)": p.ml_cosine,
                "Değişken İsimleri (%)": p.isimler,
                "Risk": p.risk,
                "Açıklama": p.aciklama,
                "AI Karşılaştırma": p.ai_aciklama,
            }
            for p in result.pairs
        ]
    )
    alerts_df = rapor_df[rapor_df["Risk"] == "Yüksek"].copy() if not rapor_df.empty else pd.DataFrame()
    # Eşik üstü de dahil
    if not rapor_df.empty:
        alerts_df = rapor_df[
            (rapor_df["Risk"] == "Yüksek")
            | (rapor_df["Genel Benzerlik (%)"] >= alert_threshold)
        ].copy()

    kume_rows = []
    for cid, members in sorted(result.clusters.items()):
        kume_rows.append({"Küme": f"Küme {cid + 1}", "Öğrenciler": ", ".join(members)})
    kume_df = pd.DataFrame(kume_rows)

    st.session_state["sonuc"] = {
        "result": result,
        "ozet_df": ozet_df,
        "rapor_df": rapor_df,
        "alerts_df": alerts_df,
        "kume_df": kume_df,
        "files": files,
    }

# ---------------------------------------------------------------------------
# Sonuçlar
# ---------------------------------------------------------------------------

if "sonuc" in st.session_state:
    sonuc = st.session_state["sonuc"]
    result = sonuc["result"]
    ozet_df = sonuc["ozet_df"]
    rapor_df = sonuc["rapor_df"]
    alerts_df = sonuc["alerts_df"]
    kume_df = sonuc["kume_df"]
    files = sonuc["files"]

    st.markdown("---")
    st.markdown("### Yapay Zeka & ML Kümeleme Özeti")

    if result.ai_hata:
        st.warning(result.ai_hata)
    kaynak_etiket = (
        f"Gemini canlı LLM ({result.ai_model or 'yedek model'})"
        if result.ai_aktif
        else "ML yedek mod (yoğunluk, kota veya anahtar yok)"
    )
    st.markdown(
        f'<div class="info-card"><b>Yorum kaynağı:</b> {kaynak_etiket}<br>'
        f"<b>Sınıf genel değerlendirmesi:</b> {result.sinif_ai_ozeti}</div>",
        unsafe_allow_html=True,
    )

    if not kume_df.empty:
        kartlar = "".join(
            f"<li><b>{row['Küme']}:</b> {row['Öğrenciler']}</li>"
            for _, row in kume_df.iterrows()
        )
        st.markdown(
            f'<div class="ok-card"><b>scikit-learn benzer çözüm kümeleri</b>'
            f"(TF-IDF + AgglomerativeClustering)<ul>{kartlar}</ul></div>",
            unsafe_allow_html=True,
        )

    st.markdown("### Öğrenci Kod Özeti")
    st.caption("AI Değerlendirme Yorumu: Gemini varsa canlı; yoksa ML/kural tabanlı yedek.")
    st.dataframe(ozet_df, use_container_width=True, hide_index=True)

    st.markdown("### Kopya / Benzerlik Karşılaştırma Raporu")
    if len(files) < 2:
        st.markdown(
            '<div class="ok-card">Karşılaştırma için en az iki dosya yükleyin.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.dataframe(
            rapor_df.drop(columns=["Açıklama", "AI Karşılaştırma"], errors="ignore"),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Genel Benzerlik (%)": st.column_config.ProgressColumn(
                    "Genel Benzerlik (%)",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                ),
                "Algoritma AST (%)": st.column_config.NumberColumn(format="%.1f"),
                "TF-IDF Cosine (%)": st.column_config.NumberColumn(format="%.1f"),
                "Değişken İsimleri (%)": st.column_config.NumberColumn(format="%.1f"),
            },
        )

        alerts = result.alerts
        if alerts:
            st.markdown(
                f'<div class="warn-card"><b>{len(alerts)} yüksek benzerlikli çift</b> '
                "tespit edildi. Yüksek benzerlik kopya kanıtı değil, inceleme sinyalidir.</div>",
                unsafe_allow_html=True,
            )
            for p in alerts:
                ai_txt = p.ai_aciklama or "—"
                st.markdown(
                    f'<div class="warn-card">'
                    f"<b>{p.dosya_a}</b> ↔ <b>{p.dosya_b}</b><br>"
                    f"Genel: <b>%{p.genel}</b> · AST: <b>%{p.algoritma}</b> · "
                    f"TF-IDF Cosine: <b>%{p.ml_cosine}</b> · İsimler: <b>%{p.isimler}</b><br>"
                    f"<span class='muted'>{p.aciklama}</span><br><br>"
                    f"<b>AI inceleme:</b> {ai_txt}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                with st.expander(f"Kodları yan yana incele — {p.dosya_a} / {p.dosya_b}"):
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.caption(p.dosya_a)
                        st.code(p.kod_a, language="python")
                    with col_b:
                        st.caption(p.dosya_b)
                        st.code(p.kod_b, language="python")
        else:
            st.markdown(
                '<div class="ok-card">Seçilen eşiğin üzerinde şüpheli çift yok.</div>',
                unsafe_allow_html=True,
            )

    excel_data = _excel_bytes(
        ozet_df,
        rapor_df if not rapor_df.empty else None,
        alerts_df if not alerts_df.empty else None,
        kume_df if not kume_df.empty else None,
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    st.download_button(
        label="Excel Olarak İndir",
        data=excel_data,
        file_name=f"odev_kopya_raporu_{stamp}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

st.markdown("---")
st.caption(
    "AST + scikit-learn TF-IDF/Cosine/Kümeleme · Opsiyonel Gemini 3.8 Flash · "
    "Yalnızca Python (.py) · Örnek: Masaüstü/ornek_odevler"
)
