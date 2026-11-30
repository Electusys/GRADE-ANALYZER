# Ödev Kod Analizi ve Kopya Kontrol Sistemi

Öğrenci Python ödevlerini yapısal benzerlik, makine öğrenmesi ve isteğe bağlı Gemini AI ile inceleyen tek ekranlı Streamlit demosu.

> Yüksek benzerlik **kesin kopya kanıtı değildir**; hocaya inceleme sinyalidir.

## Özellikler

- **AST analizi** — Değişken adlarından bağımsız algoritma iskeleti karşılaştırması
- **scikit-learn** — TF-IDF + Cosine Similarity + Agglomerative Clustering ile benzer çözüm kümeleri
- **Gemini AI (opsiyonel)** — Kod yorumu, kopya çifti açıklaması, sınıf özeti (`gemini-3.8-flash`, yoğunlukta yedek modeller)
- **ML yedek mod** — API anahtarı yoksa veya 503/kota hatasında uygulama çalışmaya devam eder
- **Excel indirme** — Özet, benzerlik raporu, yüksek risk ve ML kümeleri

## Kurulum

```bash
git clone https://github.com/Electusys/GRADE-ANALYZER.git
cd GRADE-ANALYZER
pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda açılan adrese öğrenci `.py` dosyalarını yükleyip **Analizi Başlat** demeniz yeterli.

## Gemini API (opsiyonel)

1. [Google AI Studio](https://aistudio.google.com/apikey) üzerinden API anahtarı alın
2. Proje kökünde `.env` oluşturun:

```env
GEMINI_API_KEY=your_key_here
```

veya arayüzdeki şifreli kutuya yapıştırın. Anahtar yoksa yalnızca AST + ML katmanı çalışır.

## Örnek kullanım

Masaüstünde `ornek_odevler` klasörü varsa (hesap makinesi ödevi örnekleri) 5 `.py` dosyasını birlikte yükleyin:

| Dosya | Beklenen davranış |
|---|---|
| `ogrenci1_ahmet.py` / `ogrenci2_mehmet.py` | Aynı algoritma, farklı isimler → yüksek AST + aynı ML kümesi |
| `ogrenci3_ayse.py` | Fonksiyonlu özgün çözüm |
| `ogrenci4_fatma.py` | `match-case` + sözlük |
| `ogrenci5_can.py` | Döngüsüz kısa çözüm |

## Proje yapısı

```
GRADE-ANALYZER/
├── app.py                  # Streamlit arayüzü
├── modules/
│   ├── analyzer.py         # AST + TF-IDF + kümeleme
│   └── ai_reviewer.py      # Gemini / ML fallback yorumları
├── requirements.txt
├── .env.example
└── README.md
```

## Teknolojiler

| Bileşen | Kullanım |
|---|---|
| Streamlit | Arayüz |
| Python `ast` | Yapısal (iskelet) benzerlik |
| scikit-learn | TF-IDF, cosine similarity, kümeleme |
| google-genai | Gemini LLM yorumları |
| pandas / openpyxl | Tablolar ve Excel çıktısı |

## Sınırlar

- Şu an yalnızca **Python (`.py`)** dosyaları desteklenir
- C# / Java vb. için ayrı parser gerekir
- Sunum / akademik MVP amaçlıdır; üretimde ek güvenlik ve yetkilendirme önerilir

## Lisans

Eğitim ve demo amaçlı açık paylaşım.
