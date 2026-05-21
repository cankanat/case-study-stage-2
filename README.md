# AI Engineer Case Study — Bölüm 2

İlaç sektöründe 4 bağımsız pazar (A, B, C, D) için 2016-01 → 2026-04 arası
124 aylık satış verisi üzerinde, görev tanımında istenen **7 analitik soruyu**
yanıtlayan Jupyter notebook.

## Hızlı başlangıç (3 komut)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/analiz.ipynb
```

`Run All` ile tüm hücreler baştan sona çalışır (~3-5 dk).
Tüm grafikler `outputs/figures/` ve özet tablolar `outputs/tables/` altına yazılır.

> **macOS notu:** LightGBM `libomp` gerektirir. `brew install libomp` ile kur.

## Proje yapısı

```
case-study-part-two/
├── case-study/                    verilen veri seti (dokunulmaz)
│   ├── Ai engineer case study.pdf
│   └── bolum2_veriseti.xlsx
├── notebooks/
│   ├── analiz.ipynb               ← ANA TESLİMAT
│   └── analiz.html                tarayıcıdan okumak için
├── src/
│   ├── data_loader.py             wide → long dönüşüm + türev metrikler
│   └── forecasting.py             Seasonal Naive + LightGBM + walk-forward
├── outputs/
│   ├── figures/*.png              her sorunun grafikleri
│   └── tables/*.csv               özet tablolar (her soru için)
├── build_notebook.py              notebook'u programatik üretir
├── requirements.txt
└── README.md
```

## Veri seti ve türev metrikler

- **4 pazar × 3 şirket grubu**: Şirket 1 (ana firma), Şirket 2 (doğrudan rakip),
  Diğer Şirket (kalan tüm rakipler)
- **124 ay**, 3 metrik: Brüt Kutu, MF Oranı, Net TL
- **Türevler**:
  - `Net Kutu  = Brüt Kutu × (1 − MF Oranı)`
  - `Birim Fiyat = Net TL / Net Kutu`
- Şirket 1'in ürün portföyü pazar bazında değişiyor (A:10, B:4, C:2, D:2);
  bu nedenle her analizin toplulaştırma seviyesi notebook'ta açıkça belirtilmiş.

## Yöntem özeti — her soru için

| # | Soru | Yöntem | Anahtar görsel/tablo |
|---|------|--------|----------------------|
| 1 | Son 2 yıl aylık performans + ürün kırılımı | Pazar başına stacked area (Brüt Kutu) + Net TL toplam çizgi; Pareto; zirve/dip ayları | `soru1_son2y_aylik.png`, `soru1_urun_payi_son24ay.csv` |
| 2 | Pazar yapısı + rekabet pozisyonu (2016 → 2026) | Aylık Brüt Kutu pazar payı (Şirket1/2/Diğer); CAGR Şirket 1 vs Pazar Toplamı | `soru2_pazar_paylari.png`, `soru2_cagr_karsilastirma.csv` |
| 3 | Mevsimsellik indeksi | Multiplikatif: ay-ortalaması / yıl-ortalaması. Mevsim gücü = indeks SD. Pazarlar arası profil korelasyonu | `soru3_seasonal_heatmap.png` |
| 4 | MF Oranı'nın bir sonraki ay satışlara etkisi | MF>%10 vs MF≤%10 sonrası Δ Brüt Kutu, **Welch t-testi** pazar bazında; OLS lag-1 regresyon | `soru4_mf_etkisi_box.png`, `soru4_pazar_ttest.csv` |
| 5 | Rakip karşılaştırması + büyüme dinamikleri | YoY büyüme oranı, CAGR 2016-2025, Diğer Şirket için **Mann-Kendall trend testi** | `soru5_yoy_buyume.png`, `soru5_diger_sirket_trend.csv` |
| 6 | Birim fiyat trendi + MF maliyeti | Yıllık ağırlıklı birim fiyat; pazarlar arası CV; MF fırsat maliyeti (TL); MF-hacim büyüme ROI scatter | `soru6_birim_fiyat_trend.png`, `soru6_mf_gelir_kaybi.csv` |
| 7 | Çok pazarlı bir-ay-ileri Brüt Kutu tahmini | **Seasonal Naive** baseline + **LightGBM** (lag/rolling/takvim, MF dahil & MF hariç ablasyon). Son 12 ay walk-forward. MAE/RMSE/**MAPE**/**MASE** | `soru7_mae_karsilastirma.png`, `soru7_pazar_model_ozet.csv` |

## Tasarım kararları

**Model seçimi (Soru 7).**
- **Seasonal Naive (y_{t-12})**: pharma serilerinde 12 aylık periyot baskındır; agresif baseline.
- **LightGBM**: küçük veride hızlı, lag/rolling/takvim ve MF gibi exogenous değişkenleri rahat alır.
- **MF ablasyon** (MF dahil vs hariç): Soru 4'teki MF etkisinin **tahmin gücüne** marjinal katkısını test eder.

**Metrik seçimi.**
- MAE/RMSE: ölçek-bağımlı, mutlak büyüklük açısından okunaklı.
- **MAPE**: ölçek-bağımsız ama küçük gerçek değerlerde patlıyor → D pazarındaki lansman-yılı serilerinde ortalama MAPE yüz binleri aşıyor.
- Bu yüzden özet tabloya **MAPE_medyan** ve **MASE** (Seasonal Naive'e ölçeklenmiş) de eklendi. MASE < 1 ⇒ model naïve'i geçiyor.

**Veri hijyeni.**
- Negatif MF Oranı (rounding noise, < 1e-4): 0'a kırpıldı.
- Lansman öncesi NaN değerler ürün-pazar bazlı analizlerde drop edildi; pazar toplamlarında etkisi yok.

## Bulgu başlıkları (notebook'ta detay)

- **Şirket 1 en güçlü:** A pazarı (pay %6.5 → %12.2, CAGR Ş1 %10.2 vs Pazar Toplamı %2.8 — orantısız +7.4 puan büyüme).
- **Şirket 1 en zayıf:** D pazarı (%4 pay; Şirket 2 burada %13.2 CAGR ile saldırgan).
- **MF etkisi anlamlı:** A pazarında MF>%10 sonrası bir sonraki ay **−%17.4 düşüş** (p=0.0005); B pazarı regresyon eğimi de negatif ve anlamlı.
- **Diğer Şirket trendi:** A pazarında `no trend` (Şirket 1'in payı arttı, dengeyi koruyor); B/C/D'de `increasing` — yani Diğer Şirket hacim **kaybetmiyor**, pazar büyürken birlikte büyüyor.
- **Forecast (MASE):** A pazarı LightGBM (MF) = 1.14 vs Naive 1.49 → **%23 iyileşme**; B pazarı LightGBM (MF) = **0.49** (Naive'in üçte biri) — MF özelliği burada tahmin gücüne **kritik katkı** yapıyor (MF hariç versiyonu 1.27); C pazarı LightGBM (MF) ≈ Naive (~0.55); D pazarında MF lansman gürültüsü nedeniyle **MF hariç** model (MASE 0.82) tek Naive'i geçen.
- **Tutarlılık:** B pazarındaki Soru 4 bulgusu (MF lag-1 etkisi anlamlı, p=0.004) Soru 7'de tahmin gücüne kanıtlanır biçimde yansıdı — MF gerçekten **forward-looking** bir sinyal.

## Sınırlılıklar

- Tek dönem walk-forward (son 12 ay) — tam zaman-bloklu k-fold önerilir.
- Dış değişken (TÜFE/USD-TL, jenerik girişler) yok.
- MF endojen olabilir (yönetim düşen satışa tepki olarak da MF artırabilir) — causal etki için DiD/IV gerekir.
- Çoklu test düzeltmesi (Bonferroni/BH) uygulanmadı; 4 pazar × birden çok test ⇒ false-positive riski belirgin.
- Forecast ufku h=1; üretim/satın-alma planı için h=3, h=6 senaryoları test edilmeli.
- COVID dönemi (2020–2021) anomalileri için robust regresyon / intervention modeling önerilir.

## Reprodüksiyon

Notebook'u programatik üretmek için:
```bash
python build_notebook.py            # sadece .ipynb yaz
python build_notebook.py --execute  # baştan execute et
```
