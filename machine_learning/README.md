# Multilingual LLM Reasoning & Cost Benchmark (EN / TR / AR)

Bu depo, çok dilli Büyük Dil Modellerinde (Dense ve MoE mimarileri) akıl yürütme (`think: On/Off`) kazancı, token/enerji maliyeti ve dil kaynaklı performans farklarını ölçmek için oluşturulan temizlenmiş paralel veri setini ve tekrarlanabilir veri hazırlama hattını içerir.

## Veri Seti Özeti (`data/dataset_step1_600_clean.jsonl`)

* **Kaynak:** `CohereLabs/Global-MMLU` (`test` split)
* **Dil Kapsamı:** İngilizce (`en`), Türkçe (`tr`), Arapça (`ar`) — %100 paralel
* **Boyut:** 600 benzersiz soru × 3 dil = **1.800 kayıt**
* **Bilişsel Denge:** 300 Bilgi (`knowledge`) / 300 Akıl Yürütme (`reasoning`)
* **Bölünme (Sıfır Sızıntı / `sample_id` bazlı):**
  * `train`: 399 soru (1.197 kayıt)
  * `val`: 85 soru (255 kayıt)
  * `test`: 116 soru (348 kayıt) — 30 tanesi eğitimde hiç görülmemiş 2 dersten (`high_school_macroeconomics`, `high_school_physics`)
* **Büyük Model Alt Kümesi (`in_large_subset`):** 150 tabakalı soru

## Kalite Denetimi ve Temizlik Metodolojisi

1. 17 dersten (`SEED=42`) tabakalı rastgele örnekleme ile 720 benzersiz soruluk ham aday havuzu çekildi.
2. 720 sorunun tamamı üç dilde (`EN / TR / AR`) ve cevap anahtarı tutarlılığı açısından manuel olarak denetlendi.
3. Cevap anahtarı hatası, olumsuzluk düşmesi, Excel tarih/saat bozulması (`6-Jan`, `4:01`), kritik terim/formül kaybı veya şık çakışması içeren **90 bozuk soru** elendi (tam liste `data/dataset_summary_clean.json` dosyasındadır).
4. Kalan 630 doğrulanmış temiz sorudan tabakalı rastgele seçimle final **600 soru (1.800 kayıt)** kilitlendi.

## Tekrar Üretim (Reproducibility)

```bash
pip install -r requirements.txt
python3 scripts/01_build_txt_pool.py --total 720 --unseen 48 --chunk-size 60
python3 scripts/02_finalize_dataset_600.py
```
