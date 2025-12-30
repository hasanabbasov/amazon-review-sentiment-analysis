# Amazon Review Sentiment Analysis

Yalnızca Amazon Electronics yorum verisi kullanarak 3 modüllü NLP projesi.

## Modules

| Modül | Görev |
|-------|-------|
| **Module 1** | Yorumdan yıldız puanı tahmini (1-5 veya 3 sınıf) |
| **Module 2** | Şüpheli/tekrarlı yorum tespiti (etiketsiz QC) |
| **Module 3** | Metinden ürün eşleştirme (review-based retrieval) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Pipeline

```bash
# Veri ön işleme
python -m src.pipeline.data_io
python -m src.pipeline.preprocess
python -m src.pipeline.dedup
```

## Usage

### Module 1: Rating Prediction
```bash
python -m src.module_1_rating.train --input data/processed/reviews_dedup.parquet --outdir reports/module_1
python -m src.module_1_rating.infer --text "Great product!" --model_path reports/module_1/model.pkl
```

### Module 2: Quality Control
```bash
python -m src.module_2_qc.run --input data/processed/reviews_dedup.parquet --outdir reports/module_2
python -m src.module_2_qc.filter --input data/processed/reviews_dedup.parquet --output data/processed/reviews_filtered.parquet
```

### Module 3: Retrieval
```bash
python -m src.module_3_retrieval.build_embeddings --input data/processed/reviews_filtered.parquet --outdir reports/module_3
python -m src.module_3_retrieval.build_index --emb reports/module_3/product_embeddings.npy --outdir reports/module_3
python -m src.module_3_retrieval.query --text "wireless headphones" --index reports/module_3/index.faiss --top_k 10
```

### Demo
```bash
streamlit run app/app.py
```

## Testing

```bash
pytest -q
```

## Project Structure

```
├── data/
│   ├── raw/              # Ham JSON verisi
│   └── processed/        # İşlenmiş parquet dosyaları
├── src/
│   ├── config/           # Ayarlar ve sabitler
│   ├── pipeline/         # Veri hattı fonksiyonları
│   ├── module_1_rating/  # Yıldız tahmin modülü
│   ├── module_2_qc/      # Kalite kontrol modülü
│   ├── module_3_retrieval/ # Ürün eşleştirme modülü
│   └── utils/            # Yardımcı fonksiyonlar
├── reports/              # Çıktılar, metrikler, grafikler
├── app/                  # Streamlit demo
└── tests/                # Unit testler
```
