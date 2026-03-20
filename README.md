# DS Assignment 3 – ANN-Based Classification

**Student ID:** 22L-6824
**Course:** Data Science
**Total Marks:** 100

---

## Overview

This assignment implements Artificial Neural Network (ANN) solutions for three real-world classification problems: image-based food classification with transfer learning, tabular customer churn prediction, and a multi-task motorbike detection system.

---

## Project Structure

```
a3/
├── q1/                             # Rice & Dates Classification
│   ├── rice-ann.py                 # ANN trained from scratch on rice images
│   ├── dates_transfer_learning.py  # Transfer learning from rice → dates
│   ├── Rice_Image_Dataset/         # 75,000 rice images (5 classes)  [gitignored]
│   ├── dates-data/                 # NU-Dates dataset                [gitignored]
│   ├── README.md
│   └── report.md
│
├── q2/                             # Customer Churn Prediction
│   ├── 22l_6824_ds_a3_q2.py        # ANN churn classifier
│   ├── dataset/                    # Churn_Modelling.csv             [gitignored]
│   ├── README.md
│   └── report.md
│
├── q3/                             # Motorbike Detection System
│   ├── helmet_ann_classify.py      # Helmet presence detection
│   ├── brand_ann_classify.py       # Motorbike brand classification
│   ├── cc_ann_classify.py          # Credit card / CC detection
│   ├── scrap.py                    # Bing image scraper (dataset tool)
│   ├── helmet_dataset/             # Helmet images                   [gitignored]
│   ├── bike_brand_dataset/         # Brand images                    [gitignored]
│   ├── cc_dataset/                 # CC images                       [gitignored]
│   ├── README.md
│   └── report.md
│
├── tasks.md                        # task descriptions
├── README.md                       # This file
└── .gitignore
```

---

## Questions Summary

| Q | Task | Marks | Method |
|---|------|-------|--------|
| 1a | Classify 5 rice varieties | 15 | ANN from scratch |
| 1b | Classify date fruits (NU-Dates) | 15 | Transfer learning from rice model |
| 2 | Customer churn prediction | 30 | ANN on tabular data |
| 3 | Helmet / brand / CC detection | 40 | 3 binary ANN classifiers |

---

## Quick Start

### Setup

```bash
# Clone and enter the project
cd a3

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate      # Linux/macOS
# venv\Scripts\activate       # Windows

# Install dependencies
pip install tensorflow pandas scikit-learn matplotlib icrawler python-magic
```

### Q1 – Rice & Dates

```bash
cd q1

# Part a: Train rice classifier
python rice-ann.py
# → best_rice_model.keras, training_performance.png

# Part b: Transfer learning on dates (run Part a first)
cp best_rice_model.keras base_model.keras
python dates_transfer_learning.py
# → best_dates_model.keras, dates_training_performance.png
```

### Q2 – Customer Churn

```bash
cd q2
python 22l_6824_ds_a3_q2.py
# → churn_model.keras, training_performance.png, confusion matrix + accuracy printed
```

### Q3 – Motorbike Detection

```bash
cd q3

# (Optional) Download datasets using the scraper
python scrap.py

# Train each classifier
python helmet_ann_classify.py    # → helmet_best_model.keras
python brand_ann_classify.py     # → brand_best_model.keras
python cc_ann_classify.py        # → best_model.keras
```

---

## Models Overview

| File | Task | Architecture | Input |
|------|------|-------------|-------|
| `q1/rice-ann.py` | 5-class rice | Flatten → 128 → 64 → 5 (Softmax) | 128×128 RGB |
| `q1/dates_transfer_learning.py` | N-class dates | Rice base + new Softmax head | 128×128 RGB |
| `q2/22l_6824_ds_a3_q2.py` | Binary churn | Dense 32 → 16 → 1 (Sigmoid) | 12 features |
| `q3/helmet_ann_classify.py` | Binary helmet | Flatten → 32 → 16 → 1 (Sigmoid) | 64×64 RGB |
| `q3/brand_ann_classify.py` | Binary brand | Flatten → 16 → 8 → 1 (Sigmoid) | 64×64 RGB |
| `q3/cc_ann_classify.py` | Binary CC | Flatten → 32 → 16 → 1 (Sigmoid) | 128×128 RGB |

All models use:
- **EarlyStopping** to prevent overfitting
- **ModelCheckpoint** to save the best weights
- **Adam optimizer**

---

## Datasets

| Question | Dataset | Source |
|----------|---------|--------|
| Q1a | Rice Image Dataset (75,000 images, 5 classes) | [Kaggle](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset) |
| Q1b | NU-Dates (date fruit images) | [muratkoklu.com](https://www.muratkoklu.com/datasets/) |
| Q2 | Churn Modelling CSV (10,000 customers) | [Kaggle](https://www.kaggle.com/datasets/filippoo/deep-learning-az-ann) |
| Q3 | Custom — scraped via `scrap.py` | Bing Image Search |

> All datasets are excluded from version control via `.gitignore`.

---

## References

- Koklu, M. et al. (2021). *Classification of rice varieties using ANN.* [DOI](https://www.sciencedirect.com/science/article/abs/pii/S0168169921003021)
- Koklu, M. et al. (2021). *Date fruit classification.* [DOI](https://onlinelibrary.wiley.com/doi/10.1155/2021/4793293)
- Suwandi, R. C. *ANN on Bank Customers Dataset.* [Kaggle Notebook](https://www.kaggle.com/code/richardcsuwandi/ann-on-bank-customers-dataset)
