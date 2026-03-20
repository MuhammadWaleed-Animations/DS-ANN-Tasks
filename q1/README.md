# Q1 – Image Classification with ANN & Transfer Learning

**Student ID:** 22L-6824
**Assignment:** DS A3 – Question 1

---

## Overview

This question has two parts:

| Part | File | Task |
|------|------|------|
| 1a | `rice-ann.py` | Train an ANN from scratch to classify 5 rice varieties |
| 1b | `dates_transfer_learning.py` | Reuse the rice model's features to classify date varieties |

---

## Requirements

```
tensorflow
numpy
matplotlib
```

Install:
```bash
pip install tensorflow numpy matplotlib
```

---

## Dataset Structure

### Q1a – Rice
```
q1/
└── Rice_Image_Dataset/
    ├── Arborio/
    ├── Basmati/
    ├── Ipsala/
    ├── Jasmine/
    └── Karacadag/
```

### Q1b – Dates
```
q1/
└── dates-data/
    ├── <class_1>/
    ├── <class_2>/
    └── ...
```

---

## How to Run

### Part 1a – Rice Classification
```bash
cd q1
python rice-ann.py
```

**Outputs:**
- `best_rice_model.keras` – best checkpoint saved during training
- `training_performance.png` – accuracy and loss curves

### Part 1b – Dates Transfer Learning

> **Q1a must be run first** — Q1b loads `base_model.keras` (the rice model).

Rename the rice model before running Q1b:
```bash
cp best_rice_model.keras base_model.keras
python dates_transfer_learning.py
```

**Outputs:**
- `best_dates_model.keras` – best checkpoint saved during training
- `dates_training_performance.png` – accuracy and loss curves

---

## Configuration (inside scripts)

| Parameter | Q1a Value | Q1b Value |
|-----------|-----------|-----------|
| Image size | 128×128 | 128×128 |
| Batch size | 32 | 32 |
| Train/Val split | 80/20 | 80/20 |
| Learning rate | Adam default | 0.0001 |
| Max epochs | 100 | 1000 |
| Early stopping patience | 3 | 3 |
| Seed | 6824 | 6824 |
