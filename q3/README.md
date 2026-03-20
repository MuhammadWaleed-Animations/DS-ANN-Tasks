# Q3 – Binary Image Classification (Helmet, Brand, Credit Card)

**Student ID:** 22L-6824
**Assignment:** DS A3 – Question 3

---

## Overview

Three binary image classifiers built with ANNs, plus a dataset scraping utility.

| Part | File | Task | Dataset |
|------|------|------|---------|
| 3a | `helmet_ann_classify.py` | Helmet detection | `helmet_dataset/` |
| 3b | `brand_ann_classify.py` | Bike brand classification | `bike_brand_dataset/` |
| 3c | `cc_ann_classify.py` | Credit card detection | `cc_dataset/` |
| Utility | `scrap.py` | Download images from Bing | — |

---

## Requirements

```
tensorflow
numpy
icrawler
python-magic
```

Install:
```bash
pip install tensorflow numpy icrawler python-magic
```

---

## Dataset Structure

Each classifier expects a folder with two subdirectories (one per class):

```
helmet_dataset/
├── helmet/
└── no_helmet/

bike_brand_dataset/
├── yamaha/
└── honda/          # (or whichever two brands)

cc_dataset/
├── credit_card/
└── no_credit_card/
```

---

## How to Download Datasets (scrap.py)

```bash
cd q3
python scrap.py
```

You will be prompted for:
- **Search query** – e.g. `yamaha bike`
- **Number of images** – e.g. `100`
- **Dataset folder name** – e.g. `yamaha`

The script uses Bing Image Search via `icrawler` and automatically tries query variations (`HD`, `wallpaper`, `photo`) if Bing runs out of results. It also auto-fixes file extensions based on actual MIME types.

---

## How to Run Each Classifier

### Part 3a – Helmet Detection
```bash
cd q3
python helmet_ann_classify.py
```
**Output:** `helmet_best_model.keras`, test accuracy

### Part 3b – Bike Brand Classification
```bash
cd q3
python brand_ann_classify.py
```
**Output:** `brand_best_model.keras`, test accuracy

### Part 3c – Credit Card Detection
```bash
cd q3
python cc_ann_classify.py
```
**Output:** `best_model.keras`, test accuracy

---

## Model Configurations

| Parameter | Helmet (3a) | Brand (3b) | Credit Card (3c) |
|-----------|-------------|------------|-----------------|
| Image size | 64×64 | 64×64 | 128×128 |
| Batch size | 5 | 3 | 10 |
| Hidden layer 1 | 32 (ReLU) | 16 (ReLU) | 32 (ReLU) |
| Hidden layer 2 | 16 (ReLU) | 8 (ReLU) | 16 (ReLU) |
| Output | 1 (Sigmoid) | 1 (Sigmoid) | 1 (Sigmoid) |
| Early stopping patience | 10 | 10 | 10 |
| Max epochs | 1000 | 1000 | 1000 |
| Seed | 42 | 42 | 42 |

---

## Making Predictions on New Images

Each script includes a `predict(img_path)` function:

```python
# Example (after running the script to train the model)
result = predict("path/to/image.jpg")
print(result)  # "helmet" or "no_helmet"
```
