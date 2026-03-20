# Q2 – Bank Customer Churn Prediction with ANN

**Student ID:** 22L-6824
**Assignment:** DS A3 – Question 2

---

## Overview

Predicts whether a bank customer will churn (exit) using an Artificial Neural Network trained on tabular customer data.

**File:** `22l_6824_ds_a3_q2.py`

---

## Requirements

```
tensorflow
pandas
numpy
scikit-learn
matplotlib
```

Install:
```bash
pip install tensorflow pandas numpy scikit-learn matplotlib
```

---

## Dataset Structure

```
q2/
└── dataset/
    └── Churn_Modelling.csv
```

The CSV contains the following columns (key ones used):

| Column | Type | Notes |
|--------|------|-------|
| CreditScore | Numeric | Scaled |
| Geography | Categorical | One-hot encoded |
| Gender | Categorical | One-hot encoded |
| Age | Numeric | Scaled |
| Tenure | Numeric | Used as-is |
| Balance | Numeric | Scaled |
| NumOfProducts | Numeric | Used as-is |
| HasCrCard | Binary | Used as-is |
| IsActiveMember | Binary | Used as-is |
| EstimatedSalary | Numeric | Scaled |
| **Exited** | **Target** | **0 = stayed, 1 = churned** |

Dropped columns: `RowNumber`, `CustomerId`, `Surname`

---

## How to Run

```bash
cd q2
python 22l_6824_ds_a3_q2.py
```

**Outputs:**
- `churn_model.keras` – best model checkpoint
- `training_performance.png` – accuracy and loss curves
- Confusion matrix printed to terminal
- Test accuracy printed to terminal

---

## Configuration

| Parameter | Value |
|-----------|-------|
| Test split | 20% |
| Validation split | 20% of train |
| Batch size | 32 |
| Max epochs | 10,000 |
| Early stopping patience | 20 |
| Hidden layer 1 | 32 units, ReLU |
| Hidden layer 2 | 16 units, ReLU |
| Output | 1 unit, Sigmoid |
| Optimizer | Adam |
| Loss | Binary Crossentropy |
