# Q2 Report – Bank Customer Churn Prediction using ANN

**Student ID:** 22L-6824
**Assignment:** DS A3 – Question 2

---

## Objective

Build an Artificial Neural Network (ANN) to predict customer churn — whether a bank customer will leave the bank — using structured/tabular customer data.

---

## Dataset

- **File:** `Churn_Modelling.csv`
- **Records:** 10,000 bank customers
- **Target variable:** `Exited` (0 = retained, 1 = churned)
- **Class imbalance:** Churn rate is typically ~20%, making it an imbalanced binary classification problem

### Features Used (after preprocessing)

| Feature | Original Type | After Preprocessing |
|---------|--------------|---------------------|
| CreditScore | Numeric | StandardScaled |
| Geo_France | Categorical | One-hot encoded |
| Geo_Germany | Categorical | One-hot encoded |
| Geo_Spain | Categorical | One-hot encoded |
| Gender_Male | Categorical | One-hot encoded (binary) |
| Age | Numeric | StandardScaled |
| Tenure | Numeric | Unchanged |
| Balance | Numeric | StandardScaled |
| NumOfProducts | Numeric | Unchanged |
| HasCrCard | Binary | Unchanged |
| IsActiveMember | Binary | Unchanged |
| EstimatedSalary | Numeric | StandardScaled |

**Total features after encoding:** 12 inputs (after dropping RowNumber, CustomerId, Surname)

---

## Data Preprocessing

### 1. Dropping Irrelevant Columns
`RowNumber`, `CustomerId`, and `Surname` are identifiers that carry no predictive signal and are dropped before training.

### 2. One-Hot Encoding
Categorical variables are converted to binary columns:
- **Geography** → `Geo_France`, `Geo_Germany`, `Geo_Spain`
- **Gender** → `Gender_Male` (binary: 1 = Male, 0 = Female)

One-hot encoding avoids imposing an artificial ordinal relationship between categories.

### 3. Feature Scaling
Numeric features with large value ranges are standardized using `StandardScaler`:
- **CreditScore** (300–900), **Age** (18–92), **Balance** (0–250K), **EstimatedSalary** (0–200K)
- Scaling is fit on training data only, then applied to both train and test sets to prevent data leakage

### 4. Train-Test Split
- **Test size:** 20% (2,000 samples)
- **Stratified split:** Preserves the churn ratio in both train and test sets
- **Random state:** 42

---

## Model Architecture

```
Input (12 features)
    │
    ▼
Dense(32, activation='relu')
    │
    ▼
Dense(16, activation='relu')
    │
    ▼
Dense(1, activation='sigmoid')
    │
    ▼
Output: churn probability [0, 1]
```

| Layer | Units | Activation | Purpose |
|-------|-------|------------|---------|
| Input | 12 | — | Receives preprocessed features |
| Hidden 1 | 32 | ReLU | Learns complex feature interactions |
| Hidden 2 | 16 | ReLU | Further abstraction, reduces dimensionality |
| Output | 1 | Sigmoid | Outputs churn probability |

- **Optimizer:** Adam
- **Loss:** Binary Crossentropy (standard for binary classification)
- **Metric:** Accuracy

---

## Training Strategy

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Batch size | 32 | Standard mini-batch size |
| Max epochs | 10,000 | Let early stopping control termination |
| Validation split | 20% of training data | Monitor generalization |
| EarlyStopping patience | 20 | More tolerant than Q1 to allow deeper convergence |
| ModelCheckpoint | val_accuracy | Save only when validation accuracy improves |

### Callbacks
- **EarlyStopping:** Monitors `val_loss`. Stops training if no improvement for 20 consecutive epochs. Restores best weights.
- **ModelCheckpoint:** Saves model to `churn_model.keras` only when `val_accuracy` improves.

The combination ensures the best-performing model is always saved, and training doesn't overfit through excessive iterations.

---

## Evaluation

### Metrics Used
1. **Test Accuracy** – percentage of correctly classified customers
2. **Confusion Matrix** – breakdown of TP, TN, FP, FN predictions

### Confusion Matrix Interpretation

```
                  Predicted
                  Stay    Churn
Actual  Stay   [ TN      FP  ]
        Churn  [ FN      TP  ]
```

- **True Negatives (TN):** Correctly predicted customers who stayed
- **True Positives (TP):** Correctly predicted churners
- **False Positives (FP):** Customers predicted to churn but stayed (Type I error)
- **False Negatives (FN):** Customers predicted to stay but actually churned (Type II error — more costly in business context)

### Threshold
Predictions use a 0.5 probability threshold: if `P(churn) >= 0.5`, customer is classified as churned.

---

## Results

- Training and validation accuracy/loss curves are saved to `training_performance.png`
- Best model checkpoint saved to `churn_model.keras`
- Final test accuracy is printed at the end of execution

---

## Key Observations

1. **Sigmoid output** naturally produces a probability score, making the model interpretable (e.g., "this customer has a 78% probability of churning")
2. **Binary crossentropy** is the correct loss for binary classification — it penalizes confident wrong predictions more heavily
3. **StandardScaler** is critical here because features like Balance (0–250K) would dominate CreditScore (300–900) without normalization
4. **Patience=20** for early stopping is deliberately higher than Q1 because tabular data converges more slowly than image data with clear structure
5. The model uses a progressively smaller architecture (32→16→1) which forces the network to learn the most discriminative features

---

## Conclusion

The ANN successfully models the non-linear relationships between customer attributes and churn behavior. The preprocessing pipeline — encoding, scaling, stratified splitting — ensures the model receives clean, balanced input. The training callbacks guarantee the best model is saved without overfitting. This approach can be extended with techniques like class weighting or SMOTE to handle the inherent class imbalance in churn datasets.
