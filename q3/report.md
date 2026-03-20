# Q3 Report – Binary Image Classification using ANN

**Student ID:** 22L-6824
**Assignment:** DS A3 – Question 3

---

## Objective

Build binary image classifiers using Artificial Neural Networks for three separate tasks:
- **3a:** Detect whether a helmet is present in an image
- **3b:** Classify the brand of a bike from an image
- **3c:** Detect whether a credit card is present in an image

Additionally, a dataset collection utility (`scrap.py`) is provided to download images from Bing Image Search.

---

## Dataset Collection – scrap.py

### Purpose
Automate the collection of training images from the web using keyword searches.

### Method
- Uses the `icrawler` library with Bing as the backend search engine
- Automatically tries multiple query variations to meet the requested count:
  1. Original query (e.g., `yamaha bike`)
  2. Query + `HD`
  3. Query + `wallpaper`
  4. Query + `photo`
- Stops as soon as the target number of images is downloaded
- Post-download: corrects file extensions using `python-magic` to detect actual MIME types (prevents misnamed `.jpg` files that are actually `.png` or `.webp`)

### Why Multiple Queries?
Bing limits the number of unique results per query (~30–40 images). By appending modifiers, the scraper accesses different result pages, effectively increasing the total yield to meet the user's requested count.

---

## Part 3a: Helmet Detection

### Dataset
- **Directory:** `helmet_dataset/`
- **Classes:** 2 (helmet present / no helmet)
- **Image size:** 64×64 pixels
- **Batch size:** 5 (small due to likely small dataset size)

### Model Architecture

```
Input (64×64×3)
    │
Rescaling [0,1]
    │
Flatten → 12,288
    │
Dense(32, ReLU)
    │
Dense(16, ReLU)
    │
Dense(1, Sigmoid)
```

| Layer | Units | Activation |
|-------|-------|------------|
| Input | 64×64×3 | — |
| Rescaling | — | — |
| Flatten | 12,288 | — |
| Hidden 1 | 32 | ReLU |
| Hidden 2 | 16 | ReLU |
| Output | 1 | Sigmoid |

### Training
- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Max epochs:** 1000 (early stopping controls actual duration)
- **EarlyStopping:** patience = 10, restores best weights
- **ModelCheckpoint:** saves `helmet_best_model.keras`
- **Validation split:** 20%

### Evaluation
- Reports test accuracy as a percentage
- `predict(img_path)` function classifies a single image at inference time

---

## Part 3b: Bike Brand Classification

### Dataset
- **Directory:** `bike_brand_dataset/`
- **Classes:** 2 (e.g., Yamaha / Honda)
- **Image size:** 64×64 pixels
- **Batch size:** 3 (very small, reflecting a likely limited dataset)

### Model Architecture

```
Input (64×64×3)
    │
Rescaling [0,1]
    │
Flatten → 12,288
    │
Dense(16, ReLU)
    │
Dense(8, ReLU)
    │
Dense(1, Sigmoid)
```

| Layer | Units | Activation |
|-------|-------|------------|
| Input | 64×64×3 | — |
| Rescaling | — | — |
| Flatten | 12,288 | — |
| Hidden 1 | 16 | ReLU |
| Hidden 2 | 8 | ReLU |
| Output | 1 | Sigmoid |

The brand classifier uses a **smaller network** (16→8) compared to helmet detection (32→16). This reduces overfitting risk when the dataset is small.

### Training
- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Max epochs:** 1000
- **EarlyStopping:** patience = 10
- **ModelCheckpoint:** saves `brand_best_model.keras`
- **Validation split:** 20%

### Evaluation
- Reports test accuracy as a percentage
- `predict(img_path)` function for inference

---

## Part 3c: Credit Card Detection

### Dataset
- **Directory:** `cc_dataset/`
- **Classes:** 2 (credit card present / not present)
- **Image size:** 128×128 pixels (larger than 3a/3b — credit cards have fine details like numbers and logos)
- **Batch size:** 10

### Model Architecture

```
Input (128×128×3)
    │
Rescaling [0,1]
    │
Flatten → 49,152
    │
Dense(32, ReLU)
    │
Dense(16, ReLU)
    │
Dense(1, Sigmoid)
```

| Layer | Units | Activation |
|-------|-------|------------|
| Input | 128×128×3 | — |
| Rescaling | — | — |
| Flatten | 49,152 | — |
| Hidden 1 | 32 | ReLU |
| Hidden 2 | 16 | ReLU |
| Output | 1 | Sigmoid |

The larger input (128×128 vs 64×64) results in 4× more input neurons (49,152 vs 12,288), giving the network more detail to work with.

### Training
- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Max epochs:** 1000
- **EarlyStopping:** patience = 10
- **ModelCheckpoint:** saves `best_model.keras`
- **Validation split:** 20%

### Evaluation
- Reports test accuracy as a percentage
- `predict(img_path)` function for inference

---

## Comparison Across All Three Classifiers

| Aspect | Helmet (3a) | Brand (3b) | Credit Card (3c) |
|--------|-------------|------------|-----------------|
| Image resolution | 64×64 | 64×64 | 128×128 |
| Input neurons | 12,288 | 12,288 | 49,152 |
| Network size | 32→16 | 16→8 | 32→16 |
| Batch size | 5 | 3 | 10 |
| Complexity rationale | Medium task | Small dataset | Fine-grained details |
| Output | Sigmoid | Sigmoid | Sigmoid |
| Loss | Binary XE | Binary XE | Binary XE |

All three models share the same structural pattern:
1. **Rescaling** inside the model for portable preprocessing
2. **Flatten** to convert spatial image data to a feature vector
3. **Two ReLU hidden layers** for non-linear learning
4. **Sigmoid output** for binary probability

---

## Design Decisions

### Why Sigmoid + Binary Crossentropy?
For binary classification, sigmoid maps the output to [0, 1] (a probability), and binary crossentropy is the mathematically correct loss function that maximizes the log-likelihood of the correct label.

### Why Different Network Sizes?
- A **smaller network** (16→8) for brand classification reduces the risk of overfitting when the dataset is small
- A **larger input** (128×128) for credit card detection preserves fine visual details (card numbers, logos, chip) that help distinguish the two classes

### Why Batch Size Varies?
Batch size is tuned to dataset size — very small batches (3, 5) are used when the dataset is small to ensure each epoch sees all data in reasonable steps. Larger batches (10) provide more stable gradient estimates.

### Why EarlyStopping patience = 10?
With potentially noisy small datasets, validation loss can fluctuate. A patience of 10 gives the model enough time to recover from temporary plateaus before stopping.

---

## Conclusion

All three Q3 classifiers follow the same ANN pattern with configuration tuned to their specific task. The `scrap.py` utility enables efficient dataset collection directly from Bing, with query variation fallback and automatic MIME-type-based extension correction ensuring data quality before training.
