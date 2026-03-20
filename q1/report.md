# Q1 Report – ANN for Image Classification & Transfer Learning

**Student ID:** 22L-6824
**Assignment:** DS A3 – Question 1

---

## Part 1a: Rice Variety Classification using ANN

### Objective
Build and train an Artificial Neural Network from scratch to classify rice grain images into one of five varieties: Arborio, Basmati, Ipsala, Jasmine, and Karacadag.

### Dataset
- **Source:** Rice Image Dataset
- **Classes:** 5 (Arborio, Basmati, Ipsala, Jasmine, Karacadag)
- **Images per class:** 15,000
- **Total images:** 75,000
- **Image size:** Resized to 128×128 pixels
- **Channels:** RGB (3 channels)

### Data Preprocessing
- Images loaded using `tf.keras.utils.image_dataset_from_directory`
- Pixel values rescaled from [0, 255] to [0, 1] via a `Rescaling` layer inside the model
- 80/20 training-validation split with seed 6824 for reproducibility

### Model Architecture

| Layer | Type | Units / Shape | Activation |
|-------|------|---------------|------------|
| Input | Input | (128, 128, 3) | — |
| Rescaling | Preprocessing | — | — |
| Flatten | Flatten | 49,152 | — |
| Dense 1 | Hidden | 128 | ReLU |
| Dense 2 | Hidden | 64 | ReLU |
| Output | Dense | 5 | Softmax |

- **Total parameters:** ~6.3 million
- **Optimizer:** Adam (default lr = 0.001)
- **Loss:** Sparse Categorical Crossentropy
- **Metric:** Accuracy

### Training Strategy
- **Max epochs:** 100
- **EarlyStopping:** Monitors `val_loss`, patience = 3, restores best weights
- **ModelCheckpoint:** Saves model when `val_accuracy` improves → `best_rice_model.keras`
- Training typically stops early due to the patience mechanism

### Results
- Model is saved at the epoch with the highest validation accuracy
- Training and validation accuracy/loss curves are saved to `training_performance.png`
- The model learns to distinguish subtle morphological differences in rice grain images despite using only a flat ANN (no convolutions)

### Key Observations
- ReLU activations in hidden layers prevent vanishing gradients
- Softmax output produces probability distribution over 5 classes
- Rescaling inside the model ensures consistent preprocessing at inference time
- EarlyStopping prevents overfitting on the large dataset

---

## Part 1b: Dates Classification using Transfer Learning

### Objective
Classify date fruit varieties by reusing the feature representations learned by the rice ANN, instead of training a new model from scratch.

### Concept: Transfer Learning
Transfer learning leverages knowledge from a previously trained model (source domain) and applies it to a new task (target domain). Even though rice and dates are different, the low-level features (edges, textures, shapes) learned from rice images are general enough to be useful for classifying other food images.

### Transfer Method Used: Feature Extraction + New Head
1. Load the saved rice model (`base_model.keras`)
2. Remove the final classification layer (5-class softmax for rice)
3. Take the output of the second-to-last layer as the "feature extractor"
4. Attach a new output layer sized for the number of date classes
5. Train only with the new head connected to frozen intermediate features

### Model Architecture

| Layer | Source | Frozen? |
|-------|--------|---------|
| Input | Rice model | Yes |
| Rescaling | Rice model | Yes |
| Flatten | Rice model | Yes |
| Dense 128 (ReLU) | Rice model | Yes |
| Dense 64 (ReLU) | Rice model | Yes |
| Dense N (Softmax) | **New layer** | No (trained) |

Where N = number of date varieties in the dataset.

### Training Configuration
- **Optimizer:** Adam with `lr = 0.0001` (lower LR to fine-tune gently)
- **Loss:** Sparse Categorical Crossentropy
- **Max epochs:** 1000
- **EarlyStopping:** patience = 3, monitors `val_loss`
- **ModelCheckpoint:** Saves best model as `best_dates_model.keras`

### Results
- Transfer learning significantly reduces training time compared to training from scratch
- The lower learning rate (0.0001 vs default 0.001) ensures the pretrained weights are not disrupted
- Training/validation curves are saved to `dates_training_performance.png`

### Key Observations
- The rice model's hidden layers act as a general-purpose feature extractor
- Only the final layer needs to adapt to the new class structure
- Early stopping with a large max epoch limit allows the model to converge at its natural rate
- Transfer learning is especially effective when the target dataset is smaller than the source dataset

---

## Comparison: Scratch vs Transfer Learning

| Aspect | Q1a (Scratch) | Q1b (Transfer) |
|--------|--------------|----------------|
| Model initialization | Random weights | Pretrained rice weights |
| Learning rate | 0.001 (default) | 0.0001 (lower) |
| Trainable layers | All | Only output layer |
| Expected convergence | Slower | Faster |
| Data requirement | Large dataset preferred | Works with smaller datasets |
| Max epochs | 100 | 1000 |

---

## Conclusion
Both models use the same ANN architecture pattern (Flatten → Dense → Dense → Output), demonstrating that even simple feedforward networks can achieve meaningful accuracy on image classification tasks. Transfer learning in Q1b shows how pretrained models can be repurposed efficiently for new but related tasks.
