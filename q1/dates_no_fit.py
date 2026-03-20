import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import image_dataset_from_directory as load_dataset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from matplotlib import pyplot as plt

dataDir = "./dates-data"
width = 128
height = 128
batchSize = 32

rice_model = load_model("best_rice_model.keras")
num_rice_classes = rice_model.output_shape[-1]
all_classes = sorted([d for d in os.listdir(dataDir) if os.path.isdir(os.path.join(dataDir, d))])
selected_classes = all_classes[:num_rice_classes]
print(f"Rice model has {num_rice_classes} output classes. Using dates classes: {selected_classes}")

ds = load_dataset(
    dataDir,
    class_names=selected_classes,
    image_size=(width, height),
    batch_size=batchSize,
)
print(ds.class_names)
print("Total Classes: ", len(ds.class_names))
print("Total Batches: ", ds.cardinality())

rice_model.summary()

print("\nEvaluating rice model on dates dataset:")
loss, acc = rice_model.evaluate(ds)
print(f"Loss: {loss:.4f} | Accuracy: {acc:.4f}")

y_true, y_pred = [], []
for images, labels in ds:
    preds = rice_model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(labels.numpy())
y_true = np.array(y_true)
y_pred = np.array(y_pred)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(["Loss", "Accuracy"], [loss, acc], color=["salmon", "steelblue"])
axes[0].set_ylim(0, max(loss, 1) * 1.2)
axes[0].set_title("Loss & Accuracy — Rice Model on Dates Data")
for i, v in enumerate([loss, acc]):
    axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

per_class_loss = []
all_preds_raw = np.vstack([rice_model.predict(images, verbose=0) for images, _ in ds])
for cls_idx in range(len(selected_classes)):
    mask = y_true == cls_idx
    if mask.sum() == 0:
        per_class_loss.append(0)
        continue
    loss_val = -np.mean(np.log(all_preds_raw[mask, cls_idx] + 1e-9))
    per_class_loss.append(loss_val)

axes[1].bar(selected_classes, per_class_loss, color="salmon")
axes[1].set_xlabel("Class")
axes[1].set_ylabel("Cross-Entropy Loss")
axes[1].set_title("Per-Class Loss — Rice Model on Dates Data")
plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right")
plt.tight_layout()
plt.savefig("dates_loss_accuracy.png", dpi=300)
print("Saved dates_loss_accuracy.png")

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=selected_classes)
fig, ax = plt.subplots(figsize=(8, 7))
disp.plot(ax=ax, colorbar=True, xticks_rotation=45)
ax.set_title("Confusion Matrix — Rice Model on Dates Data")
plt.tight_layout()
plt.savefig("dates_no_fit_confusion_matrix.png", dpi=300)
print("Saved dates_no_fit_confusion_matrix.png")

per_class_acc = cm.diagonal() / cm.sum(axis=1)
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(selected_classes, per_class_acc, color="steelblue")
ax.set_ylim(0, 1)
ax.set_xlabel("Class")
ax.set_ylabel("Accuracy")
ax.set_title("Per-Class Accuracy — Rice Model on Dates Data")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("dates_no_fit_per_class_accuracy.png", dpi=300)
print("Saved dates_per_class_accuracy.png")

plt.show()
