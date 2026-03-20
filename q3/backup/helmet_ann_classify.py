import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


#DATASET_DIR = "bike_brand_dataset"
DATASET_DIR = "helmet_dataset"
#DATASET_DIR = 'bike_cc_dataset'
#DATASET_DIR = 'cc_dataset'
IMG_SIZE    = (64,64)
BATCH_SIZE  = 5
EPOCHS      = 1000

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=42,
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=42,
)

classes = train_ds.class_names
print(f"Classes: {classes}")
print(f"Train batches: {len(train_ds)}  |  Test batches: {len(test_ds)}")


model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),        # input
        layers.Rescaling(1.0 / 255),               # normalize [0,1]
        layers.Flatten(),                          # flatten inside model
        layers.Dense(32, activation="relu"),      # hidden 1
        layers.Dense(16, activation="relu"),      # hidden 2
        layers.Dense(1,   activation="sigmoid"),   # output (binary)
])

model.summary()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", 
        patience=10, 
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath="helmet_best_model.keras", 
        monitor="val_accuracy", 
        save_best_only=True,
        mode="max",
        verbose=1
    )
]

history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

loss, acc = model.evaluate(test_ds, verbose=0)
print(f"\nTest accuracy: {acc:.2%}")

def predict(img_path):
    img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
    x   = tf.keras.utils.img_to_array(img)
    x   = x[np.newaxis, ...]     # (1, 128, 128, 3)
    prob = model.predict(x, verbose=0)[0][0]
    idx  = int(prob >= 0.5)
    label = classes[idx]
    print(f"{img_path}  →  {label}  ({prob:.2%} confidence)")
