import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import image_dataset_from_directory as load_dataset
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from matplotlib import pyplot as plt

dataDir = "./dates-data"
width = 128
height = 128
batchSize = 32

train_ds = load_dataset(
    dataDir,
    image_size=(width,height),
    batch_size=batchSize,
    validation_split=0.2,
    subset="training",
    seed=6824
)
val_ds = load_dataset(
    dataDir,
    image_size=(width,height),
    batch_size=batchSize,
    validation_split=0.2,
    subset="validation",
    seed=6824
)
print(train_ds.class_names)
print(val_ds.class_names)
print("Total Classes in train_ds: ", len(train_ds.class_names))
print("Total Classes in val_ds: ", len(val_ds.class_names))
print("Total Images in train_ds: ", train_ds.cardinality())
print("Total Images in val_ds: ", val_ds.cardinality())


rice_model = load_model("base_model.keras")
rice_model.summary()

# for i, layer in enumerate(rice_model.layers):
#     print(f"Layer {i}: {layer.name}")
#     print(f"  Type: {type(layer).__name__}")
#     print(f"  Trainable: {layer.trainable}")
#     try:
#         print(f"  Input Shape: {layer.input.shape}")
#         print(f"  Output Shape: {layer.output.shape}")
#     except AttributeError:
#         print(f"  Output Shape: {layer.output.shape}")
#     print(f"  Number of Weights: {len(layer.weights)}")
#     if len(layer.weights) > 0:
#         print(f"Weights for {layer.name}: {layer.weights[0].shape}")
#         print(f"Biases for {layer.name}: {layer.weights[1].shape}")
#     print("-" * 30)

#rice_model.trainable = False

neck_layer = rice_model.layers[-2].output
dates_output = Dense(len(train_ds.class_names), activation="softmax", name="dates_output")(neck_layer)

model = Model(
    inputs=rice_model.inputs,
    outputs=dates_output
)

model.compile(
    #optimizer="adam",
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()


print(f"{'Layer Name':<20} | {'Type':<12} | {'Activation':<10} | {'Trainable':<10}")
print("-" * 65)

for layer in model.layers:
    activation = getattr(layer, 'activation', 'None')
    if activation != 'None':
        activation = activation.__name__
    print(f"{layer.name:<20} | {type(layer).__name__:<12} | {activation:<10} | {str(layer.trainable):<10}")

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "best_dates_model.keras",
    monitor="val_accuracy",
    save_best_only=True
)

print("Starting training")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=1000,
    callbacks=[early_stop, checkpoint]

)

print("Training complete!")


plt.figure(figsize=(12, 4))

# 1. Plot the Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# 2. Plot the Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.savefig('dates_training_performance.png', dpi=300) 
print("Performance plots saved as 'dates_training_performance.png'")

plt.show()