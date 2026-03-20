from tensorflow.keras.utils import image_dataset_from_directory as load_dataset
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Rescaling, Flatten, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

dataDir = './Rice_Image_Dataset'
width = 128
height = 128
batchSize = 32

train_ds = load_dataset(
    dataDir,
    validation_split=0.2,
    subset="training",
    seed=6824,
    image_size=(width,height),
    batch_size=batchSize
)

val_ds = load_dataset(
    dataDir,
    validation_split=0.2,
    subset='validation',
    seed=6824,
    image_size=(width,height),
    batch_size=batchSize
)

print(train_ds.class_names)
print(val_ds.class_names)
print(train_ds.cardinality())
print(val_ds.cardinality())


# for images, labels in train_ds.take(1):
#     plt.figure(figsize=(10, 10))

#     for i in range(9):
#         ax = plt.subplot(3, 3, i + 1)
        
#         plt.imshow(images[i].numpy().astype("uint8"))
        
#         plt.title(train_ds.class_names[labels[i]])
#         plt.axis("off")
        
#     plt.show()

print("Optimizing datasets for performance...")
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


image_input = Input(shape=(width,height,3), name="image_input")
rescaled_images = Rescaling(scale=1./255)(image_input)
flattened_images = Flatten()(rescaled_images)
hidden_layer1 = Dense(units=128, activation="relu", name="hidden_layer1")(flattened_images)
hidden_layer2 = Dense(units=64, activation="relu",name="hidden_layer2")(hidden_layer1)
output_layer = Dense(units=5, activation="softmax",name="output_layer")(hidden_layer2)

model = Model(
    inputs = [image_input],
    outputs = [output_layer]
)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

model.save("base_model.keras")

print(f"{'Layer Name':<20} | {'Type':<12} | {'Activation':<10} | {'Trainable':<10}")
print("-" * 65)

for layer in model.layers:
    activation = getattr(layer, 'activation', 'None')
    if activation != 'None':
        activation = activation.__name__
    print(f"{layer.name:<20} | {type(layer).__name__:<12} | {activation:<10} | {str(layer.trainable):<10}")


# print("Starting Training")

# history = model.fit(
#     train_ds,
#     validation_data=val_ds,
#     epochs=5 
# )

# print("Training complete!")

# model.save("rice_classifier_model.keras")
# print("Model saved successfully as 'rice_classifier_model.keras'!")


##Baby Sitter

early_stop = EarlyStopping(
    monitor='val_loss', 
    patience=3, 
    restore_best_weights=True
)

# Save the model ONLY when it hits a new high score in validation accuracy
checkpoint = ModelCheckpoint(
    'best_rice_model.keras',
    monitor='val_accuracy',
    save_best_only=True
)

print("Starting training with babysitters...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=100,
    callbacks=[early_stop, checkpoint] 
)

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

plt.savefig('training_performance.png', dpi=300) 
print("Performance plots saved as 'training_performance.png'")

plt.show()