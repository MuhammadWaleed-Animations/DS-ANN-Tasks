from tensorflow.keras.layers import (
    Input, Dense, Conv2D, MaxPooling2D,
    Flatten, Concatenate, Add, GlobalAveragePooling2D
)
from tensorflow.keras.models import Model
from tensorflow.keras.utils import plot_model


image_input = Input(shape=(250,250,3), name="image_input")
meta_input = Input(shape=(10,), name="metadata_input")

# Image Branch

x = Conv2D(32, (3,3), activation='relu', padding='same')(image_input)
x = MaxPooling2D((2,2))(x)

# Residual block (skip connection)
res = Conv2D(32, (3,3), activation='relu', padding='same')(x)
res = Conv2D(32, (3,3), padding='same')(res)

x = Add()([x, res])

x = MaxPooling2D((2,2))(x)

x = Conv2D(64, (3,3), activation='relu')(x)

# Global feature vector
img_features = GlobalAveragePooling2D()(x)

# Metadata Branch

meta = Dense(32, activation='relu')(meta_input)
meta = Dense(16, activation='relu')(meta)

# Merge both branches

merged = Concatenate()([img_features, meta])

# Shared dense layers
z = Dense(128, activation='relu')(merged)
z = Dense(64, activation='relu')(z)

# Multiple outputs

classification_output = Dense(1, activation='sigmoid', name="class_output")(z)
score_output = Dense(1, activation='linear', name="score_output")(z)

# Build model
model = Model(
    inputs=[image_input, meta_input],
    outputs=[classification_output, score_output]
)

plot_model(
    model,
    to_file="model.png",
    show_shapes=True,
    show_layer_names=True,
    expand_nested=True
)