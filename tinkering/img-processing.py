from PIL import Image
import numpy as np

image = Image.open(".//dates-data/Ajwa/Ajwa Date (1).JPG")
print("Size:", image.size)
print("Mode:", image.mode)

img_array = np.array(image)
print("Img Array Shape:", img_array.shape)

# Divide by 255.0 to scale the values
img_normalized = img_array / 255.0

print("Max value before:", img_array.max())        # Will be around 255
print("Max value after:", img_normalized.max())    # Will be 1.0


# Flattens (250, 250, 3) into a single 1D array
img_flattened = img_array.flatten()

print("Flattened shape:", img_flattened.shape) 
# Output will be (187500,) because 250 * 250 * 3 = 187,500


# Expands the shape to (1, 250, 250, 3)
img_batched = np.expand_dims(img_array, axis=0)

print("Batched shape:", img_batched.shape)


# Resize to 128x128 pixels
image_resized = image.resize((128, 128))

# Check the new impact on a flattened array
print("Resized flattened shape:", np.array(image_resized).flatten().shape)
# Output will be (128*128*3,) - much more manageable!


# Convert image to grayscale ('L' mode stands for Luminous)
image_gray = image.convert('L')

print("Grayscale Mode:", image_gray.mode)
print("Grayscale Array Shape:", np.array(image_gray).shape)
# Output will be (250, 250) - the '3' channel dimension is gone!