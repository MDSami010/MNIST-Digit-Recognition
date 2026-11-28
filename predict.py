import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load the trained model
model = tf.keras.models.load_model('mnist_cnn.keras')

print("Model loaded successfully.")

# Load your handwritten digit image
image = tf.keras.utils.load_img(
    "my_digit3.png", 
    target_size=(28, 28), 
    color_mode="grayscale"
)

# Convert the image to a numpy array
image_array = tf.keras.utils.img_to_array(image)
print("Original image shape:", image_array.shape)

# Normalize the image
image_array = image_array.astype("float32") / 255.0

# Add batch dimension
image_array = np.expand_dims(image_array, axis=0)

# Make prediction on our handwritten digit
prediction = model.predict(image_array, verbose=0)

predicted_digit = np.argmax(prediction[0])

print(f"Predicted digit: {predicted_digit}")

# Display our handwritten digit
plt.imshow(image_array[0].squeeze(), cmap="gray")
plt.title(f"Predicted digit: {predicted_digit}")
plt.axis("off")
plt.show()
