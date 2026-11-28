import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

print("TensorFlow version:", tf.__version__)

# Load the MNIST dataset
((x_train, y_train), (x_test, y_test)) = tf.keras.datasets.mnist.load_data()

print("Training data shape:", x_train.shape, y_train.shape)
print("Test data shape:", x_test.shape, y_test.shape)

# Normalize pixel values from 0-255 to 0-1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

print("pixel value range:", x_train.min(), "to", x_train.max())

#Display the first handwritten digit from the training set
plt.imshow(x_train[0], cmap='gray')
plt.title(f"Digit: {y_train[0]}")
plt.axis('off')
plt.show()

#prepare data for convolutional neural network
# Add channel dimension to the images
x_train = x_train[..., np.newaxis]
x_test = x_test[..., np.newaxis]

print("Training data shape after adding channel dimension:", x_train.shape)
print("Test data shape after adding channel dimension:", x_test.shape)

#Build the convolutional neural network model
model = tf.keras.Sequential([
    
    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation='relu'
    ),

    tf.keras.layers.Dense(
        10,
        activation='softmax'
    )
])

#Display the Convolutional Neural Network model structure
model.summary()

#Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Model compiled successfully.")

#Train the model
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_split=0.1
)

#Evaluate the model on the test data
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {test_accuracy:.2f}")
print(f"Test loss: {test_loss:.2f}")

#Make predictions on the test data
predictions = model.predict(x_test, verbose=0)

predicted_digit = np.argmax(predictions[0])
print(f"Predicted digit for the first test image: {predicted_digit}")
print(f"Actual digit for the first test image: {y_test[0]}")

#Display the first test image and its predicted label
plt.imshow(x_test[0].squeeze(), cmap='gray')
plt.title(f"Predicted: {predicted_digit}, Actual: {y_test[0]}")
plt.axis('off')
plt.show()

#Save the trained model
model.save('mnist_cnn.keras')

print("Model saved successfully as 'mnist_cnn.keras'.")
