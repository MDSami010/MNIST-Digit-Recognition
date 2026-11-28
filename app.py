import tkinter as tk
import tensorflow as tf
import numpy as np
from PIL import Image, ImageDraw

# Load the pre-trained MNIST model
model = tf.keras.models.load_model("mnist_cnn.keras")
print("Model loaded successfully.")

# Create the main application window
window = tk.Tk()
window.title("MNIST Digit Recognizer")
window.geometry("500x650")

# Create a canvas for drawing the digit
canvas = tk.Canvas(window, 
                   width=400, 
                   height=400, 
                   bg="Black"
                   )
canvas.pack(pady=20)

#Store the mouse drawing points
drawing_points = []

# Function to draw when the mouse moves
def draw(event):
    x = event.x
    y = event.y

    if drawing_points:
      last_x, last_y = drawing_points[-1]

      canvas.create_line(
          last_x,  
          last_y, 
          x, 
          y,
          fill="white",
          width=16,
          capstyle=tk.ROUND,
          smooth=True
          )
      
    drawing_points.append((x, y))

#Connect the draw function to mouse drag events
canvas.bind("<B1-Motion>", draw)

#Function to clear the canvas
def clear_canvas():
    canvas.delete("all")
    drawing_points.clear()

# Function to predict the drawn digit
def predict_digit():
    # Create a blank image with a black background
    image = Image.new("L", (400, 400), color=0)

    # Draw the user's strokes in white
    draw_image = ImageDraw.Draw(image)

    for i in range(1, len(drawing_points)):
        x1, y1 = drawing_points[i - 1]
        x2, y2 = drawing_points[i]

        draw_image.line(
            [x1, y1, x2, y2],
            fill=255,
            width=16
        )

    # Find the bounding box of the drawn digit
    bbox = image.getbbox()

    # Make sure something was drawn
    if not bbox:
     prediction_label.config(text="Please draw a digit!")
     return

    # Crop the digit from the original 400x400 image
    image = image.crop(bbox)

    # Add padding around the digit
    padding = 20

    width, height = image.size

    padded_width = width + (padding * 2)
    padded_height = height + (padding * 2)

    padded_image = Image.new(
     "L",
     (padded_width, padded_height),
     color=0
     )

    padded_image.paste(image, (padding, padding))

    image = padded_image

    # Make the image square
    width, height = image.size
    size = max(width, height)

    square_image = Image.new(
     "L",
     (size, size),
     color=0
     )

    # Center the digit
    x_offset = (size - width) // 2
    y_offset = (size - height) // 2

    square_image.paste(
     image,
     (x_offset, y_offset)
     )

    # Resize the digit to 20x20
    square_image = square_image.resize(
     (20, 20),
     Image.Resampling.LANCZOS
     )

    # Create the final MNIST-style 28x28 image
    final_image = Image.new(
     "L",
     (28, 28),
     color=0
     )

    # Put the 20x20 digit in the center
    final_image.paste(
     square_image,
     (4, 4)
     )

    image = final_image

    # Show the processed image for debugging
    debug_image = image.resize((280, 280))
    debug_image.save("debug_digit.png")

    # Convert the image to a numpy array
    image_array = np.array(image)

    # Normalize pixel values
    image_array = image_array.astype("float32") / 255.0

    # Add a batch dimension
    image_array = image_array.reshape(
        1, 28, 28, 1
    )

    # Make a prediction using the model
    prediction = model.predict(
        image_array,
        verbose=0
    )

    predicted_digit = np.argmax(prediction[0])
    confidence = np.max(prediction[0]) * 100

    # Print prediction in terminal
    print(f"Predicted digit: {predicted_digit}")
    print(f"Confidence: {confidence:.2f}%")

    # Show prediction inside the GUI
    prediction_label.config(
        text=f"Predicted Digit: {predicted_digit}\n"
             f"Confidence: {confidence:.2f}%"
    )
    
# Create a button to clear the canvas
clear_button = tk.Button(window, 
                         text="Clear", 
                         command=clear_canvas, 
                         font=("Arial", 14)
                         )
clear_button.pack()

# Create the Predict button
predict_button = tk.Button(
    window,
    text="Predict",
    command=predict_digit,
    font=("Arial", 14)
)
predict_button.pack(pady=10)

# Create a label to display the prediction
prediction_label = tk.Label(
    window,
    text="Predicted Digit: ",
    font=("Arial", 20)
)
prediction_label.pack(pady=10)

probability_label =tk.Label(
   window,
   text="",
    font=("Arial", 12),
    justify=tk.LEFT
)
probability_label.pack(pady=5)


# Start the application
window.mainloop()