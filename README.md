# MNIST Handwritten Digit Recognition

A handwritten digit recognition application built using **Python, TensorFlow, and Convolutional Neural Networks (CNN)**. The project trains a deep learning model on the MNIST dataset and provides a graphical interface where users can draw digits and receive real-time predictions.

## Project Overview

The application recognizes handwritten digits from **0 to 9** using a CNN trained on the MNIST dataset.

It includes a Tkinter-based drawing interface that allows users to draw digits using their mouse. The drawn image is processed, resized into an MNIST-compatible format, and passed to the trained model for prediction.

## Features

- **CNN-based digit recognition** using TensorFlow and Keras.
- **MNIST dataset training** with 60,000 training images and 10,000 test images.
- **Interactive drawing canvas** built with Tkinter.
- **Smooth drawing experience** using mouse input.
- **Image preprocessing**, including:
  - Bounding-box detection
  - Digit cropping
  - Padding and centering
  - Resizing to 28×28 pixels
  - Pixel normalization
- **Real-time prediction** of handwritten digits.
- **Confidence score** displayed alongside predictions.
- **Clear canvas functionality** to draw new digits.
- **Debug image generation** to inspect the processed input.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.13 | Programming language |
| TensorFlow / Keras | Deep learning framework |
| NumPy | Numerical operations and image arrays |
| Pillow (PIL) | Image processing |
| Tkinter | Graphical user interface |
| MNIST | Handwritten digit dataset |

## CNN Architecture

The project uses a Convolutional Neural Network to learn visual patterns from handwritten digits.

| Layer | Configuration |
|---|---|
| Input | 28 × 28 × 1 |
| Convolutional Layer 1 | 32 filters, 3×3, ReLU |
| Max Pooling 1 | 2×2 |
| Convolutional Layer 2 | 64 filters, 3×3, ReLU |
| Max Pooling 2 | 2×2 |
| Flatten | Converts feature maps into a vector |
| Dense Layer | 128 neurons, ReLU |
| Output Layer | 10 neurons, Softmax |

**Total trainable parameters:** 225,034

The model uses:
- Adam optimizer
- Sparse Categorical Crossentropy loss
- Accuracy as an evaluation metric

## Model Performance

The trained model achieved approximately **99% test accuracy** on the MNIST test dataset.

| Metric | Result |
|---|---|
| Dataset | MNIST |
| Training epochs | 5 |
| Test accuracy | Approximately 99% |
| Model format | `.keras` |

*Results may vary slightly between training runs.*

## Project Structure

```text
MNIST-Digit-Recognition/
│
├── train.py              # Trains and evaluates the CNN model
├── predict.py            # Predicts digits from custom image files
├── app.py                # Tkinter graphical application
├── mnist_cnn.keras       # Saved trained model
├── debug_digit.png       # Processed image for debugging
├── README.md             # Project documentation
│
└── venv/                 # Python virtual environment
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/MNIST-Digit-Recognition.git
```

### 2. Navigate to the project directory

```bash
cd MNIST-Digit-Recognition
```

### 3. Create a virtual environment

```bash
py -3.13 -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install tensorflow numpy pillow
```

Tkinter is included with standard Windows Python installations.

## Running the Project

### Train the model

```bash
python train.py
```

This loads the MNIST dataset, trains the CNN, evaluates its performance, and saves the trained model as:

```text
mnist_cnn.keras
```

### Run the graphical application

Make sure `mnist_cnn.keras` is in the project root, then execute:

```bash
python app.py
```

### Run custom image prediction

```bash
python predict.py
```

Make sure the custom image filename expected by `predict.py` is present in the project directory.

## How the Application Works

1. The user draws a digit on the Tkinter canvas.
2. Mouse movements are captured and converted into a digital image.
3. The application detects the digit's bounding box.
4. The digit is cropped, padded, centered, and resized.
5. The image is converted into a NumPy array.
6. Pixel values are normalized between 0 and 1.
7. The trained CNN processes the image.
8. The application displays the predicted digit and its confidence score.

## Application Preview

The graphical interface provides:

- A black drawing canvas with white strokes.
- A Clear button to erase the current drawing.
- A Predict button to run digit recognition.
- A prediction display showing the recognized digit.
- A confidence percentage for the prediction.

## Learning Outcomes

Through this project, I explored:

- Fundamentals of Artificial Neural Networks.
- Convolutional Neural Networks and image classification.
- Training and evaluating deep learning models.
- Image preprocessing for machine learning.
- Saving and loading trained Keras models.
- Integrating a machine learning model with a desktop GUI.
- Building an end-to-end machine learning application.

## Future Improvements

- Display probability scores for all ten digits.
- Add prediction history.
- Improve the graphical interface.
- Test recognition on a larger collection of custom handwritten digits.
- Package the application as a standalone Windows executable.
- Explore additional CNN architectures and preprocessing techniques.

## Author

**MD Sami**

Developed as a hands-on machine learning and deep learning project.

---

*If you find this project useful, consider giving the repository a star!* ⭐
