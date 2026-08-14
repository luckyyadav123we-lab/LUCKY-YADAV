"""
AI Digit Recognizer — Draw a digit, watch a neural network read it.
=====================================================================
A self-contained deep learning project:
  1. Trains a Convolutional Neural Network (CNN) on the MNIST dataset
     (60,000 handwritten digit images), OR loads a previously trained model.
  2. Opens a GUI where you draw a digit with your mouse.
  3. The model predicts what digit you drew, live.

HOW TO RUN IN PYCHARM:
  1. Create a new Python project / open PyCharm.
  2. Paste this whole file as `digit_recognizer.py`.
  3. Open PyCharm's terminal and install dependencies:
         pip install tensorflow numpy pillow
  4. Right-click the file -> Run 'digit_recognizer'.
  5. First run will train the model (~1-2 minutes on CPU). After that,
     it saves the model to disk and loads instantly on future runs.
"""

import os
import numpy as np
import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import tensorflow as tf
from tensorflow.keras import layers, models

MODEL_PATH = "digit_model.keras"


# ----------------------------------------------------------------------
# STEP 1: Build and train (or load) the model
# ----------------------------------------------------------------------
def get_model():
    if os.path.exists(MODEL_PATH):
        print("Loading existing trained model...")
        return tf.keras.models.load_model(MODEL_PATH)

    print("No saved model found. Training a new one on MNIST...")

    # MNIST: 60,000 training images + 10,000 test images of handwritten digits
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Normalize pixel values from 0-255 to 0-1 (helps the network learn faster)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Add a channel dimension: (28, 28) -> (28, 28, 1) since CNNs expect a channel axis
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    # Build a small but effective CNN
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Conv2D(64, kernel_size=3, activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),  # 10 output classes: digits 0-9
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(x_train, y_train, epochs=5, batch_size=128,
              validation_split=0.1, verbose=1)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc * 100:.2f}%")

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model


# ----------------------------------------------------------------------
# STEP 2: GUI for drawing + live prediction
# ----------------------------------------------------------------------
class DigitRecognizerApp:
    def __init__(self, model):
        self.model = model

        self.window = tk.Tk()
        self.window.title("AI Digit Recognizer")
        self.window.resizable(False, False)

        self.canvas_size = 280  # displayed canvas size (scaled up for easy drawing)
        self.canvas = tk.Canvas(
            self.window, width=self.canvas_size, height=self.canvas_size,
            bg="black", cursor="cross"
        )
        self.canvas.grid(row=0, column=0, columnspan=3, padx=10, pady=10)

        # This image mirrors what's drawn on the canvas, used for prediction
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)

        self.result_label = tk.Label(
            self.window, text="Draw a digit (0-9)", font=("Helvetica", 20)
        )
        self.result_label.grid(row=1, column=0, columnspan=3, pady=5)

        predict_btn = tk.Button(self.window, text="Predict", command=self.predict)
        predict_btn.grid(row=2, column=0, pady=10)

        clear_btn = tk.Button(self.window, text="Clear", command=self.clear)
        clear_btn.grid(row=2, column=1, pady=10)

        self.window.mainloop()

    def paint(self, event):
        r = 10  # brush radius
        x, y = event.x, event.y
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="Draw a digit (0-9)")

    def predict(self):
        # Resize the 280x280 drawing down to MNIST's 28x28 format
        img = self.image.resize((28, 28))
        img_array = np.array(img).astype("float32") / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)

        prediction = self.model.predict(img_array, verbose=0)
        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        self.result_label.config(
            text=f"Prediction: {digit}  ({confidence:.1f}% confident)"
        )


# ----------------------------------------------------------------------
# STEP 3: Run everything
# ----------------------------------------------------------------------
if __name__ == "__main__":
    trained_model = get_model()
    DigitRecognizerApp(trained_model)