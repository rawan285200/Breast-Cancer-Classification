
"""Lab 05: teach a loop to find the car's line, then use the same loop to predict pass or fail.

The exercises page (LAB_BRIEF.md in the download) has the formulas, the steps and the numbers to expect.
Work from top to bottom. Write your own code under each checkpoint, run the file, and check the printed number
before you go on. Function names are up to you.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Images folder path
PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

# The car: three photos
time = np.array([1.0, 2.0, 3.0])
position = np.array([1.0, 3.0, 5.0])

# The exam: eight students
hours = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
passed = np.array([0, 0, 0, 1, 0, 1, 1, 1])

print("photos:", len(time), " students:", len(hours))

# --- Checkpoint 1: measure ---

b, w = 0.0, 0.0

prediction = b + w * time
error = prediction - position
loss = np.mean(error ** 2)

print("Prediction:", prediction)
print("Error:", error)
print("Loss:", loss)

# --- Checkpoint 2: one update ---

lr = 0.05

slope_b = 2 * np.mean(error)
slope_w = 2 * np.mean(error * time)

b = b - lr * slope_b
w = w - lr * slope_w

new_prediction = b + w * time
new_error = new_prediction - position
loss = np.mean(new_error ** 2)

print("Slope b:", slope_b)
print("Slope w:", slope_w)
print("Updated b:", b)
print("Updated w:", w)
print("Loss:", loss)

# --- Checkpoint 3: the loop ---

steps = 100
losses = []

for step in range(steps):

    prediction = b + w * time
    error = prediction - position
    loss = np.mean(error ** 2)

    slope_b = 2 * np.mean(error)
    slope_w = 2 * np.mean(error * time)

    b = b - lr * slope_b
    w = w - lr * slope_w

    losses.append(loss)

prediction = b + w * time

print("Final b:", b)
print("Final w:", w)
print("Predicted position at 4 seconds:", b + w * 4)
print("Final loss:", losses[-1])

# Plot 1: Gradient Descent Loss
plt.figure()
plt.plot(losses)
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.title("Gradient Descent Loss")
plt.savefig(IMAGES_DIR / "gradient-descent-loss.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# Plot 2: Start vs End
plt.figure()
plt.plot(losses, label="Loss")

plt.scatter(0, losses[0], color="red", label="Start")
plt.scatter(len(losses) - 1, losses[-1], color="green", label="End")

plt.xlabel("Steps")
plt.ylabel("Loss")
plt.title("Gradient Descent: Start vs End")
plt.legend()
plt.grid()

plt.savefig(IMAGES_DIR / "gradient-descent-start-vs-end.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Checkpoint 4: pass or fail ---

z = b + w * hours
prediction = 1 / (1 + np.exp(-z))

epsilon = 1e-15

loss = -np.mean(
    passed * np.log(prediction + epsilon)
    + (1 - passed) * np.log(1 - prediction + epsilon)
)

error = prediction - passed

slope_b = np.mean(error)
slope_w = np.mean(error * hours)

b = b - lr * slope_b
w = w - lr * slope_w

z = b + w * hours
new_prediction = 1 / (1 + np.exp(-z))

new_loss = -np.mean(
    passed * np.log(new_prediction + epsilon)
    + (1 - passed) * np.log(1 - new_prediction + epsilon)
)

print("Updated b:", b)
print("Updated w:", w)
print("Loss:", new_loss)

# Sigmoid function
x = np.linspace(-10, 10, 100)
y = 1 / (1 + np.exp(-x))

plt.figure()
plt.plot(x, y, label="Sigmoid")

plt.xlabel("Input (z)")
plt.ylabel("Probability")
plt.title("Sigmoid Function")

plt.axhline(y=0.5, color="red", linestyle="--", label="Decision Boundary")
plt.axvline(x=0, color="gray", linestyle="--")

plt.legend()
plt.grid()

plt.savefig(IMAGES_DIR / "sigmoid-function.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()
