
"""Lab 09: build a program that reads handwritten digits, and prove how well it reads digits it has never seen.

The exercises page (LAB_BRIEF.md in the download) has the steps, the plans in plain words and the numbers to expect.
Work from top to bottom. Write your own code under each checkpoint, run the file, and check the printed number
before you go on. Function names are up to you.
"""

import copy  # noqa: F401
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Images folder path
PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

X, y = load_digits(return_X_y=True)
print("digits:", len(X), " pixels per digit:", X.shape[1])

# --- Checkpoint 1: prepare ---------------------------------------------

# Step 1: Show the first digit
plt.figure()
plt.imshow(X[0].reshape(8, 8), cmap="gray_r")
plt.title(f"Label: {y[0]}")
plt.savefig(IMAGES_DIR / "first-digit.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("First digit label:", y[0])

# Step 2: Normalize pixel values
X = X / 16.0

# Step 3: Split data into training and test sets
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=0
)

# Split the remaining data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    stratify=y_temp,
    random_state=0
)

# Step 4: Convert NumPy arrays into PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.int64)
y_val = torch.tensor(y_val, dtype=torch.int64)
y_test = torch.tensor(y_test, dtype=torch.int64)

# Check the results
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))

print("Minimum pixel:", X_train.min().item())
print("Maximum pixel:", X_train.max().item())


# --- Checkpoint 2: train one epoch, then ten ---------------------------

torch.manual_seed(0)

# Build the neural network
model = nn.Sequential(
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 10)
)

# Define the loss function
loss_fn = nn.CrossEntropyLoss()

# Define the optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Create the DataLoader
train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# Calculate loss before training
model.train()

with torch.no_grad():
    initial_outputs = model(X_train)
    initial_loss = loss_fn(initial_outputs, y_train)

print("Loss before training:", initial_loss.item())

# Train for 10 epochs
for epoch in range(10):

    batch_losses = []

    for digits, labels in train_loader:

        optimizer.zero_grad()
        outputs = model(digits)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_losses.append(loss.item())

    average_loss = sum(batch_losses) / len(batch_losses)

    print(f"Epoch {epoch + 1}: Loss = {average_loss:.4f}")


# --- Checkpoint 3: keep the best version -------------------------------

torch.manual_seed(0)

# Start with a new model
model = nn.Sequential(
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 10)
)

# Create a new optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Variables for early stopping
best_loss = float("inf")
best_epoch = 0
best_copy = None
waited = 0
patience = 10

# Store losses for plotting
train_losses = []
val_losses = []

# Train for up to 300 epochs
for epoch in range(1, 301):

    # Training phase
    model.train()
    batch_losses = []

    for digits, labels in train_loader:

        optimizer.zero_grad()
        outputs = model(digits)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_losses.append(loss.item())

    average_train_loss = sum(batch_losses) / len(batch_losses)
    train_losses.append(average_train_loss)

    # Validation phase
    model.eval()

    with torch.no_grad():
        val_outputs = model(X_val)
        val_loss = loss_fn(val_outputs, y_val)

    current_val_loss = val_loss.item()
    val_losses.append(current_val_loss)

    # Check if validation loss improved
    if current_val_loss < best_loss:

        best_loss = current_val_loss
        best_epoch = epoch

        # Save the best model parameters
        best_copy = copy.deepcopy(model.state_dict())

        waited = 0

    else:
        waited += 1

        # Stop if there is no improvement for 10 epochs
        if waited == patience:
            stopped_epoch = epoch
            break

# Restore the best model
model.load_state_dict(best_copy)

# Print results
print("Best epoch:", best_epoch)
print("Best validation loss:", best_loss)
print("Training stopped at epoch:", stopped_epoch)

# Plot training and validation losses
plt.figure(figsize=(10, 5))

plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training Loss")
plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation Loss")

plt.axvline(best_epoch, linestyle="--", label="Best Epoch")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid()

plt.savefig(IMAGES_DIR / "training-validation-loss.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


# --- Checkpoint 4: test once -------------------------------------------

# Put the model in evaluation mode
model.eval()

# Make predictions without learning
with torch.no_grad():

    scores = model(X_test)
    chances = torch.softmax(scores, dim=1)
    predictions = chances.argmax(dim=1)

    accuracy = (predictions == y_test).float().mean().item()

    wrong_indices = (predictions != y_test).nonzero(as_tuple=True)[0]

# Print results
print("Test Accuracy:", accuracy)
print("Test Accuracy (%):", accuracy * 100)
print("Number of misread digits:", len(wrong_indices))

# Show one misread digit
if len(wrong_indices) > 0:

    i = wrong_indices[0].item()

    plt.figure()
    plt.imshow(X_test[i].reshape(8, 8), cmap="gray_r")
    plt.title(f"True: {y_test[i].item()} | Predicted: {predictions[i].item()}")

    plt.savefig(IMAGES_DIR / "misclassified-digit.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    print("True label:", y_test[i].item())
    print("Predicted label:", predictions[i].item())

    # Get the two highest probabilities
    top_values, top_indices = chances[i].topk(2)

    print("Top two predictions:")

    for digit, probability in zip(top_indices, top_values):
        print(f"Digit {digit.item()}: {probability.item():.4f}")

else:
    print("No misclassified digits found.")

# Calculate training accuracy for the README
with torch.no_grad():
    train_predictions = model(X_train).argmax(dim=1)
    train_accuracy = (train_predictions == y_train).float().mean().item()

print("Training Accuracy:", train_accuracy)
print("Training Accuracy (%):", train_accuracy * 100)
