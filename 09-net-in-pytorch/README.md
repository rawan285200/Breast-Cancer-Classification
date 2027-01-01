# Handwritten Digits Classification – Deep Learning with PyTorch

A Deep Learning project that uses a Neural Network built with **PyTorch** to recognize handwritten digits (0–9) from image data.

The project demonstrates the complete model training workflow, including data preparation, normalization, training, validation, early stopping, and final evaluation on unseen test data.

## Project Overview

The main objectives are:

- Load and explore the handwritten digits dataset.
- Normalize pixel values to the range [0, 1].
- Split the dataset into training, validation, and test sets.
- Build a Neural Network using PyTorch.
- Train the model using the Adam optimizer and Cross-Entropy Loss.
- Monitor training and validation loss.
- Apply Early Stopping to keep the best model.
- Evaluate model performance on unseen test data.
- Inspect misclassified digits and their prediction probabilities.

## Dataset

The project uses the **Scikit-learn Digits Dataset**.

- Total samples: 1,797 handwritten digit images.
- Image dimensions: 8 × 8 pixels.
- Number of features: 64 pixels.
- Classes: 10 digits (0–9).
- Pixel values: 0–16 before normalization.

### Dataset Split

| Dataset | Number of Samples |
|---|---:|
| Training | 1,077 |
| Validation | 360 |
| Testing | 360 |

## Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```text
09-net-in-pytorch/
│
├── code/
│   ├── lab.py
│   └── requirements.txt
│
├── images/
│   ├── first-digit.png
│   ├── training-validation-loss.png
│   └── misclassified-digit.png
│
├── LAB_BRIEF.md
├── REPORT_TEMPLATE.md
└── README.md
```

## Visualizations

### 1. Sample Handwritten Digit

An example of a handwritten digit from the dataset.

![First Digit](images/first-digit.png)

### 2. Training and Validation Loss

Shows how the training and validation losses change over epochs and highlights the best epoch selected by Early Stopping.

![Training and Validation Loss](images/training-validation-loss.png)

### 3. Misclassified Digit

Displays an example of a digit that the model predicted incorrectly, comparing its true label with the predicted label.

![Misclassified Digit](images/misclassified-digit.png)

## Model Architecture

The Neural Network consists of:

1. Input Layer: 64 features.
2. Hidden Layer: 32 neurons with ReLU activation.
3. Output Layer: 10 neurons representing digit classes (0–9).

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Cross-Entropy Loss |
| Batch Size | 32 |
| Maximum Epochs | 300 |
| Early Stopping Patience | 10 |

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/rawan285200/Depi_Laps_Rawan_Mostafa.git
```

### 2. Navigate to the Project

```bash
cd Depi_Laps_Rawan_Mostafa/09-net-in-pytorch
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r code/requirements.txt
```

### 6. Run the Project

```bash
python code/lab.py
```

## Evaluation

The model is evaluated using a separate test dataset that it has never seen during training.

The evaluation includes:

- Test Accuracy.
- Number of Misclassified Digits.
- Top Two Prediction Probabilities for a Misclassified Sample.
- Training Accuracy.

Actual evaluation results are printed when the script runs.

## Learning Outcomes

Through this project, I practiced building and training Neural Networks with PyTorch, handling image datasets, implementing Early Stopping, monitoring model performance, and evaluating classification results on unseen data.

---

**Author:** Rawan Mostafa