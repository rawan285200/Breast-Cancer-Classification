# Gradient Descent Lab – Machine Learning

A hands-on Machine Learning lab that demonstrates how **Gradient Descent** learns a linear regression model and how the same optimization concept can be applied to **Logistic Regression** for pass/fail classification.

## Project Overview

This lab covers:

- Measuring prediction errors using Mean Squared Error (MSE).
- Calculating gradients and updating model parameters.
- Implementing Gradient Descent using a loop.
- Visualizing the loss reduction during training.
- Applying the Sigmoid function for binary classification.
- Calculating Log Loss for pass/fail predictions.

## Technologies Used

- Python
- NumPy
- Matplotlib

## Project Structure

```text
05-gradient-descent/
│
├── code/
│   ├── lab.py
│   └── requirements.txt
│
├── data/
│   ├── german_credit.csv
│   └── README.md
│
├── images/
│   ├── gradient-descent-loss.png
│   ├── gradient-descent-start-vs-end.png
│   └── sigmoid-function.png
│
├── LAB_BRIEF.md
├── REPORT_TEMPLATE.md
└── README.md
```

## Visualizations

### 1. Gradient Descent Loss

Shows how the loss changes during the training process.

![Gradient Descent Loss](images/gradient-descent-loss.png)

### 2. Gradient Descent: Start vs End

Compares the loss at the beginning and at the end of training.

![Gradient Descent Start vs End](images/gradient-descent-start-vs-end.png)

### 3. Sigmoid Function

Visualizes the Sigmoid activation function and its decision boundary at 0.5.

![Sigmoid Function](images/sigmoid-function.png)

## How to Run

1. Clone the repository.
2. Navigate to the project folder.
3. Create and activate a virtual environment.
4. Install the required libraries.
5. Run the Python script.

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r code/requirements.txt
```

Run the lab:

```bash
python code/lab.py
```

## Learning Objectives

The main goal of this lab is to understand how Gradient Descent optimizes model parameters step by step and how this optimization technique is used in both regression and classification problems.

---

**Author:** Rawan Mostafa