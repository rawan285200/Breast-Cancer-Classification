# Breast Cancer Classification – Machine Learning

A machine learning project that uses the Breast Cancer Wisconsin dataset to classify tumors as **Malignant** or **Benign** using multiple classification algorithms.

The project compares different machine learning models using Stratified K-Fold Cross-Validation and investigates the impact of feature scaling on K-Nearest Neighbors (KNN).

## Project Overview

The main objectives are:

- Load and explore the Breast Cancer dataset.
- Split the data using Stratified K-Fold Cross-Validation.
- Build and compare five classification models.
- Use Scikit-learn Pipelines for preprocessing and modeling.
- Compare KNN performance with and without feature scaling.
- Evaluate the final model using test data.
- Generate a Classification Report and Confusion Matrices.

## Dataset

The project uses the built-in Breast Cancer Wisconsin dataset from `sklearn.datasets`.

| Property | Value |
|---|---|
| Total Samples | 569 |
| Features | 30 |
| Classes | 2 |
| Malignant Samples | 212 |
| Benign Samples | 357 |

**Target Classes:**
- Malignant (0)
- Benign (1)

## Technologies & Libraries

- Python
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Models

The following five models were implemented:

1. **Dummy Classifier** – Baseline model.
2. **Logistic Regression** – Linear classification algorithm.
3. **K-Nearest Neighbors (KNN)** – Distance-based classification algorithm.
4. **Decision Tree** – Tree-based classification algorithm.
5. **Support Vector Machine (SVM)** – Margin-based classification algorithm.

## Methodology

### 1. Data Loading

Loaded the Breast Cancer dataset using `load_breast_cancer()`.

### 2. Cross-Validation

Used `StratifiedKFold` with:
- 5 folds
- Shuffling enabled
- Random state = 0

### 3. Pipeline Construction

Created Scikit-learn Pipelines to optionally apply `StandardScaler` before model training.

### 4. Model Evaluation

Compared all five models using:
- Accuracy
- Mean accuracy
- Standard deviation

### 5. Scaling Experiment

Used `train_test_split` with:
- 80% Training Data
- 20% Testing Data
- Stratified splitting

Compared KNN performance with and without StandardScaler.

### 6. Performance Visualization

Generated:
- Classification Report
- Confusion Matrix without scaling
- Confusion Matrix with scaling

## Results

### Cross-Validation Results

| Model | Mean Accuracy | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 97.89% | 1.42% |
| SVM | 97.71% | 0.70% |
| KNN | 96.49% | 2.15% |
| Decision Tree | 92.62% | 2.52% |
| Dummy Classifier | 62.74% | 0.39% |

### KNN: Scaling Comparison

| Evaluation | Accuracy |
|---|---:|
| Without Scaling | 91.23% |
| With Scaling | 95.61% |

**Observation:** Feature scaling improved KNN accuracy by approximately 4.38 percentage points.

### Confusion Matrices

The following confusion matrices compare KNN performance before and after applying StandardScaler on the test dataset.

#### KNN – Without Scaling

![Confusion Matrix Without Scaling](images/confusion-matrix-without-scaling.png)

#### KNN – With Scaling

![Confusion Matrix With Scaling](images/confusion-matrix-with-scaling.png)

### Classification Report – Scaled KNN

| Metric | Malignant | Benign |
|---|---:|---:|
| Precision | 0.97 | 0.95 |
| Recall | 0.90 | 0.99 |
| F1-Score | 0.94 | 0.97 |

**Test Accuracy: 95.61%**

## Project Structure

```text
Breast-Cancer-Classification/
│
├── Breast_Cancer_Clinic.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── images/
│   ├── confusion-matrix-without-scaling.png
│   └── confusion-matrix-with-scaling.png
│
└── venv/                  # Local virtual environment (not committed)
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd Breast-Cancer-Classification
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Project

```bash
python Breast_Cancer_Clinic.py
```

## Requirements

The `requirements.txt` file contains:

```text
numpy
scikit-learn
matplotlib
```

## Key Learnings

Through this project, I practiced:

- Building reusable Python functions.
- Working with classification algorithms.
- Implementing Stratified K-Fold Cross-Validation.
- Using Scikit-learn Pipelines.
- Understanding the importance of feature scaling.
- Evaluating classification models.
- Interpreting Confusion Matrices and Classification Reports.

## Author

**Rawan Mostafa**

Computer & Control Engineering Graduate | AI & Machine Learning Enthusiast

- GitHub: [rawan285200](https://github.com/rawan285200)