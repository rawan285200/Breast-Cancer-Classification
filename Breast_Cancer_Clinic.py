
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    cross_validate
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone


# load dataset
X, y = load_breast_cancer(return_X_y=True)

def load_data() -> tuple:
    """Return X (569 x 30) and y (569,) for the breast cancer dataset."""
    return load_breast_cancer(return_X_y=True)


X, y = load_data()

print("X shape:", X.shape)
print("y shape:", y.shape)

# spliing data into k-folds

def cv_folds(k: int = 5, seed: int = 0) -> StratifiedKFold:
    """The folds every function in this lab uses, so everyone's numbers match."""
    return StratifiedKFold(
        n_splits=k,
        shuffle=True,
        random_state=seed
    )

folds = cv_folds()

for train_idx, test_idx in folds.split(X, y):
    print("Training samples:", len(train_idx))
    print("Testing samples:", len(test_idx))


#define our models in dictonary

def make_models(seed: int = 0) -> dict:
    """Return a dict with exactly these five keys and untrained models."""

    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=1000),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=seed),
        "svm": SVC(kernel="rbf", C=1.0)
    }

models = make_models()

for name, model in models.items():
    print(name, ":", model)

#build pipeline
def build_pipeline(model, scale: bool = True) -> Pipeline:
    """Return a pipeline with optional feature scaling."""

    if scale:
        return Pipeline([
            ("scale", StandardScaler()),
            ("model", model)
        ])

    return Pipeline([
        ("model", model)
    ])

models = make_models()

for name, model in models.items():
    pipeline = build_pipeline(model, scale=True)
    print(name, ":", pipeline)

# evaluate our models

def compare_models(
    X: np.ndarray,
    y: np.ndarray,
    models: dict,
    k: int = 5,
    seed: int = 0
) -> dict:
    """Compare models using stratified cross-validation."""

    results = {}

    for name, model in models.items():

        pipeline = build_pipeline(model)

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv_folds(k, seed),
            scoring="accuracy"
        )

        results[name] = (scores.mean(), scores.std())

    return results

X, y = load_data()

models = make_models()

results = compare_models(X, y, models)

for name, (mean, std) in results.items():
    print(f"{name}: {mean:.4f} (+/- {std:.4f})")


#formatig result in nicely table

def results_table(results: dict) -> str:
    """Turn the output of compare_models into a text table, best mean first."""

    lines = [f"{'model':<8}{'mean':>7}{'std':>7}"]

    sorted_results = sorted(
        results.items(),
        key=lambda item: item[1][0],
        reverse=True
    )

    for name, (mean, std) in sorted_results:
        lines.append(f"{name:<8}{mean:>7.3f}{std:>7.3f}")

    return "\n".join(lines)

X, y = load_data()

models = make_models()

results = compare_models(X, y, models)

print(results_table(results))

#compared models with scaled and unscaled

def scaling_effect(
    X: np.ndarray,
    y: np.ndarray,
    model,
    test_size: float = 0.2,
    seed: int = 0
) -> dict: 
   
# Compare scaled and unscaled models using TEST DATA

    """Compare model performance with and without scaling on test data."""

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y
    )

    # Unscaled model
    unscaled_model = clone(model)

    unscaled_model.fit(X_train, y_train)

    unscaled_predictions = unscaled_model.predict(X_test)

    unscaled_accuracy = accuracy_score(
        y_test,
        unscaled_predictions
    )

    # Scaled model
    scaled_pipeline = build_pipeline(
        clone(model),
        scale=True
    )

    scaled_pipeline.fit(X_train, y_train)

    scaled_predictions = scaled_pipeline.predict(X_test)

    scaled_accuracy = accuracy_score(
        y_test,
        scaled_predictions
    )

    return {
        "unscaled": unscaled_accuracy,
        "scaled": scaled_accuracy,
        "y_test": y_test,
        "unscaled_predictions": unscaled_predictions,
        "scaled_predictions": scaled_predictions
    }


# Evaluate KNN
models = make_models()

result = scaling_effect(
    X,
    y,
    models["knn"]
)

print("\nKNN Scaling Effect on Test Data")
print("--------------------------------")
print(f"Without scaling: {result['unscaled']:.4f}")
print(f"With scaling:    {result['scaled']:.4f}")


# Classification report for scaled KNN
print("\nClassification Report (Scaled KNN)")
print("-----------------------------------")

print(
    classification_report(
        result["y_test"],
        result["scaled_predictions"],
        target_names=["Malignant", "Benign"]
    )
)


# Confusion Matrix - Without Scaling
cm_unscaled = confusion_matrix(
    result["y_test"],
    result["unscaled_predictions"]
)

disp_unscaled = ConfusionMatrixDisplay(
    confusion_matrix=cm_unscaled,
    display_labels=["Malignant", "Benign"]
)

disp_unscaled.plot(cmap="Blues")
plt.title("KNN - Without Scaling")
plt.title("KNN - Without Scaling")
plt.savefig("images/confusion-matrix-without-scaling.png", dpi=300, bbox_inches="tight")
plt.show()


# Confusion Matrix - With Scaling
cm_scaled = confusion_matrix(
    result["y_test"],
    result["scaled_predictions"]
)

disp_scaled = ConfusionMatrixDisplay(
    confusion_matrix=cm_scaled,
    display_labels=["Malignant", "Benign"]
)

disp_scaled.plot(cmap="Greens")
plt.title("KNN - With Scaling")
plt.title("KNN - With Scaling")
plt.savefig("images/confusion-matrix-with-scaling.png", dpi=300, bbox_inches="tight")
plt.show()
