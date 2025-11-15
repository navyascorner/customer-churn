#imports
import os
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from .data import load_data
from .model import get_rf_pipeline
from .config import BEST_RF_PARAMS

ARTIFACT_DIR = "artifacts"
RESULTS_DIR = "results"

def train_and_evaluate():
    print("Loading the data")
    X_train, y_train, X_test, y_test = load_data()

    print("Vuilding the pipeline")
    pipe = get_rf_pipeline()

    print("Fitting model on training data")
    pipe.fit(X_train, y_train)

    print("Evaluating on test data")
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("\nFinal Random Forest Test Metrics:")
    print("Accuracy:", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall:", round(rec, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Random Forest Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    model_path = os.path.join(ARTIFACT_DIR, "best_model.pkl")
    joblib.dump(pipe, model_path)
    print(f"\nModel saved to: {model_path}")

    results = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "best_params": BEST_RF_PARAMS,
    }

    results_path = os.path.join(RESULTS_DIR, "model_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    train_and_evaluate()
