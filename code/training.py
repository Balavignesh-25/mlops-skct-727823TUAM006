# Bala Vignesh N - 727823TUAM006
import time
import os
import tempfile
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score

STUDENT_NAME = "Bala Vignesh N"
ROLL_NUMBER = "727823TUAM006"
DATASET_NAME = "Breast Cancer Tumor Classification"

def load_data(test_size=0.2, random_state=42):
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test

def compute_model_size_mb(model):
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        joblib.dump(model, tmp.name)
        size_mb = os.path.getsize(tmp.name) / (1024 * 1024)
    os.remove(tmp.name)
    return size_mb

def run_experiment(model_name, model, X_train, X_test, y_train, y_test, seed):
    n_features = X_train.shape[1]

    with mlflow.start_run(run_name=f"{model_name}_seed{seed}") as run:
        # Tags
        mlflow.set_tag("student_name", STUDENT_NAME)
        mlflow.set_tag("roll_number", ROLL_NUMBER)
        mlflow.set_tag("dataset", DATASET_NAME)

        start_time = time.time()
        model.fit(X_train, y_train)
        training_time_seconds = time.time() - start_time

        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            y_proba = (scores - scores.min()) / (scores.max() - scores.min())
        else:
            y_proba = None

        f1 = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan

        model_size_mb = compute_model_size_mb(model)

        # Log params
        if hasattr(model, "get_params"):
            for k, v in model.get_params().items():
                mlflow.log_param(k, v)
        mlflow.log_param("random_seed", seed)
        mlflow.log_param("model_name", model_name)

        # Log metrics
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        if not np.isnan(roc_auc):
            mlflow.log_metric("roc_auc", roc_auc)

        # Operational metrics
        mlflow.log_metric("training_time_seconds", training_time_seconds)
        mlflow.log_metric("model_size_mb", model_size_mb)
        mlflow.log_metric("n_features", n_features)

        # Log model artifact
        mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"Run {run.info.run_id} | {model_name} | F1={f1:.4f}, ROC-AUC={roc_auc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, time={training_time_seconds:.3f}s, size={model_size_mb:.3f} MB")

        return run.info.run_id, f1

def main():
    mlflow.set_experiment(f"SKCT_{ROLL_NUMBER}_BreastCancerTumorClassification")

    seeds = [1, 2, 3, 4]  # 4 seeds
    X_train, X_test, y_train, y_test = load_data()
    experiments = []

    # Logistic Regression
    for seed in seeds:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0 + 0.5 * seed, solver="lbfgs", random_state=seed))
        ])
        run_id, f1 = run_experiment("logreg", model, X_train, X_test, y_train, y_test, seed)
        experiments.append((run_id, f1))

    # Random Forest
    for seed in seeds:
        model = RandomForestClassifier(n_estimators=50 + 10 * seed, max_depth=None, random_state=seed, n_jobs=-1)
        run_id, f1 = run_experiment("rf", model, X_train, X_test, y_train, y_test, seed)
        experiments.append((run_id, f1))

    # SVM
    for seed in seeds:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=0.5 * seed, kernel="rbf", probability=True, random_state=seed))
        ])
        run_id, f1 = run_experiment("svm", model, X_train, X_test, y_train, y_test, seed)
        experiments.append((run_id, f1))

    best_run_id, best_f1 = max(experiments, key=lambda x: x[1])
    print(f"Best run: {best_run_id} with F1={best_f1:.4f}")

if __name__ == "__main__":
    main()