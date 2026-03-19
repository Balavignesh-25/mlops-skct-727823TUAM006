# Bala Vignesh N - 727823TUAM006
import argparse
from datetime import datetime
import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_data", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    args = parser.parse_args()

    print(f"ROLL_NO=727823TUAM006, TIMESTAMP={datetime.utcnow().isoformat()}")

    test_df = pd.read_csv(args.test_data)
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    model = joblib.load(args.model_path)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    print(f"F1={f1:.4f}")
    print(f"Precision={precision:.4f}")
    print(f"Recall={recall:.4f}")
    print(f"ROC_AUC={roc_auc:.4f}")

if __name__ == "__main__":
    main()