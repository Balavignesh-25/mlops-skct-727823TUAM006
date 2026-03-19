# Bala Vignesh N - 727823TUAM006
import argparse
from datetime import datetime
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--output_model", type=str, required=True)
    args = parser.parse_args()

    print(f"ROLL_NO=727823TUAM006, TIMESTAMP={datetime.utcnow().isoformat()}")

    train_df = pd.read_csv(args.train_data)
    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]

    model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    joblib.dump(model, args.output_model)

if __name__ == "__main__":
    main()