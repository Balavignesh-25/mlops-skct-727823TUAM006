# Bala Vignesh N - 727823TUAM006
import argparse
from datetime import datetime
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_train_data", type=str, required=True)
    parser.add_argument("--output_test_data", type=str, required=True)
    args = parser.parse_args()

    print(f"ROLL_NO=727823TUAM006, TIMESTAMP={datetime.utcnow().isoformat()}")

    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_df.to_csv(args.output_train_data, index=False)
    test_df.to_csv(args.output_test_data, index=False)

if __name__ == "__main__":
    main()