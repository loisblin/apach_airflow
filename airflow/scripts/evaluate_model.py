import argparse
import json
import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score


def evaluate(config_path: str):
    with open(config_path) as f:
        config = json.load(f)
    print("Config loaded:", config)
    folder_path = f"/opt/airflow/data/{config['pipeline_id']}"
    model_path = os.path.join(folder_path, "model.pkl")
    model = joblib.load(model_path)

    test_data = pd.read_csv(f"{folder_path}/test.csv")
    X_test = test_data.drop(columns=[config['target']])
    y_test = test_data[config['target']]

    y_pred = model.predict(X_test)
    score = accuracy_score(y_test, y_pred)
    print(f"Score du modèle : {score*100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Téléchargement dataset Kaggle")
    parser.add_argument(
        "--config","-c",
        type=str,
        required=True,
        help="json config"
    )

    args = parser.parse_args()
    evaluate(args.config)