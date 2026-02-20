from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import argparse
import json
import joblib 
import os
def train(config_path: str):
    with open(config_path) as f:
        config = json.load(f)
    print("Config loaded:", config)
    folder_path = f"/opt/airflow/data/{config['pipeline_id']}"
    data = pd.read_csv(f"{folder_path}/train.csv")
    X = data.drop(columns=[config['target']])
    y = data[config['target']]

    print("Paramètres du modèle :", config['model']['params'])
    print("Type :", type(config['model']['params']))

    if config['model']['name'] == "random_forest":
        model = RandomForestClassifier(**config['model']['params'])
        #Entraîner le modèle

        model.fit(X, y)
    model_dir = os.path.join("/opt/airflow/data", config["pipeline_id"])
    os.makedirs(model_dir, exist_ok=True)

    # Sauvegarder le modèle
    model_path = os.path.join(model_dir, "model.pkl")
    joblib.dump(model, model_path)

    # Évaluation sur le test set
    #y_pred = model.predict(X_test)
    #score = accuracy_score(y_test, y_pred)
    #print(f"Score du modèle : {score*100:.2f}%")

    #return score, model, (X_test, y_test)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Téléchargement dataset Kaggle")
    parser.add_argument(
        "--config","-c",
        type=str,
        required=True,
        help="json config"
    )

    args = parser.parse_args()
    train(args.config)