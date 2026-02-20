import argparse
import os
import subprocess
import pandas as pd
from sklearn.model_selection import train_test_split
import glob
import shutil
import json
def prepare_data(config_path: str):
    with open(config_path) as f:
        config = json.load(f)
    #print("Config loaded:", config)
    folder_path = f"data/{config['pipeline_id']}"
    print("jusqu'ici tout vas bien ...")
    # Crée le dossier et tous ses parents si nécessaire
    os.makedirs(folder_path, exist_ok=True)
    # Commande pour Kaggle
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d", config["dataset"]["name"],
        "-p", f"{folder_path}",
        "--unzip"
    ]

    print(f"Téléchargement du dataset : {config['dataset']['name']}")
    subprocess.run(command, check=True)
    print(f"Dataset téléchargé et dézippé dans data/{folder_path}")
    
    files = glob.glob(os.path.join(folder_path, "*.csv"))

    if len(files) != 1: 
        raise ValueError(f"Expected 1 CSV file, found {len(files)}")

    csv_path = files[0]
    shutil.move(csv_path, f"{folder_path}/raw.csv")
    # Charger le dataset complet
    data = pd.read_csv(f"{folder_path}/raw.csv")

    # Split train/test 80/20
    train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)
    train_data.to_csv(f"{folder_path}/train.csv", index=False)
    test_data.to_csv(f"{folder_path}/test.csv", index=False)
    print('okkkk')
    #train_data.to_csv(f"data/train/{dataset_name}_train.csv", index=False)
    #test_data.to_csv(f"data/test/{dataset_name}_test.csv", index=False)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Téléchargement dataset Kaggle")
    parser.add_argument(
        "--config","-c",
        type=str,
        required=True,
        help="json config"
    )

    args = parser.parse_args()

    prepare_data(args.config)