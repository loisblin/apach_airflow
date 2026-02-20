from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime
import os

# ID du DAG
default_args = {
    'owner': 'lois',
    'depends_on_past': False,
    'start_date': datetime(2025, 2, 5)
}

with DAG(
    dag_id='ml_pipeline',
    default_args=default_args,
    schedule=None,  # manuel pour l'instant
    catchup=False
) as dag:

    # 1️⃣ Préparer les données
    #prepare = BashOperator(
    #    task_id='prepare_data',
    #    bash_command = """
    #    python3 /opt/airflow/scripts/prepare_data.py -c/opt/airflow/config/json_config/titanic.json
    #    """

    #)

    # 2️⃣ Entraîner le modèle
    train = BashOperator(
        task_id='train_model',
        bash_command=(
            "python3 /opt/airflow/scripts/train_model.py "
            "-c/opt/airflow/config/json_config/titanic.json"
        )
    )

    # 3️⃣ Évaluer le modèle
    evaluate = BashOperator(
        task_id='evaluate_model',
        bash_command=(
            "python3 /opt/airflow/scripts/evaluate_model.py "
            "-c/opt/airflow/config/json_config/titanic.json"
        )
    )

    # Dépendances
    train >> evaluate
