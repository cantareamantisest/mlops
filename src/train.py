"""
Script de treinamento com MLflow para classificação Iris.

Este script carrega o dataset Iris processado, treina um RandomForestClassifier,
loga parâmetros, métricas e artefatos no MLflow, e salva o modelo
localmente para versionamento com DVC.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


def load_params(params_path="params.yaml"):
    """Carrega parâmetros do arquivo YAML."""
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
    return params


def load_data(data_path):
    """Carrega dados processados."""
    df = pd.read_csv(data_path)
    X = df.drop("target", axis=1).values
    y = df["target"].values
    return X, y


def train_model(X_train, y_train, n_estimators, max_depth, random_state=42):
    """Treina o modelo RandomForestClassifier."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Avalia o modelo e retorna as métricas."""
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
        "f1": f1_score(y_test, y_pred, average="weighted"),
    }
    return metrics, y_pred


def plot_confusion_matrix(cm, class_names, save_path):
    """Gera e salva a matriz de confusão como imagem."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Matriz de Confusão")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def get_model_signature(model, X_sample):
    """Obtém a assinatura do modelo (input/output schema)."""
    from mlflow.models.signature import infer_signature

    prediction = model.predict(X_sample[:1])
    signature = infer_signature(X_sample[:1], prediction)
    return signature


def setup_mlflow(experiment_name):
    """Configura o experimento MLflow."""
    mlflow.set_experiment(experiment_name)
    return experiment_name


def parse_args():
    """Parseia os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Treinar modelo RandomForest no dataset Iris"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/processed/iris_processed.csv",
        help="Caminho para dados processados",
    )
    parser.add_argument(
        "--model_output",
        type=str,
        default="models/model.pkl",
        help="Caminho para salvar o modelo",
    )
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=None,
        help="Número de árvores na floresta",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=None,
        help="Profundidade máxima das árvores",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=None,
        help="Proporção do conjunto de teste",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=None,
        help="Seed para reprodutibilidade",
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="DSA MLOps",
        help="Nome do experimento MLflow",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="DSAClassifier",
        help="Nome do modelo no Model Registry",
    )
    parser.add_argument(
        "--params_file",
        type=str,
        default="params.yaml",
        help="Arquivo de parâmetros YAML",
    )
    return parser.parse_args()


def main():
    """Função principal de treinamento."""
    args = parse_args()

    print("=" * 60)
    print("TREINAMENTO DE MODELO - DSA MLOPS")
    print("=" * 60)

    # Carregar parâmetros do YAML
    print(f"\n[1/7] Carregando parâmetros de {args.params_file}...")
    params = load_params(args.params_file)

    # Usar parâmetros do YAML ou da linha de comando
    n_estimators = args.n_estimators or params.get("model", {}).get("n_estimators", 100)
    max_depth = args.max_depth or params.get("model", {}).get("max_depth", 10)
    test_size = args.test_size or params.get("data", {}).get("test_size", 0.2)
    random_state = args.random_state or params.get("data", {}).get("random_state", 42)

    print(f"    n_estimators: {n_estimators}")
    print(f"    max_depth: {max_depth}")
    print(f"    test_size: {test_size}")
    print(f"    random_state: {random_state}")

    # Carregar dados
    print(f"\n[2/7] Carregando dados de {args.data_path}...")
    X, y = load_data(args.data_path)
    print(f"    Amostras: {X.shape[0]}, Features: {X.shape[1]}")

    # Dividir em treino/teste
    print("\n[3/7] Dividindo dados (treino/teste)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"    Treino: {X_train.shape[0]} amostras")
    print(f"    Teste: {X_test.shape[0]} amostras")

    # Configurar MLflow
    print(f"\n[4/7] Configurando MLflow (experimento: '{args.experiment_name}')...")
    setup_mlflow(args.experiment_name)

    # Treinar modelo
    print(f"\n[5/7] Treinando RandomForest...")
    model = train_model(
        X_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )

    # Avaliar modelo
    print("\n[6/7] Avaliando modelo...")
    metrics, y_pred = evaluate_model(model, X_test, y_test)
    print(f"    Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall:    {metrics['recall']:.4f}")
    print(f"    F1-Score:  {metrics['f1']:.4f}")

    # Logar no MLflow
    print("\n[7/7] Logando artefatos no MLflow...")

    with mlflow.start_run():
        # Logar parâmetros
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)

        # Logar métricas
        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("precision", metrics["precision"])
        mlflow.log_metric("recall", metrics["recall"])
        mlflow.log_metric("f1", metrics["f1"])

        # Obter assinatura do modelo
        signature = get_model_signature(model, X_test)

        # Logar modelo com assinatura
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            registered_model_name=args.model_name,
        )

        # Gerar e salvar matriz de confusão
        cm = confusion_matrix(y_test, y_pred)
        artifacts_dir = Path("artifacts")
        artifacts_dir.mkdir(exist_ok=True)
        cm_path = artifacts_dir / "confusion_matrix.png"
        target_names = ["setosa", "versicolor", "virginica"]
        plot_confusion_matrix(cm, target_names, cm_path)
        mlflow.log_artifact(str(cm_path), artifact_path="confusion_matrix")
        print(f"    Matriz de confusão salva em: {cm_path}")

        # Salvar métricas como JSON
        metrics_path = artifacts_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        mlflow.log_artifact(str(metrics_path), artifact_path="metrics")

        run_id = mlflow.active_run().info.run_id
        print(f"    Run ID: {run_id}")

    # Salvar modelo localmente para DVC
    print(f"\n[8/8] Salvando modelo localmente ({args.model_output})...")
    models_dir = Path(args.model_output).parent
    models_dir.mkdir(exist_ok=True)

    with open(args.model_output, "wb") as f:
        pickle.dump(model, f)
    print(f"    Modelo salvo em: {args.model_output}")

    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    print(f"\nPróximos passos:")
    print(f"  1. Adicione o modelo ao DVC: dvc add {args.model_output}")
    print(f"  2. Commit das mudanças: git add {args.model_output}.dvc .gitignore")
    print(f"  3. Visualize o experimento: mlflow ui")

    return model, metrics


if __name__ == "__main__":
    main()
