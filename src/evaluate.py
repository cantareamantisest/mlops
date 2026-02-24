"""
Avaliação do modelo treinado.

Este script carrega o modelo treinado e os dados de teste,
realiza avaliação e salva as métricas e artefatos.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def load_model(model_path):
    """Carrega o modelo treinado."""
    with open(model_path, "rb") as f:
        model_data = pickle.load(f)
    
    # Suporte para formato antigo (apenas modelo) e novo (dicionário)
    if isinstance(model_data, dict):
        model = model_data["model"]
        model_type = model_data.get("model_type", "unknown")
        print(f"    Tipo de modelo: {model_type}")
    else:
        model = model_data
        print(f"    Tipo de modelo: unknown (formato antigo)")
    
    return model


def load_test_data(data_path, test_size=0.2, random_state=42):
    """Carrega os dados e divide em teste."""
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(data_path)
    X = df.drop("target", axis=1).values
    y = df["target"].values

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_test, y_test


def evaluate_model(model, X_test, y_test):
    """Avalia o modelo e retorna métricas detalhadas."""
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted")),
        "recall": float(recall_score(y_test, y_pred, average="weighted")),
        "f1": float(f1_score(y_test, y_pred, average="weighted")),
    }

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)

    # Relatório de classificação
    report = classification_report(y_test, y_pred, output_dict=True)

    return metrics, cm, report, y_pred


def save_metrics(metrics, cm, report, output_dir):
    """Salva métricas e artefatos de avaliação."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Salvar métricas principais
    metrics_path = output_path / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Salvar matriz de confusão
    cm_path = output_path / "confusion_matrix.json"
    cm_dict = {"matrix": cm.tolist()}
    with open(cm_path, "w") as f:
        json.dump(cm_dict, f, indent=2)

    # Salvar relatório completo
    report_path = output_path / "classification_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return metrics_path, cm_path, report_path


def parse_args():
    """Parseia os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Avaliar modelo treinado"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/model.pkl",
        help="Caminho para o modelo treinado",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/processed/iris_processed.csv",
        help="Caminho para os dados processados",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="reports",
        help="Diretório de saída para métricas e artefatos",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Proporção do conjunto de teste",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Seed para reprodutibilidade",
    )
    return parser.parse_args()


def main():
    """Função principal de avaliação."""
    args = parse_args()

    print("=" * 60)
    print("AVALIAÇÃO DO MODELO")
    print("=" * 60)

    # Carregar modelo
    print(f"\n[1/4] Carregando modelo de {args.model_path}...")
    model = load_model(args.model_path)
    print(f"    Modelo carregado: {type(model).__name__}")

    # Carregar dados de teste
    print(f"\n[2/4] Carregando dados de teste de {args.data_path}...")
    X_test, y_test = load_test_data(
        args.data_path, args.test_size, args.random_state
    )
    print(f"    Amostras de teste: {X_test.shape[0]}")

    # Avaliar modelo
    print("\n[3/4] Avaliando modelo...")
    metrics, cm, report, y_pred = evaluate_model(model, X_test, y_test)

    print(f"    Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall:    {metrics['recall']:.4f}")
    print(f"    F1-Score:  {metrics['f1']:.4f}")

    # Salvar métricas
    print(f"\n[4/4] Salvando métricas em {args.output_dir}...")
    metrics_path, cm_path, report_path = save_metrics(
        metrics, cm, report, args.output_dir
    )
    print(f"    Métricas salvas em: {metrics_path}")
    print(f"    Matriz de confusão salva em: {cm_path}")
    print(f"    Relatório salvo em: {report_path}")

    print("\n" + "=" * 60)
    print("AVALIAÇÃO CONCLUÍDA!")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    main()
