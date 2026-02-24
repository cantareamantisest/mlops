"""
Pré-processamento do dataset Iris.

Este script carrega o dataset Iris, realiza pré-processamento básico
e salva os dados processados para uso no treinamento.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris


def load_iris_data():
    """Carrega o dataset Iris."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names


def preprocess_data(X, y, feature_names, target_names):
    """Realiza pré-processamento básico dos dados."""
    # Criar DataFrame com features
    df_features = pd.DataFrame(X, columns=feature_names)

    # Adicionar target
    df_features["target"] = y

    # Estatísticas básicas
    stats = df_features.describe()

    return df_features, stats


def save_data(df, stats, output_dir, feature_names, target_names):
    """Salva os dados processados e metadados."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Salvar dados processados
    data_path = output_path / "iris_processed.csv"
    df.to_csv(data_path, index=False)

    # Salvar metadados
    metadata = {
        "feature_names": list(feature_names),
        "target_names": list(target_names),
        "n_samples": len(df),
        "n_features": len(feature_names),
        "n_classes": len(target_names),
        "statistics": stats.to_dict(),
    }
    metadata_path = output_path / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return data_path, metadata_path


def parse_args():
    """Parseia os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Pré-processar dataset Iris"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/processed",
        help="Diretório de saída para dados processados",
    )
    return parser.parse_args()


def main():
    """Função principal de pré-processamento."""
    args = parse_args()

    print("=" * 60)
    print("PRÉ-PROCESSAMENTO - DATASET IRIS")
    print("=" * 60)

    # Carregar dados
    print("\n[1/3] Carregando dataset Iris...")
    X, y, feature_names, target_names = load_iris_data()
    print(f"    Amostras: {X.shape[0]}")
    print(f"    Features: {X.shape[1]}")
    print(f"    Classes: {list(target_names)}")

    # Pré-processar
    print("\n[2/3] Pré-processando dados...")
    df, stats = preprocess_data(X, y, feature_names, target_names)

    # Salvar dados
    print(f"\n[3/3] Salvando dados em {args.output_dir}...")
    data_path, metadata_path = save_data(
        df, stats, args.output_dir, feature_names, target_names
    )
    print(f"    Dados salvos em: {data_path}")
    print(f"    Metadados salvos em: {metadata_path}")

    print("\n" + "=" * 60)
    print("PRÉ-PROCESSAMENTO CONCLUÍDO!")
    print("=" * 60)

    return df, stats


if __name__ == "__main__":
    main()
