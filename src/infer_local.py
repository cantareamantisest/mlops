"""
Script de inferência local usando MLflow pyfunc.

Este script demonstra como carregar e usar o modelo registrado
no MLflow para fazer predições sem necessidade de servidor HTTP.
"""

import json
import argparse
from typing import List, Dict, Any

import mlflow
import pandas as pd


def load_model_from_registry(model_name: str, version: str = "latest"):
    """
    Carrega modelo do Model Registry do MLflow.

    Args:
        model_name: Nome do modelo no registry.
        version: Versão do modelo ou "latest".

    Returns:
        Modelo carregado.
    """
    if version == "latest":
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        model_versions = client.search_model_versions(f"name='{model_name}'")
        if not model_versions:
            raise ValueError(f"Nenhum modelo encontrado: {model_name}")
        latest = max(model_versions, key=lambda x: int(x.version))
        version = latest.version
        print(f"Usando versão: {version}")

    model_uri = f"models:/{model_name}/{version}"
    print(f"Carregando modelo de: {model_uri}")

    model = mlflow.pyfunc.load_model(model_uri)
    return model


def load_model_local(model_path: str):
    """
    Carrega modelo de arquivo local.

    Args:
        model_path: Caminho para o arquivo do modelo.

    Returns:
        Modelo carregado.
    """
    import pickle
    with open(model_path, "rb") as f:
        model_data = pickle.load(f)

    if isinstance(model_data, dict):
        return model_data["model"]
    return model_data


def predict(
    model,
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
) -> Dict[str, Any]:
    """
    Faz predição para uma amostra.

    Args:
        model: Modelo carregado.
        sepal_length: Comprimento da sépala.
        sepal_width: Largura da sépala.
        petal_length: Comprimento da pétala.
        petal_width: Largura da pétala.

    Returns:
        Dicionário com predição.
    """
    # Criar DataFrame no formato esperado
    data = pd.DataFrame({
        "sepal length (cm)": [sepal_length],
        "sepal width (cm)": [sepal_width],
        "petal length (cm)": [petal_length],
        "petal width (cm)": [petal_width],
    })

    # Fazer predição
    prediction = model.predict(data)

    # Mapear classe para nome
    class_names = {0: "setosa", 1: "versicolor", 2: "virginica"}

    # Converter predição para inteiro
    if hasattr(prediction, "__len__") and len(prediction) > 0:
        pred_class = int(prediction[0])
    elif hasattr(prediction, "item"):
        pred_class = int(prediction.item())
    else:
        pred_class = int(prediction)

    return {
        "input": {
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width,
        },
        "prediction": {
            "class": pred_class,
            "species": class_names.get(pred_class, "unknown"),
        },
    }


def predict_batch(model, samples: List[Dict[str, float]]) -> Dict[str, Any]:
    """
    Faz predição para múltiplas amostras.

    Args:
        model: Modelo carregado.
        samples: Lista de amostras.

    Returns:
        Lista de predições.
    """
    data = pd.DataFrame({
        "sepal length (cm)": [s["sepal_length"] for s in samples],
        "sepal width (cm)": [s["sepal_width"] for s in samples],
        "petal length (cm)": [s["petal_length"] for s in samples],
        "petal width (cm)": [s["petal_width"] for s in samples],
    })

    predictions = model.predict(data)
    class_names = {0: "setosa", 1: "versicolor", 2: "virginica"}

    results = []
    for i, pred in enumerate(predictions):
        results.append({
            "input": samples[i],
            "prediction": {
                "class": int(pred),
                "species": class_names.get(int(pred), "unknown"),
            },
        })

    return {"predictions": results}


def parse_args():
    """Parseia argumentos."""
    parser = argparse.ArgumentParser(description="Inferência local com MLflow")
    parser.add_argument(
        "--model-source",
        type=str,
        choices=["registry", "local"],
        default="local",
        help="Fonte do modelo",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="DSAClassifier",
        help="Nome do modelo no registry",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="latest",
        help="Versão do modelo",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/model.pkl",
        help="Caminho do modelo local",
    )
    parser.add_argument(
        "--sepal-length",
        type=float,
        default=5.1,
        help="Comprimento da sépala",
    )
    parser.add_argument(
        "--sepal-width",
        type=float,
        default=3.5,
        help="Largura da sépala",
    )
    parser.add_argument(
        "--petal-length",
        type=float,
        default=1.4,
        help="Comprimento da pétala",
    )
    parser.add_argument(
        "--petal-width",
        type=float,
        default=0.2,
        help="Largura da pétala",
    )
    parser.add_argument(
        "--batch-file",
        type=str,
        default=None,
        help="Arquivo JSON com amostras",
    )
    return parser.parse_args()


def main():
    """Função principal."""
    args = parse_args()

    print("=" * 60)
    print("INFERÊNCIA LOCAL - MODELO IRIS")
    print("=" * 60)

    # Carregar modelo
    print(f"\n[1/3] Carregando modelo ({args.model_source})...")
    if args.model_source == "registry":
        model = load_model_from_registry(args.model_name, args.model_version)
    else:
        model = load_model_local(args.model_path)
    print("    Modelo carregado com sucesso")

    # Predição
    if args.batch_file:
        print(f"\n[2/3] Carregando amostras de {args.batch_file}...")
        with open(args.batch_file, "r") as f:
            samples = json.load(f)
        print(f"    {len(samples)} amostras carregadas")

        print("\n[3/3] Fazendo predições...")
        result = predict_batch(model, samples)
    else:
        print(f"\n[2/3] Preparando amostra...")
        print(f"    sepal_length: {args.sepal_length}")
        print(f"    sepal_width:  {args.sepal_width}")
        print(f"    petal_length: {args.petal_length}")
        print(f"    petal_width:  {args.petal_width}")

        print("\n[3/3] Fazendo predição...")
        result = predict(
            model,
            args.sepal_length,
            args.sepal_width,
            args.petal_length,
            args.petal_width,
        )

    # Resultado
    print("\n" + "=" * 60)
    print("RESULTADO")
    print("=" * 60)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
