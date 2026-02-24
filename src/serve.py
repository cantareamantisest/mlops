"""
Script para servir o modelo registrado no MLflow via API REST.

Este script inicia um servidor local que expõe o modelo como uma API REST,
permitindo inferência em tempo real.
"""

import argparse
import os
import sys

import mlflow


def get_latest_model_version(model_name: str) -> str:
    """
    Obtém a versão mais recente do modelo no Model Registry.

    Args:
        model_name: Nome do modelo no registry.

    Returns:
        Versão mais recente como string.
    """
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    model_versions = client.search_model_versions(f"name='{model_name}'")

    if not model_versions:
        raise ValueError(f"Nenhum modelo encontrado com nome '{model_name}'")

    # Ordenar por versão e retornar a mais recente
    latest_version = max(model_versions, key=lambda x: int(x.version))
    return latest_version.version


def serve_model(
    model_uri: str,
    host: str = "127.0.0.1",
    port: int = 5001,
    workers: int = 1,
):
    """
    Serve o modelo via API REST usando MLflow.

    Args:
        model_uri: URI do modelo (ex: models:/DSAClassifier/1 ou runs:/...)
        host: Host para o servidor.
        port: Porta para o servidor.
        workers: Número de workers.
    """
    print("=" * 60)
    print("SERVING DE MODELO - MLFLOW")
    print("=" * 60)
    print(f"\n    Modelo: {model_uri}")
    print(f"    Host: {host}")
    print(f"    Porta: {port}")
    print(f"    Workers: {workers}")
    print("\n" + "=" * 60)
    print("ENDPOINTS DISPONÍVEIS:")
    print("=" * 60)
    print(f"    Health:  http://{host}:{port}/health")
    print(f"    Invocar: http://{host}:{port}/invocations")
    print(f"    Metrics: http://{host}:{port}/metrics")
    print("=" * 60)
    print("\nIniciando servidor... (Ctrl+C para parar)\n")

    # MLflow serve usa gunicorn por baixo dos panos
    mlflow.pyfunc.serve(
        model_uri=model_uri,
        host=host,
        port=port,
        workers=workers,
    )


def parse_args():
    """Parseia os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Servir modelo MLflow via API REST"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="DSAClassifier",
        help="Nome do modelo no Model Registry",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default=None,
        help="Versão do modelo (default: latest)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host do servidor",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5001,
        help="Porta do servidor",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Número de workers",
    )
    parser.add_argument(
        "--use-latest",
        action="store_true",
        help="Usar sempre a versão mais recente",
    )
    return parser.parse_args()


def main():
    """Função principal."""
    args = parse_args()

    # Determinar URI do modelo
    if args.use_latest or args.model_version is None:
        try:
            version = get_latest_model_version(args.model_name)
            model_uri = f"models:/{args.model_name}/{version}"
            print(f"\nUsando versão mais recente: {version}")
        except Exception as e:
            print(f"Erro ao buscar versão mais recente: {e}")
            print("Tentando usar 'latest'...")
            model_uri = f"models:/{args.model_name}/latest"
    else:
        model_uri = f"models:/{args.model_name}/{args.model_version}"

    # Iniciar servidor
    serve_model(
        model_uri=model_uri,
        host=args.host,
        port=args.port,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
