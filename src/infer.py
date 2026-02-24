"""
Script de inferência que chama a API REST do modelo servido.

Este script envia requisições para o modelo servido via MLflow
e retorna as predições.
"""

import argparse
import json
from typing import Any, Dict, List, Union

import requests


def invoke_model(
    data: Union[List[List[float]], Dict[str, Any]],
    host: str = "127.0.0.1",
    port: int = 5001,
    endpoint: str = "/invocations",
) -> Dict[str, Any]:
    """
    Invoca o modelo via API REST.

    Args:
        data: Dados de entrada no formato adequado.
        host: Host do servidor.
        port: Porta do servidor.
        endpoint: Endpoint da API.

    Returns:
        Resposta da API com predições.
    """
    url = f"http://{host}:{port}{endpoint}"

    headers = {"Content-Type": "application/json"}

    try:
        response = requests.post(url, json=data, headers=headers, timeout=30)
        response.raise_for_status()
        return response.json()

    except requests.exceptions.ConnectionError:
        return {"error": f"Não foi possível conectar ao servidor em {url}"}
    except requests.exceptions.Timeout:
        return {"error": "Timeout ao conectar ao servidor"}
    except requests.exceptions.HTTPError as e:
        return {"error": f"Erro HTTP: {e}", "status_code": e.response.status_code}
    except Exception as e:
        return {"error": f"Erro inesperado: {str(e)}"}


def check_health(host: str = "127.0.0.1", port: int = 5001) -> bool:
    """
    Verifica saúde do servidor.

    Args:
        host: Host do servidor.
        port: Porta do servidor.

    Returns:
        True se servidor está saudável.
    """
    url = f"http://{host}:{port}/health"

    try:
        response = requests.get(url, timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def predict_iris(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
    host: str = "127.0.0.1",
    port: int = 5001,
) -> Dict[str, Any]:
    """
    Faz predição para uma amostra Iris.

    Args:
        sepal_length: Comprimento da sépala em cm.
        sepal_width: Largura da sépala em cm.
        petal_length: Comprimento da pétala em cm.
        petal_width: Largura da pétala em cm.
        host: Host do servidor.
        port: Porta do servidor.

    Returns:
        Resultado da predição.
    """
    # Formato esperado pelo MLflow: lista de listas ou dict com columns/index
    data = {
        "columns": ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
        "index": [0],
        "data": [[sepal_length, sepal_width, petal_length, petal_width]],
    }

    result = invoke_model(data, host, port)
    return result


def predict_batch(
    samples: List[Dict[str, float]],
    host: str = "127.0.0.1",
    port: int = 5001,
) -> Dict[str, Any]:
    """
    Faz predição para múltiplas amostras.

    Args:
        samples: Lista de dicionários com features.
        host: Host do servidor.
        port: Porta do servidor.

    Returns:
        Resultado das predições.
    """
    columns = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    data = {
        "columns": columns,
        "index": list(range(len(samples))),
        "data": [
            [s["sepal_length"], s["sepal_width"], s["petal_length"], s["petal_width"]]
            for s in samples
        ],
    }

    result = invoke_model(data, host, port)
    return result


def parse_args():
    """Parseia os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Inferência via API REST do modelo MLflow"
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
        "--sepal-length",
        type=float,
        default=5.1,
        help="Comprimento da sépala (cm)",
    )
    parser.add_argument(
        "--sepal-width",
        type=float,
        default=3.5,
        help="Largura da sépala (cm)",
    )
    parser.add_argument(
        "--petal-length",
        type=float,
        default=1.4,
        help="Comprimento da pétala (cm)",
    )
    parser.add_argument(
        "--petal-width",
        type=float,
        default=0.2,
        help="Largura da pétala (cm)",
    )
    parser.add_argument(
        "--check-health",
        action="store_true",
        help="Apenas verificar saúde do servidor",
    )
    parser.add_argument(
        "--batch-file",
        type=str,
        default=None,
        help="Arquivo JSON com múltiplas amostras para predição",
    )
    return parser.parse_args()


def main():
    """Função principal."""
    args = parse_args()

    print("=" * 60)
    print("INFERÊNCIA - MODELO IRIS")
    print("=" * 60)

    # Verificar saúde do servidor
    print(f"\n[1/3] Verificando saúde do servidor em {args.host}:{args.port}...")
    if check_health(args.host, args.port):
        print("    [OK] Servidor está saudável")
    else:
        print("    [ERRO] Servidor não está respondendo")
        print(f"    Dica: Inicie o servidor com: python src/serve.py")
        return

    # Predição única ou batch
    if args.batch_file:
        print(f"\n[2/3] Carregando amostras de {args.batch_file}...")
        with open(args.batch_file, "r") as f:
            samples = json.load(f)
        print(f"    {len(samples)} amostras carregadas")

        print("\n[3/3] Fazendo predições em batch...")
        result = predict_batch(samples, args.host, args.port)
    else:
        print(f"\n[2/3] Preparando amostra para predição...")
        print(f"    sepal_length: {args.sepal_length} cm")
        print(f"    sepal_width:  {args.sepal_width} cm")
        print(f"    petal_length: {args.petal_length} cm")
        print(f"    petal_width:  {args.petal_width} cm")

        print("\n[3/3] Fazendo predição...")
        result = predict_iris(
            args.sepal_length,
            args.sepal_width,
            args.petal_length,
            args.petal_width,
            args.host,
            args.port,
        )

    # Exibir resultado
    print("\n" + "=" * 60)
    print("RESULTADO")
    print("=" * 60)
    print(json.dumps(result, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    main()
