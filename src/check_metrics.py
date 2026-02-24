"""
Script para verificar regressão de métricas entre execuções do pipeline.

Compara as métricas atuais com as da execução anterior e falha
se houver regressão significativa.
"""

import argparse
import json
import sys
from pathlib import Path


def load_metrics(path: str) -> dict:
    """Carrega métricas de um arquivo JSON."""
    with open(path, "r") as f:
        return json.load(f)


def check_regression(
    current: dict,
    baseline: dict,
    tolerance: float = 0.02,
) -> tuple[bool, list[str]]:
    """
    Verifica se houve regressão nas métricas.

    Args:
        current: Métricas atuais.
        baseline: Métricas de referência (baseline).
        tolerance: Tolerância para regressão (default 2%).

    Returns:
        Tuple (passed, messages) onde passed é True se não houve regressão.
    """
    messages = []
    passed = True

    metrics = ["accuracy", "precision", "recall", "f1"]

    for metric in metrics:
        if metric not in current or metric not in baseline:
            messages.append(f"⚠️ Métrica '{metric}' não encontrada para comparação")
            continue

        current_val = current[metric]
        baseline_val = baseline[metric]

        # Calcular diferença percentual
        if baseline_val > 0:
            diff_pct = (current_val - baseline_val) / baseline_val * 100
        else:
            diff_pct = 0

        # Verificar regressão (queda maior que tolerância)
        if diff_pct < -tolerance * 100:
            passed = False
            messages.append(
                f"[REGRESSAO] {metric} caiu de {baseline_val:.4f} para "
                f"{current_val:.4f} ({diff_pct:.2f}%)"
            )
        elif diff_pct > tolerance * 100:
            messages.append(
                f"[MELHORIA] {metric} subiu de {baseline_val:.4f} para "
                f"{current_val:.4f} ({diff_pct:.2f}%)"
            )
        else:
            messages.append(
                f"[ESTAVEL] {metric} = {current_val:.4f} "
                f"(variação: {diff_pct:+.2f}%)"
            )

    return passed, messages


def check_absolute_threshold(
    metrics: dict,
    thresholds: dict,
) -> tuple[bool, list[str]]:
    """
    Verifica se métricas atingem thresholds absolutos.

    Args:
        metrics: Métricas para verificar.
        thresholds: Thresholds mínimos.

    Returns:
        Tuple (passed, messages).
    """
    messages = []
    passed = True

    for metric, threshold in thresholds.items():
        if metric not in metrics:
            messages.append(f"⚠️ Métrica '{metric}' não encontrada")
            continue

        value = metrics[metric]
        if value >= threshold:
            messages.append(f"[OK] {metric}: {value:.4f} >= {threshold}")
        else:
            passed = False
            messages.append(f"[FALHA] {metric}: {value:.4f} < {threshold} (threshold)")

    return passed, messages


def save_baseline(metrics: dict, baseline_path: str):
    """Salva métricas como baseline para comparações futuras."""
    with open(baseline_path, "w") as f:
        json.dump(metrics, f, indent=2)


def parse_args():
    """Parseia argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Verificar regressão de métricas de ML"
    )
    parser.add_argument(
        "--current-metrics",
        type=str,
        default="reports/metrics.json",
        help="Caminho para métricas atuais",
    )
    parser.add_argument(
        "--baseline-metrics",
        type=str,
        default="reports/baseline_metrics.json",
        help="Caminho para métricas baseline",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Tolerância para regressão (default: 0.02 = 2%%)",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default="accuracy:0.8,precision:0.8,recall:0.8,f1:0.8",
        help="Thresholds absolutos (formato: metric:value,...)",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Atualizar baseline com métricas atuais",
    )
    return parser.parse_args()


def main():
    """Função principal."""
    args = parse_args()

    print("=" * 60)
    print("VERIFICAÇÃO DE REGRESSÃO DE MÉTRICAS")
    print("=" * 60)

    # Carregar métricas atuais
    print(f"\n[1/4] Carregando métricas atuais de {args.current_metrics}...")
    try:
        current = load_metrics(args.current_metrics)
        print(f"    Accuracy:  {current.get('accuracy', 'N/A')}")
        print(f"    Precision: {current.get('precision', 'N/A')}")
        print(f"    Recall:    {current.get('recall', 'N/A')}")
        print(f"    F1:        {current.get('f1', 'N/A')}")
    except FileNotFoundError:
        print(f"    ERRO: Arquivo não encontrado: {args.current_metrics}")
        sys.exit(1)

    # Parsear thresholds
    thresholds = {}
    for item in args.thresholds.split(","):
        if ":" in item:
            key, value = item.split(":")
            thresholds[key.strip()] = float(value.strip())

    # Verificar thresholds absolutos
    print(f"\n[2/4] Verificando thresholds absolutos...")
    passed_abs, messages_abs = check_absolute_threshold(current, thresholds)
    for msg in messages_abs:
        print(f"    {msg}")

    if not passed_abs:
        print("\n" + "=" * 60)
        print("[FALHA] Metricas abaixo dos thresholds absolutos")
        print("=" * 60)
        sys.exit(1)

    # Carregar baseline se existir
    print(f"\n[3/4] Carregando baseline de {args.baseline_metrics}...")
    if Path(args.baseline_metrics).exists():
        baseline = load_metrics(args.baseline_metrics)
        print(f"    Baseline encontrada")

        # Verificar regressão
        print(f"\n[4/4] Comparando com baseline (tolerância: {args.tolerance * 100}%)...")
        passed_reg, messages_reg = check_regression(
            current, baseline, args.tolerance
        )

        for msg in messages_reg:
            print(f"    {msg}")

        if not passed_reg:
            print("\n" + "=" * 60)
            print("[FALHA] Regressao de metricas detectada")
            print("=" * 60)
            sys.exit(1)
    else:
        print(f"    Baseline não encontrada, criando nova...")
        save_baseline(current, args.baseline_metrics)
        print(f"    Baseline salva em {args.baseline_metrics}")

    # Atualizar baseline se solicitado
    if args.update_baseline:
        print(f"\n[5/4] Atualizando baseline...")
        save_baseline(current, args.baseline_metrics)
        print(f"    Baseline atualizada em {args.baseline_metrics}")

    print("\n" + "=" * 60)
    print("[SUCESSO] Todas as verificacoes passaram")
    print("=" * 60)

    sys.exit(0)


if __name__ == "__main__":
    main()
