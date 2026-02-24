"""
Validação de dados usando Pandera.

Este script valida o dataset Iris usando schemas do Pandera para:
1. Validar que não há valores nulos
2. Verificar tipos de dados das colunas
3. Validar ranges dos features
4. Gerar relatório de validação
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pandera as pa
from pandera.typing import Series
from pandera import DataFrameModel, Field


# =============================================================================
# Schema do Dataset Iris
# =============================================================================


class IrisSchema(DataFrameModel):
    """Schema para validação do dataset Iris."""

    # Features numéricas com validação de tipo e range
    sepal_length_cm: Series[float] = Field(
        ge=4.0,  # mínimo biológico plausível
        le=8.0,  # máximo biológico plausível
        description="Comprimento da sépala em cm",
        coerce=True,
        alias="sepal length (cm)",
    )

    sepal_width_cm: Series[float] = Field(
        ge=2.0,  # mínimo biológico plausível
        le=4.5,  # máximo biológico plausível
        description="Largura da sépala em cm",
        coerce=True,
        alias="sepal width (cm)",
    )

    petal_length_cm: Series[float] = Field(
        ge=1.0,  # mínimo biológico plausível
        le=7.0,  # máximo biológico plausível
        description="Comprimento da pétala em cm",
        coerce=True,
        alias="petal length (cm)",
    )

    petal_width_cm: Series[float] = Field(
        ge=0.1,  # mínimo biológico plausível
        le=2.5,  # máximo biológico plausível
        description="Largura da pétala em cm",
        coerce=True,
        alias="petal width (cm)",
    )

    # Target com validação de valores únicos
    target: Series[int] = Field(
        isin=[0, 1, 2],  # 3 classes: setosa=0, versicolor=1, virginica=2
        description="Classe da flor (0=setosa, 1=versicolor, 2=virginica)",
        coerce=True,
    )

    class Config:
        """Configurações do schema."""

        strict = True  # Não permitir colunas extras
        coerce = True  # Tentar converter tipos


# =============================================================================
# Funções de Validação
# =============================================================================


def validate_no_nulls(df: pd.DataFrame) -> dict:
    """
    Valida que não há valores nulos no DataFrame.

    Args:
        df: DataFrame para validação.

    Returns:
        Dicionário com resultado da validação.
    """
    null_counts = df.isnull().sum()
    total_nulls = null_counts.sum()

    result = {
        "check": "no_nulls",
        "passed": total_nulls == 0,
        "total_nulls": int(total_nulls),
        "nulls_per_column": null_counts.to_dict(),
    }

    if total_nulls > 0:
        result["error"] = f"Encontrados {total_nulls} valores nulos"

    return result


def validate_dtypes(df: pd.DataFrame) -> dict:
    """
    Valida os tipos de dados das colunas.

    Args:
        df: DataFrame para validação.

    Returns:
        Dicionário com resultado da validação.
    """
    expected_dtypes = {
        "sepal length (cm)": "float64",
        "sepal width (cm)": "float64",
        "petal length (cm)": "float64",
        "petal width (cm)": "float64",
        "target": "int64",
    }

    actual_dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    result = {
        "check": "data_types",
        "expected": expected_dtypes,
        "actual": actual_dtypes,
    }

    # Verificar correspondência (considerando float32/float64 como compatíveis)
    mismatches = []
    for col, expected in expected_dtypes.items():
        if col not in actual_dtypes:
            mismatches.append(f"Coluna '{col}' não encontrada")
        else:
            actual = actual_dtypes[col]
            # Aceitar float32 ou float64 para features
            if "float" in expected and "float" not in actual:
                mismatches.append(f"Coluna '{col}': esperado {expected}, encontrado {actual}")
            elif expected == "int64" and "int" not in actual:
                mismatches.append(f"Coluna '{col}': esperado {expected}, encontrado {actual}")

    result["passed"] = len(mismatches) == 0
    result["mismatches"] = mismatches

    if mismatches:
        result["error"] = "; ".join(mismatches)

    return result


def validate_ranges(df: pd.DataFrame) -> dict:
    """
    Valida os ranges dos features numéricos.

    Args:
        df: DataFrame para validação.

    Returns:
        Dicionário com resultado da validação.
    """
    ranges = {
        "sepal length (cm)": {"min": 4.0, "max": 8.0},
        "sepal width (cm)": {"min": 2.0, "max": 4.5},
        "petal length (cm)": {"min": 1.0, "max": 7.0},
        "petal width (cm)": {"min": 0.1, "max": 2.5},
        "target": {"min": 0, "max": 2},
    }

    result = {
        "check": "value_ranges",
        "passed": True,
        "violations": [],
    }

    for col, expected_range in ranges.items():
        if col not in df.columns:
            result["passed"] = False
            result["violations"].append(f"Coluna '{col}' não encontrada")
            continue

        actual_min = float(df[col].min())
        actual_max = float(df[col].max())

        if actual_min < expected_range["min"]:
            result["passed"] = False
            result["violations"].append(
                f"{col}: mínimo {actual_min} abaixo do esperado {expected_range['min']}"
            )

        if actual_max > expected_range["max"]:
            result["passed"] = False
            result["violations"].append(
                f"{col}: máximo {actual_max} acima do esperado {expected_range['max']}"
            )

    return result


def validate_with_pandera(df: pd.DataFrame) -> dict:
    """
    Valida o DataFrame usando o schema do Pandera.

    Args:
        df: DataFrame para validação.

    Returns:
        Dicionário com resultado da validação.
    """
    result = {
        "check": "pandera_schema",
        "passed": False,
        "errors": [],
    }

    try:
        # Validar com o schema
        validated_df = IrisSchema.validate(df, lazy=True)
        result["passed"] = True
        result["message"] = "Schema validado com sucesso"
        return result

    except pa.errors.SchemaErrors as e:
        # Extrair detalhes dos erros
        error_data = e.failure_cases
        result["errors"] = error_data.to_dict(orient="records") if error_data is not None else []
        result["error_count"] = len(result["errors"])
        result["message"] = f"Schema validation failed with {result.get('error_count', 0)} errors"
        return result

    except Exception as e:
        result["errors"].append(str(e))
        result["message"] = f"Erro inesperado: {str(e)}"
        return result


def generate_validation_report(df: pd.DataFrame) -> dict:
    """
    Gera relatório completo de validação.

    Args:
        df: DataFrame para validação.

    Returns:
        Relatório completo de validação.
    """
    report = {
        "dataset_info": {
            "n_rows": len(df),
            "n_columns": len(df.columns),
            "columns": list(df.columns),
        },
        "validations": {},
        "summary": {
            "passed": 0,
            "failed": 0,
            "total": 0,
        },
    }

    # Executar todas as validações
    validations = [
        ("no_nulls", validate_no_nulls(df)),
        ("data_types", validate_dtypes(df)),
        ("value_ranges", validate_ranges(df)),
        ("pandera_schema", validate_with_pandera(df)),
    ]

    for name, result in validations:
        report["validations"][name] = result
        report["summary"]["total"] += 1

        if result.get("passed", False):
            report["summary"]["passed"] += 1
        else:
            report["summary"]["failed"] += 1

    report["summary"]["all_passed"] = report["summary"]["failed"] == 0

    return report


# =============================================================================
# Função Principal
# =============================================================================


def parse_args():
    """Parseia os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(
        description="Validar dataset Iris com Pandera"
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default="data/processed/iris_processed.csv",
        help="Caminho para o arquivo de dados processados",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="reports/validation_report.json",
        help="Caminho para salvar o relatório de validação",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Falhar com erro se validação não passar",
    )
    return parser.parse_args()


def main():
    """Função principal de validação."""
    args = parse_args()

    print("=" * 60)
    print("VALIDAÇÃO DE DADOS - PANDERA")
    print("=" * 60)

    # Carregar dados
    print(f"\n[1/5] Carregando dados de {args.input_path}...")
    try:
        df = pd.read_csv(args.input_path)
        print(f"    Linhas: {len(df)}, Colunas: {len(df.columns)}")
    except FileNotFoundError:
        print(f"    ERRO: Arquivo não encontrado: {args.input_path}")
        sys.exit(1)

    # Validar nulls
    print("\n[2/5] Validando valores nulos...")
    null_result = validate_no_nulls(df)
    status = "PASSOU" if null_result["passed"] else "FALHOU"
    print(f"    [{status}]: {null_result['total_nulls']} valores nulos")

    # Validar tipos
    print("\n[3/5] Validando tipos de dados...")
    dtype_result = validate_dtypes(df)
    status = "PASSOU" if dtype_result["passed"] else "FALHOU"
    print(f"    [{status}]")
    if not dtype_result["passed"]:
        for mismatch in dtype_result.get("mismatches", []):
            print(f"      - {mismatch}")

    # Validar ranges
    print("\n[4/5] Validando ranges dos features...")
    range_result = validate_ranges(df)
    status = "PASSOU" if range_result["passed"] else "FALHOU"
    print(f"    [{status}]")
    if not range_result["passed"]:
        for violation in range_result.get("violations", []):
            print(f"      - {violation}")

    # Validar schema Pandera
    print("\n[5/5] Validando schema Pandera...")
    pandera_result = validate_with_pandera(df)
    status = "PASSOU" if pandera_result["passed"] else "FALHOU"
    print(f"    [{status}]: {pandera_result.get('message', '')}")

    # Gerar relatório
    print("\n[6/6] Gerando relatório de validação...")
    report = generate_validation_report(df)

    # Salvar relatório
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"    Relatório salvo em: {output_path}")

    # Resumo
    print("\n" + "=" * 60)
    print("RESUMO DA VALIDAÇÃO")
    print("=" * 60)
    print(f"    Total de checks: {report['summary']['total']}")
    print(f"    Passaram: {report['summary']['passed']}")
    print(f"    Falharam: {report['summary']['failed']}")

    if report["summary"]["all_passed"]:
        print("\n    [PASSOU] TODAS AS VALIDACOES PASSARAM!")
        exit_code = 0
    else:
        print("\n    [FALHOU] ALGUMAS VALIDACOES FALHARAM")
        exit_code = 1 if args.strict else 0

    print("=" * 60)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
