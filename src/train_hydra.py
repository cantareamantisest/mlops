"""
Script de treinamento com MLflow para classificação Iris.

Suporta RandomForest e XGBoost com tracking completo de parâmetros,
métricas e artefatos no MLflow.

Refatorado para usar Hydra para gerenciamento de configuração.
Compatível com DVC --set-param via params.yaml.
"""

import json
import pickle
from pathlib import Path

import hydra
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import xgboost as xgb
from omegaconf import DictConfig, OmegaConf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


def load_params_yaml(params_path: str = "params.yaml"):
    """Carrega parâmetros do params.yaml do DVC."""
    from pathlib import Path
    
    yaml_path = Path(params_path)
    if yaml_path.exists():
        with open(yaml_path, "r") as f:
            import yaml as yaml_lib
            return OmegaConf.create(yaml_lib.safe_load(f))
    return None


def load_data(data_path: str):
    """Carrega dados processados."""
    df = pd.read_csv(data_path)
    X = df.drop("target", axis=1).values
    y = df["target"].values
    return X, y


def train_random_forest(X_train, y_train, cfg: DictConfig):
    """Treina modelo RandomForestClassifier."""
    model = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        random_state=cfg.get("random_state", 42),
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, cfg: DictConfig):
    """Treina modelo XGBoost Classifier."""
    model = xgb.XGBClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        learning_rate=cfg.get("learning_rate", 0.1),
        subsample=cfg.get("subsample", 0.8),
        colsample_bytree=cfg.get("colsample_bytree", 0.8),
        random_state=cfg.get("random_state", 42),
        n_jobs=-1,
        eval_metric="mlogloss",
    )
    model.fit(X_train, y_train)
    return model


def train_model(model_type: str, X_train, y_train, cfg: DictConfig):
    """Treina o modelo especificado."""
    if model_type == "random_forest":
        return train_random_forest(X_train, y_train, cfg)
    elif model_type == "xgboost":
        return train_xgboost(X_train, y_train, cfg)
    else:
        raise ValueError(f"Modelo '{model_type}' não suportado. Use 'random_forest' ou 'xgboost'.")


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


def log_model_params_mlflow(model_type: str, cfg: DictConfig):
    """Loga parâmetros do modelo no MLflow."""
    mlflow.log_param("model_type", model_type)

    if model_type == "random_forest":
        for key, value in cfg.items():
            mlflow.log_param(f"rf_{key}", value)
    elif model_type == "xgboost":
        for key, value in cfg.items():
            mlflow.log_param(f"xgb_{key}", value)


def merge_configs(hydra_cfg: DictConfig, yaml_cfg: DictConfig, use_yaml_priority: bool = False) -> DictConfig:
    """
    Mescla configuração Hydra com params.yaml do DVC.
    
    Args:
        hydra_cfg: Configuração do Hydra (inclui overrides da CLI).
        yaml_cfg: Configuração do params.yaml do DVC.
        use_yaml_priority: Se True, params.yaml tem prioridade (modo DVC).
                          Se False, Hydra CLI tem prioridade (modo experimental).
    
    Returns:
        Configuração mesclada.
    """
    if yaml_cfg is None:
        return hydra_cfg
    
    if use_yaml_priority:
        # Modo DVC: params.yaml tem prioridade
        for key in yaml_cfg:
            if key in ["model_type", "data", "random_forest", "xgboost"]:
                if key in hydra_cfg:
                    if isinstance(yaml_cfg[key], dict) and isinstance(hydra_cfg[key], DictConfig):
                        for subkey, subvalue in yaml_cfg[key].items():
                            if subkey in hydra_cfg[key]:
                                OmegaConf.update(hydra_cfg, f"{key}.{subkey}", subvalue, force_add=True)
                    else:
                        OmegaConf.update(hydra_cfg, key, yaml_cfg[key], force_add=True)
    
    return hydra_cfg


def print_config(cfg: DictConfig):
    """Imprime configuração atual."""
    print("\nConfiguração:")
    print(OmegaConf.to_yaml(cfg))


@hydra.main(version_base=None, config_path="configs", config_name="hydra_config")
def main(cfg: DictConfig):
    """
    Função principal de treinamento.

    Args:
        cfg: Configuração Hydra com parâmetros do modelo e dados.
    """
    import os
    
    # Obter diretório raiz do projeto (parent do src)
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # Carregar params.yaml do DVC para referência
    dvc_cfg = load_params_yaml(project_root / "params.yaml")
    
    # Hydra CLI tem prioridade (modo experimental)
    # params.yaml serve apenas como fallback/default
    cfg = merge_configs(cfg, dvc_cfg, use_yaml_priority=False)

    print("=" * 60)
    print("TREINAMENTO DE MODELO - DSA MLOPS (HYDRA)")
    print("=" * 60)

    # Extrair configurações
    model_type = cfg.model_type
    data_cfg = cfg.data
    model_cfg = cfg[model_type]
    paths_cfg = cfg.paths

    # Carregar parâmetros de dados
    test_size = data_cfg.test_size
    random_state = data_cfg.random_state

    print(f"\n[1/8] Carregando configuração...")
    print(f"    Tipo de modelo: {model_type}")
    print(f"    test_size: {test_size}")
    print(f"    random_state: {random_state}")
    print(f"    Config do modelo: {OmegaConf.to_yaml(model_cfg)}")

    # Carregar dados (usar caminho absoluto)
    data_path = project_root / paths_cfg.data_path
    print(f"\n[2/8] Carregando dados de {data_path}...")
    X, y = load_data(str(data_path))
    print(f"    Amostras: {X.shape[0]}, Features: {X.shape[1]}")

    # Dividir em treino/teste
    print("\n[3/8] Dividindo dados (treino/teste)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"    Treino: {X_train.shape[0]} amostras")
    print(f"    Teste: {X_test.shape[0]} amostras")

    # Configurar MLflow
    print(f"\n[4/8] Configurando MLflow (experimento: '{cfg.mlflow.experiment_name}')...")
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    # Treinar modelo
    print(f"\n[5/8] Treinando {model_type}...")
    model = train_model(model_type, X_train, y_train, model_cfg)

    # Avaliar modelo
    print("\n[6/8] Avaliando modelo...")
    metrics, y_pred = evaluate_model(model, X_test, y_test)
    print(f"    Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall:    {metrics['recall']:.4f}")
    print(f"    F1-Score:  {metrics['f1']:.4f}")

    # Logar no MLflow
    print("\n[7/8] Logando artefatos no MLflow...")

    with mlflow.start_run():
        # Logar parâmetros do modelo
        log_model_params_mlflow(model_type, model_cfg)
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
            registered_model_name=cfg.mlflow.model_name,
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
    print(f"\n[8/8] Salvando modelo localmente...")
    model_output = project_root / paths_cfg.model_output
    models_dir = model_output.parent
    models_dir.mkdir(exist_ok=True)

    # Salvar modelo e metadados
    model_data = {
        "model": model,
        "model_type": model_type,
        "params": OmegaConf.to_container(cfg, resolve=True),
    }
    with open(model_output, "wb") as f:
        pickle.dump(model_data, f)
    print(f"    Modelo salvo em: {model_output}")

    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    print(f"\nPróximos passos:")
    print(f"  1. Adicione o modelo ao DVC: dvc add {paths_cfg.model_output}")
    print(f"  2. Commit das mudanças: git add {paths_cfg.model_output}.dvc .gitignore")
    print(f"  3. Visualize o experimento: mlflow ui")

    return model, metrics


if __name__ == "__main__":
    main()
