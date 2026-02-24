"""
Testes para o script de treinamento (train.py).

Testa funcionalidades de treinamento com RandomForest e XGBoost,
validando métricas, shapes e features necessárias.
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Adicionar src ao path para imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from train import (
    load_data,
    train_model,
    evaluate_model,
    load_params,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_iris_data():
    """Carrega dataset Iris de exemplo."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    return X, y, iris.feature_names, iris.target_names


@pytest.fixture
def train_test_split_data(sample_iris_data):
    """Cria split treino/teste dos dados."""
    X, y, feature_names, target_names = sample_iris_data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "target_names": target_names,
    }


@pytest.fixture
def trained_random_forest_model(train_test_split_data):
    """Treina e retorna modelo RandomForest."""
    data = train_test_split_data
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(data["X_train"], data["y_train"])
    return model


@pytest.fixture
def trained_xgboost_model(train_test_split_data):
    """Treina e retorna modelo XGBoost."""
    import xgboost as xgb

    data = train_test_split_data
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric="mlogloss",
    )
    model.fit(data["X_train"], data["y_train"])
    return model


@pytest.fixture
def sample_params():
    """Retorna parâmetros de exemplo."""
    return {
        "model_type": "random_forest",
        "random_forest": {"n_estimators": 100, "max_depth": 10},
        "xgboost": {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        "data": {"test_size": 0.2, "random_state": 42},
    }


@pytest.fixture
def processed_data_path(tmp_path):
    """Cria arquivo CSV de dados processados."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    csv_path = tmp_path / "iris_processed.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


@pytest.fixture
def loaded_model(processed_data_path, tmp_path):
    """Carrega modelo treinado a partir de arquivo."""
    # Simular treinamento e salvamento
    df = pd.read_csv(processed_data_path)
    X = df.drop("target", axis=1).values
    y = df["target"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    # Salvar no formato usado pelo train.py
    model_data = {
        "model": model,
        "model_type": "random_forest",
        "params": {"random_forest": {"n_estimators": 100, "max_depth": 10}},
    }
    model_path = tmp_path / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model_data, f)

    return model_path, X_test, y_test


# =============================================================================
# Testes de Precisão do Modelo
# =============================================================================


class TestModelAccuracy:
    """Testes relacionados à acurácia do modelo."""

    def test_model_accuracy_threshold(self, trained_random_forest_model, train_test_split_data):
        """
        Verifica se a acurácia do modelo RandomForest é superior a 0.8.

        Este teste valida que o modelo treinado atinge um nível mínimo
        de performance para ser considerado aceitável.
        """
        X_test = train_test_split_data["X_test"]
        y_test = train_test_split_data["y_test"]

        y_pred = trained_random_forest_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        assert accuracy > 0.8, (
            f"Acurácia do modelo ({accuracy:.4f}) está abaixo do threshold de 0.8"
        )

    def test_xgboost_accuracy_threshold(self, trained_xgboost_model, train_test_split_data):
        """
        Verifica se a acurácia do modelo XGBoost é superior a 0.8.
        """
        X_test = train_test_split_data["X_test"]
        y_test = train_test_split_data["y_test"]

        y_pred = trained_xgboost_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        assert accuracy > 0.8, (
            f"Acurácia do XGBoost ({accuracy:.4f}) está abaixo do threshold de 0.8"
        )

    def test_model_accuracy_range(self, trained_random_forest_model, train_test_split_data):
        """
        Verifica se a acurácia está dentro do intervalo válido [0, 1].
        """
        X_test = train_test_split_data["X_test"]
        y_test = train_test_split_data["y_test"]

        y_pred = trained_random_forest_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        assert 0 <= accuracy <= 1, f"Acurácia {accuracy} fora do intervalo válido"


# =============================================================================
# Testes de Shape das Predições
# =============================================================================


class TestModelOutputShape:
    """Testes relacionados ao formato das saídas do modelo."""

    def test_model_output_shape(self, trained_random_forest_model, train_test_split_data):
        """
        Verifica se o shape das predições corresponde ao número de amostras de teste.

        O modelo deve retornar uma predição para cada amostra de entrada.
        """
        X_test = train_test_split_data["X_test"]
        y_test = train_test_split_data["y_test"]

        y_pred = trained_random_forest_model.predict(X_test)

        # Verificar shape das predições
        assert y_pred.shape == y_test.shape, (
            f"Shape das predições {y_pred.shape} não corresponde "
            f"ao shape esperado {y_test.shape}"
        )

        # Verificar dimensionalidade
        assert y_pred.ndim == 1, f"Predições devem ser 1D, mas têm {y_pred.ndim}D"

    def test_xgboost_output_shape(self, trained_xgboost_model, train_test_split_data):
        """
        Verifica se o shape das predições do XGBoost está correto.
        """
        X_test = train_test_split_data["X_test"]
        y_test = train_test_split_data["y_test"]

        y_pred = trained_xgboost_model.predict(X_test)

        assert y_pred.shape == y_test.shape, (
            f"Shape das predições XGBoost {y_pred.shape} não corresponde "
            f"ao shape esperado {y_test.shape}"
        )

    def test_prediction_proba_shape(self, trained_random_forest_model, train_test_split_data):
        """
        Verifica se as probabilidades de predição têm shape correto.

        Deve retornar uma matriz (n_samples, n_classes).
        """
        X_test = train_test_split_data["X_test"]
        n_samples = X_test.shape[0]
        n_classes = 3  # Iris tem 3 classes

        y_proba = trained_random_forest_model.predict_proba(X_test)

        assert y_proba.shape == (n_samples, n_classes), (
            f"Shape das probabilidades {y_proba.shape} não corresponde "
            f"ao esperado ({n_samples}, {n_classes})"
        )

        # Verificar se as probabilidades somam 1
        proba_sums = y_proba.sum(axis=1)
        assert np.allclose(proba_sums, 1.0), "Probabilidades devem somar 1.0"


# =============================================================================
# Testes de Features Necessárias
# =============================================================================


class TestRequiredFeatures:
    """Testes relacionados às features necessárias para o modelo."""

    def test_required_features(self, processed_data_path):
        """
        Valida se o arquivo de dados contém as colunas necessárias.

        O dataset Iris deve ter as 4 features originais:
        - sepal length (cm)
        - sepal width (cm)
        - petal length (cm)
        - petal width (cm)
        """
        df = pd.read_csv(processed_data_path)

        required_features = [
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ]

        for feature in required_features:
            assert feature in df.columns, f"Feature '{feature}' não encontrada nos dados"

        # Verificar se há coluna target
        assert "target" in df.columns, "Coluna 'target' não encontrada nos dados"

    def test_feature_count(self, processed_data_path):
        """
        Verifica se o número de features está correto.
        """
        df = pd.read_csv(processed_data_path)

        # 4 features + 1 target
        expected_columns = 5
        assert len(df.columns) == expected_columns, (
            f"Esperado {expected_columns} colunas, mas encontrou {len(df.columns)}"
        )

    def test_feature_types(self, processed_data_path):
        """
        Verifica se as features são numéricas.
        """
        df = pd.read_csv(processed_data_path)

        feature_columns = [col for col in df.columns if col != "target"]

        for col in feature_columns:
            assert pd.api.types.is_numeric_dtype(df[col]), (
                f"Feature '{col}' deve ser numérica, mas é {df[col].dtype}"
            )

    def test_no_missing_values(self, processed_data_path):
        """
        Verifica se não há valores missing nas features.
        """
        df = pd.read_csv(processed_data_path)

        missing_count = df.isnull().sum().sum()
        assert missing_count == 0, f"Encontrados {missing_count} valores missing nos dados"


# =============================================================================
# Testes de Carregamento de Modelo e Dados
# =============================================================================


class TestModelLoading:
    """Testes para carregamento de modelo e dados."""

    def test_load_model_from_file(self, loaded_model):
        """
        Testa carregamento de modelo a partir de arquivo pickle.
        """
        model_path, X_test, y_test = loaded_model

        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        assert "model" in model_data, "Arquivo deve conter chave 'model'"
        assert "model_type" in model_data, "Arquivo deve conter chave 'model_type'"

        model = model_data["model"]
        assert hasattr(model, "predict"), "Modelo deve ter método 'predict'"

    def test_loaded_model_predictions(self, loaded_model):
        """
        Testa se modelo carregado faz predições corretamente.
        """
        model_path, X_test, y_test = loaded_model

        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        model = model_data["model"]
        y_pred = model.predict(X_test)

        assert len(y_pred) == len(y_test), (
            "Número de predições deve corresponder ao número de amostras de teste"
        )

    def test_load_params(self, tmp_path):
        """
        Testa carregamento de parâmetros do YAML.
        """
        params_content = """
model_type: random_forest
random_forest:
  n_estimators: 100
  max_depth: 10
xgboost:
  n_estimators: 50
  max_depth: 5
data:
  test_size: 0.2
  random_state: 42
"""
        params_file = tmp_path / "params.yaml"
        params_file.write_text(params_content)

        params = load_params(str(params_file))

        assert params["model_type"] == "random_forest"
        assert params["random_forest"]["n_estimators"] == 100
        assert params["xgboost"]["max_depth"] == 5
        assert params["data"]["test_size"] == 0.2


# =============================================================================
# Testes de Integração
# =============================================================================


class TestIntegration:
    """Testes de integração do fluxo completo."""

    def test_full_training_pipeline(self, processed_data_path, tmp_path):
        """
        Testa fluxo completo: carregar dados -> treinar -> avaliar.
        """
        # Carregar dados
        X, y = load_data(processed_data_path)

        # Dividir
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Treinar
        model = train_model(
            model_type="random_forest",
            X_train=X_train,
            y_train=y_train,
            params={"random_forest": {"n_estimators": 100, "max_depth": 10}},
            random_state=42,
        )

        # Avaliar
        metrics, y_pred = evaluate_model(model, X_test, y_test)

        # Validar resultados
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert metrics["accuracy"] > 0.8
        assert y_pred.shape == y_test.shape

    def test_model_type_switching(self, train_test_split_data):
        """
        Testa alternância entre tipos de modelo.
        """
        data = train_test_split_data

        # Treinar RandomForest
        rf_model = train_model(
            model_type="random_forest",
            X_train=data["X_train"],
            y_train=data["y_train"],
            params={"random_forest": {"n_estimators": 10, "max_depth": 5}},
            random_state=42,
        )
        assert isinstance(rf_model, RandomForestClassifier)

        # Treinar XGBoost
        xgb_model = train_model(
            model_type="xgboost",
            X_train=data["X_train"],
            y_train=data["y_train"],
            params={"xgboost": {"n_estimators": 10, "max_depth": 3}},
            random_state=42,
        )
        # Verificar se é modelo XGBoost
        assert hasattr(xgb_model, "booster")


# =============================================================================
# Testes de Validação de Dados
# =============================================================================


class TestDataValidation:
    """Testes para validação de dados de entrada."""

    def test_empty_dataset(self):
        """
        Testa comportamento com dataset vazio.
        """
        X = np.array([]).reshape(0, 4)
        y = np.array([])

        with pytest.raises(ValueError):
            # Divisão deve falhar com dados vazios
            train_test_split(X, y, test_size=0.2)

    def test_single_class(self):
        """
        Testa comportamento com apenas uma classe.
        
        O sklearn permite split com uma classe, mas o modelo treinado
        terá apenas uma classe única nas predições.
        """
        X = np.random.rand(100, 4)
        y = np.array([0] * 100)
        
        # Split funciona, mas só há uma classe
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y
        )
        
        # Verificar que todas as labels são iguais
        assert len(np.unique(y_train)) == 1
        assert len(np.unique(y_test)) == 1

    def test_imbalanced_classes(self, train_test_split_data):
        """
        Testa que o split estratificado preserva proporção das classes.
        """
        y_train = train_test_split_data["y_train"]
        y_test = train_test_split_data["y_test"]

        # Calcular proporção de classes no treino
        train_unique, train_counts = np.unique(y_train, return_counts=True)
        train_ratios = train_counts / train_counts.sum()

        # Calcular proporção de classes no teste
        test_unique, test_counts = np.unique(y_test, return_counts=True)
        test_ratios = test_counts / test_counts.sum()

        # Verificar que as proporções são similares (tolerância de 20%)
        for train_ratio, test_ratio in zip(train_ratios, test_ratios):
            ratio_diff = abs(train_ratio - test_ratio)
            assert ratio_diff < 0.2, (
                f"Diferença de proporção muito grande: "
                f"treino={train_ratio:.2f}, teste={test_ratio:.2f}"
            )
