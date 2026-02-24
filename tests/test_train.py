"""
Testes para o módulo de treinamento.
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from src.train import (
    create_model,
    train_model,
    evaluate_model
)


class TestCreateModel:
    """Testes para função create_model."""
    
    def test_random_forest_creation(self):
        """Testa criação de Random Forest."""
        model = create_model("random_forest", n_estimators=10)
        assert isinstance(model, RandomForestClassifier)
        assert model.n_estimators == 10
    
    def test_logistic_regression_creation(self):
        """Testa criação de Regressão Logística."""
        model = create_model("logistic_regression", max_iter=100)
        assert isinstance(model, LogisticRegression)
        assert model.max_iter == 100
    
    def test_unknown_model(self):
        """Testa erro para modelo desconhecido."""
        with pytest.raises(ValueError):
            create_model("unknown_model")


class TestTrainModel:
    """Testes para função train_model."""
    
    def test_train_random_forest(self):
        """Testa treinamento de Random Forest."""
        X = pd.DataFrame({"A": [1, 2, 3, 4], "B": [5, 6, 7, 8]})
        y = pd.Series([0, 1, 0, 1])
        
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        trained_model = train_model(model, X, y)
        
        assert hasattr(trained_model, "classes_")
    
    def test_train_logistic_regression(self):
        """Testa treinamento de Regressão Logística."""
        X = pd.DataFrame({"A": [1, 2, 3, 4], "B": [5, 6, 7, 8]})
        y = pd.Series([0, 1, 0, 1])
        
        model = LogisticRegression(random_state=42)
        trained_model = train_model(model, X, y)
        
        assert hasattr(trained_model, "classes_")


class TestEvaluateModel:
    """Testes para função evaluate_model."""
    
    def test_evaluate_metrics(self):
        """Testa cálculo de métricas."""
        X = pd.DataFrame({"A": [1, 2, 3, 4, 5, 6]})
        y = pd.Series([0, 1, 0, 1, 0, 1])
        
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        
        metrics = evaluate_model(model, X, y)
        
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert 0 <= metrics["accuracy"] <= 1
