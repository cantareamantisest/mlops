"""
Testes para o módulo de avaliação.
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src.evaluate import (
    compute_metrics,
    generate_confusion_matrix,
    evaluate
)


class TestComputeMetrics:
    """Testes para função compute_metrics."""
    
    def test_perfect_predictions(self):
        """Testa métricas com previsões perfeitas."""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1_score"] == 1.0
    
    def test_wrong_predictions(self):
        """Testa métricas com previsões erradas."""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([1, 0, 1, 0])
        
        metrics = compute_metrics(y_true, y_pred)
        
        assert metrics["accuracy"] == 0.0
    
    def test_with_proba(self):
        """Testa métricas com probabilidades."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        y_proba = np.array([
            [0.9, 0.1],
            [0.4, 0.6],
            [0.6, 0.4],
            [0.1, 0.9]
        ])
        
        metrics = compute_metrics(y_true, y_pred, y_proba)
        
        assert "auc_roc" in metrics


class TestConfusionMatrix:
    """Testes para função generate_confusion_matrix."""
    
    def test_confusion_matrix_shape(self):
        """Testa formato da matriz de confusão."""
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        
        cm = generate_confusion_matrix(y_true, y_pred)
        
        assert cm.shape == (2, 2)
    
    def test_confusion_matrix_values(self):
        """Testa valores da matriz de confusão."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        
        cm = generate_confusion_matrix(y_true, y_pred)
        
        # TN=1, FP=1, FN=1, TP=1
        assert cm[0, 0] == 1  # True Negative
        assert cm[0, 1] == 1  # False Positive
        assert cm[1, 0] == 1  # False Negative
        assert cm[1, 1] == 1  # True Positive


class TestEvaluate:
    """Testes para função evaluate."""
    
    def test_evaluate_complete(self):
        """Testa avaliação completa."""
        X = pd.DataFrame({"A": [1, 2, 3, 4, 5, 6]})
        y = pd.Series([0, 1, 0, 1, 0, 1])
        
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        
        results = evaluate(model, X, y)
        
        assert "metrics" in results
        assert "confusion_matrix" in results
        assert "classification_report" in results
