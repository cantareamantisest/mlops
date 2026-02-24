"""
Testes para o módulo de pré-processamento.
"""

import pytest
import pandas as pd
import numpy as np
from src.preprocess import (
    load_data,
    clean_data,
    preprocess_data,
    split_data,
    save_data
)


class TestCleanData:
    """Testes para função clean_data."""
    
    def test_remove_duplicates(self):
        """Testa remoção de duplicatas."""
        df = pd.DataFrame({
            "A": [1, 2, 2, 3],
            "B": [4, 5, 5, 6]
        })
        result = clean_data(df)
        assert len(result) == 3
    
    def test_remove_nulls(self):
        """Testa remoção de valores nulos."""
        df = pd.DataFrame({
            "A": [1, np.nan, 3],
            "B": [4, 5, np.nan]
        })
        result = clean_data(df)
        assert len(result) == 1
    
    def test_empty_dataframe(self):
        """Testa com DataFrame vazio."""
        df = pd.DataFrame()
        result = clean_data(df)
        assert len(result) == 0


class TestPreprocessData:
    """Testes para função preprocess_data."""
    
    def test_separate_features_target(self):
        """Testa separação de features e target."""
        df = pd.DataFrame({
            "A": [1, 2, 3],
            "B": [4, 5, 6],
            "target": [0, 1, 0]
        })
        X, y = preprocess_data(df, "target")
        assert X.shape == (3, 2)
        assert len(y) == 3
        assert "target" not in X.columns
    
    def test_numeric_columns_only(self):
        """Testa seleção apenas de colunas numéricas."""
        df = pd.DataFrame({
            "num": [1, 2, 3],
            "cat": ["a", "b", "c"],
            "target": [0, 1, 0]
        })
        X, y = preprocess_data(df, "target")
        assert X.shape == (3, 1)
        assert "num" in X.columns


class TestSplitData:
    """Testes para função split_data."""
    
    def test_split_ratio(self):
        """Testa proporção do split."""
        X = pd.DataFrame({"A": range(100)})
        y = pd.Series([0] * 50 + [1] * 50)
        
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        
        assert len(X_train) == 80
        assert len(X_test) == 20
    
    def test_stratification(self):
        """Testa estratificação do split."""
        X = pd.DataFrame({"A": range(100)})
        y = pd.Series([0] * 50 + [1] * 50)
        
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        
        # Verificar proporção similar entre treino e teste
        train_ratio = y_train.mean()
        test_ratio = y_test.mean()
        assert abs(train_ratio - test_ratio) < 0.1
