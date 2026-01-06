"""Tests for insurance pricing optimization."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.config import Config, load_config, save_config
from data.generator import InsuranceDataGenerator, create_time_based_splits
from features.engineering import InsuranceFeatureEngineer
from models.insurance_models import (
    LinearInsuranceModel, 
    TreeBasedInsuranceModel, 
    NeuralInsuranceModel,
    create_model_from_config,
    evaluate_model_performance
)
from evaluation.metrics import InsuranceEvaluator, InsuranceBacktester


class TestConfig:
    """Test configuration management."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        config = Config()
        assert config.random_seed == 42
        assert config.data.n_samples == 10000
        assert config.model.model_type == "xgboost"
    
    def test_config_serialization(self):
        """Test configuration save/load."""
        config = Config()
        config.data.n_samples = 5000
        
        # Save config
        save_config(config, "test_config.yaml")
        
        # Load config
        loaded_config = load_config("test_config.yaml")
        assert loaded_config.data.n_samples == 5000


class TestDataGenerator:
    """Test data generation."""
    
    def test_data_generation(self):
        """Test synthetic data generation."""
        generator = InsuranceDataGenerator(random_seed=42)
        data = generator.generate_full_dataset(100)
        
        assert len(data) == 100
        assert 'insurance_premium' in data.columns
        assert 'age' in data.columns
        assert 'health_status' in data.columns
    
    def test_time_based_splits(self):
        """Test time-based data splitting."""
        # Create sample data with timestamps
        dates = pd.date_range('2020-01-01', '2023-12-31', periods=100)
        data = pd.DataFrame({
            'timestamp': dates,
            'value': np.random.randn(100)
        })
        
        train_data, test_data = create_time_based_splits(
            data, '2020-01-01', '2022-12-31', '2023-01-01', '2023-12-31'
        )
        
        assert len(train_data) > 0
        assert len(test_data) > 0
        assert len(train_data) + len(test_data) <= len(data)


class TestFeatureEngineering:
    """Test feature engineering."""
    
    def test_feature_engineer_initialization(self):
        """Test feature engineer initialization."""
        categorical_features = ['health_status', 'region']
        numerical_features = ['age', 'income']
        
        engineer = InsuranceFeatureEngineer(categorical_features, numerical_features)
        
        assert engineer.categorical_features == categorical_features
        assert engineer.numerical_features == numerical_features
    
    def test_derived_features(self):
        """Test derived feature creation."""
        # Create sample data
        data = pd.DataFrame({
            'age': [25, 35, 45, 55],
            'health_status': ['Excellent', 'Good', 'Fair', 'Poor'],
            'income': [50000, 60000, 70000, 80000],
            'coverage_amount': [100000, 150000, 200000, 250000],
            'previous_claims': [0, 1, 2, 3],
            'smoking': [False, False, True, True],
            'driving_record': ['Clean', 'Clean', 'Minor', 'Major']
        })
        
        engineer = InsuranceFeatureEngineer(['health_status'], ['age', 'income'])
        data_with_features = engineer.create_derived_features(data)
        
        assert 'risk_score' in data_with_features.columns
        assert 'age_group' in data_with_features.columns
        assert len(data_with_features.columns) > len(data.columns)


class TestModels:
    """Test machine learning models."""
    
    def test_linear_model(self):
        """Test linear regression model."""
        model = LinearInsuranceModel(model_type='ridge', alpha=1.0)
        
        # Create sample data
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        
        # Fit and predict
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y)
        assert model.is_fitted
    
    def test_tree_model(self):
        """Test tree-based model."""
        model = TreeBasedInsuranceModel('xgboost', n_estimators=10, random_seed=42)
        
        # Create sample data
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        
        # Fit and predict
        model.fit(X, y)
        predictions = model.predict(X)
        
        assert len(predictions) == len(y)
        assert model.is_fitted
    
    def test_model_creation_from_config(self):
        """Test model creation from configuration."""
        config = {'model_type': 'linear', 'alpha': 1.0}
        model = create_model_from_config('linear', config)
        
        assert isinstance(model, LinearInsuranceModel)
    
    def test_model_performance_evaluation(self):
        """Test model performance evaluation."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 2.1, 2.9, 4.1, 4.9])
        
        metrics = evaluate_model_performance(y_true, y_pred)
        
        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics
        assert metrics['mae'] > 0


class TestEvaluation:
    """Test evaluation metrics."""
    
    def test_insurance_evaluator(self):
        """Test insurance evaluator."""
        evaluator = InsuranceEvaluator()
        
        y_true = np.random.randn(100)
        y_pred = np.random.randn(100)
        premiums = np.random.randn(100)
        
        # Test regression metrics
        metrics = evaluator.calculate_regression_metrics(y_true, y_pred)
        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics
        
        # Test insurance metrics
        insurance_metrics = evaluator.calculate_insurance_metrics(y_true, y_pred, premiums)
        assert 'gini_coefficient' in insurance_metrics
        assert 'lift_at_10' in insurance_metrics
    
    def test_backtester(self):
        """Test insurance backtester."""
        backtester = InsuranceBacktester(initial_capital=100000)
        
        # Create sample data
        data = pd.DataFrame({
            'timestamp': pd.date_range('2023-01-01', periods=10),
            'value': np.random.randn(10)
        })
        
        predictions = np.random.randn(10)
        actual_losses = np.random.randn(10)
        premiums = np.random.randn(10)
        
        # Run backtest
        results = backtester.run_backtest(data, predictions, actual_losses, premiums)
        
        assert 'portfolio_value' in results
        assert 'performance_metrics' in results
        assert len(results['portfolio_value']) == len(data)


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_pipeline(self):
        """Test complete pipeline from data generation to evaluation."""
        # Generate data
        generator = InsuranceDataGenerator(random_seed=42)
        data = generator.generate_full_dataset(100)
        
        # Prepare features
        engineer = InsuranceFeatureEngineer(
            categorical_features=['health_status'],
            numerical_features=['age', 'income']
        )
        
        data_with_features = engineer.create_derived_features(data)
        engineer.fit_preprocessor(data_with_features)
        
        X = engineer.transform_features(data_with_features)
        y = data_with_features['insurance_premium'].values
        
        # Train model
        model = LinearInsuranceModel()
        model.fit(X, y)
        
        # Make predictions
        predictions = model.predict(X)
        
        # Evaluate
        evaluator = InsuranceEvaluator()
        metrics = evaluator.calculate_regression_metrics(y, predictions)
        
        assert metrics['mae'] > 0
        assert len(predictions) == len(y)


if __name__ == "__main__":
    pytest.main([__file__])
