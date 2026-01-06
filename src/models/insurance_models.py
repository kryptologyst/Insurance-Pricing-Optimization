"""Insurance pricing models with advanced ML techniques."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from abc import ABC, abstractmethod

# Traditional ML
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb

# Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Insurance-specific
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import joblib

logger = logging.getLogger(__name__)


class BaseInsuranceModel(ABC):
    """Abstract base class for insurance pricing models."""
    
    def __init__(self, random_seed: int = 42):
        """Initialize model.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        self.model = None
        self.is_fitted = False
        self.feature_names = None
        
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaseInsuranceModel':
        """Fit the model.
        
        Args:
            X: Training features
            y: Training targets
            
        Returns:
            Self for method chaining
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Features for prediction
            
        Returns:
            Predicted values
        """
        pass
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """Get feature importance if available.
        
        Returns:
            Feature importance scores or None
        """
        return None
    
    def save_model(self, filepath: str) -> None:
        """Save model to file.
        
        Args:
            filepath: Path to save model
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Cannot save.")
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'random_seed': self.random_seed
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load model from file.
        
        Args:
            filepath: Path to model file
        """
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.random_seed = model_data['random_seed']
        self.is_fitted = True
        logger.info(f"Model loaded from {filepath}")


class LinearInsuranceModel(BaseInsuranceModel):
    """Linear regression model for insurance pricing."""
    
    def __init__(self, model_type: str = 'ridge', alpha: float = 1.0, random_seed: int = 42):
        """Initialize linear model.
        
        Args:
            model_type: Type of linear model ('linear', 'ridge', 'lasso', 'elastic')
            alpha: Regularization parameter
            random_seed: Random seed
        """
        super().__init__(random_seed)
        
        if model_type == 'linear':
            self.model = LinearRegression()
        elif model_type == 'ridge':
            self.model = Ridge(alpha=alpha, random_state=random_seed)
        elif model_type == 'lasso':
            self.model = Lasso(alpha=alpha, random_state=random_seed)
        elif model_type == 'elastic':
            self.model = ElasticNet(alpha=alpha, random_state=random_seed)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LinearInsuranceModel':
        """Fit linear model."""
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info(f"Linear model fitted with {X.shape[1]} features")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        return self.model.predict(X)


class TreeBasedInsuranceModel(BaseInsuranceModel):
    """Tree-based models for insurance pricing."""
    
    def __init__(self, model_type: str = 'xgboost', **params):
        """Initialize tree-based model.
        
        Args:
            model_type: Type of model ('xgboost', 'lightgbm', 'random_forest', 'gradient_boosting')
            **params: Model parameters
        """
        super().__init__(params.get('random_seed', 42))
        
        if model_type == 'xgboost':
            self.model = xgb.XGBRegressor(**params)
        elif model_type == 'lightgbm':
            self.model = lgb.LGBMRegressor(**params)
        elif model_type == 'random_forest':
            self.model = RandomForestRegressor(**params)
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(**params)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'TreeBasedInsuranceModel':
        """Fit tree-based model."""
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info(f"Tree-based model fitted with {X.shape[1]} features")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        return self.model.predict(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance."""
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        return self.model.feature_importances_


class NeuralInsuranceModel(BaseInsuranceModel):
    """Neural network model for insurance pricing."""
    
    def __init__(self, hidden_layers: List[int] = [128, 64, 32], 
                 dropout_rate: float = 0.2, learning_rate: float = 0.001,
                 random_seed: int = 42):
        """Initialize neural network.
        
        Args:
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout rate
            learning_rate: Learning rate
            random_seed: Random seed
        """
        super().__init__(random_seed)
        
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.device = self._get_device()
        
        # Will be initialized when we know input size
        self.model = None
        self.optimizer = None
        self.criterion = nn.MSELoss()
    
    def _get_device(self) -> torch.device:
        """Get available device (CUDA, MPS, or CPU)."""
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    
    def _create_model(self, input_size: int) -> nn.Module:
        """Create neural network model."""
        layers = []
        prev_size = input_size
        
        for hidden_size in self.hidden_layers:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, 1))
        
        return nn.Sequential(*layers)
    
    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 100, 
            batch_size: int = 32, patience: int = 10) -> 'NeuralInsuranceModel':
        """Fit neural network."""
        # Convert to tensors
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y).to(self.device)
        
        # Create model
        self.model = self._create_model(X.shape[1]).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Create data loader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_X).squeeze()
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            
            # Early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
        
        self.is_fitted = True
        logger.info(f"Neural network fitted with {X.shape[1]} features")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            predictions = self.model(X_tensor).cpu().numpy()
        
        return predictions.flatten()


class InsuranceModelEnsemble:
    """Ensemble of insurance pricing models."""
    
    def __init__(self, models: List[BaseInsuranceModel], weights: Optional[List[float]] = None):
        """Initialize ensemble.
        
        Args:
            models: List of models to ensemble
            weights: Optional weights for each model
        """
        self.models = models
        self.weights = weights or [1.0] * len(models)
        self.is_fitted = False
        
        if len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'InsuranceModelEnsemble':
        """Fit all models in ensemble."""
        for i, model in enumerate(self.models):
            logger.info(f"Fitting model {i+1}/{len(self.models)}")
            model.fit(X, y)
        
        self.is_fitted = True
        logger.info("Ensemble fitted successfully")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make ensemble predictions."""
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted.")
        
        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        # Weighted average
        weighted_predictions = np.average(predictions, axis=0, weights=self.weights)
        return weighted_predictions
    
    def get_feature_importance(self) -> np.ndarray:
        """Get ensemble feature importance."""
        importances = []
        for model in self.models:
            imp = model.get_feature_importance()
            if imp is not None:
                importances.append(imp)
        
        if not importances:
            return None
        
        # Weighted average of importances
        weighted_importances = np.average(importances, axis=0, weights=self.weights[:len(importances)])
        return weighted_importances


def create_model_from_config(model_type: str, config: Dict[str, Any]) -> BaseInsuranceModel:
    """Create model from configuration.
    
    Args:
        model_type: Type of model to create
        config: Model configuration
        
    Returns:
        Configured model instance
    """
    if model_type == 'linear':
        return LinearInsuranceModel(**config)
    elif model_type in ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']:
        return TreeBasedInsuranceModel(model_type, **config)
    elif model_type == 'neural_network':
        return NeuralInsuranceModel(**config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def evaluate_model_performance(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Evaluate model performance with multiple metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary of performance metrics
    """
    metrics = {
        'mae': mean_absolute_error(y_true, y_pred),
        'mse': mean_squared_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
        'r2': r2_score(y_true, y_pred)
    }
    
    # Insurance-specific metrics
    metrics['gini'] = calculate_gini_coefficient(y_true, y_pred)
    metrics['lift_at_10'] = calculate_lift_at_percentile(y_true, y_pred, 0.1)
    
    return metrics


def calculate_gini_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Gini coefficient for model performance."""
    # Sort by predicted values
    sorted_indices = np.argsort(y_pred)[::-1]
    sorted_true = y_true[sorted_indices]
    
    # Calculate cumulative sums
    cumsum_true = np.cumsum(sorted_true)
    cumsum_pred = np.cumsum(np.arange(1, len(sorted_true) + 1))
    
    # Calculate Gini
    n = len(sorted_true)
    gini = (2 * np.sum(cumsum_true * np.arange(1, n + 1))) / (n * np.sum(sorted_true)) - (n + 1) / n
    
    return gini


def calculate_lift_at_percentile(y_true: np.ndarray, y_pred: np.ndarray, percentile: float) -> float:
    """Calculate lift at given percentile."""
    threshold = np.percentile(y_pred, (1 - percentile) * 100)
    top_indices = y_pred >= threshold
    
    if np.sum(top_indices) == 0:
        return 0.0
    
    top_true_mean = np.mean(y_true[top_indices])
    overall_mean = np.mean(y_true)
    
    return top_true_mean / overall_mean if overall_mean > 0 else 0.0
