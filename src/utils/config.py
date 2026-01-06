"""Configuration management for insurance pricing optimization."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from omegaconf import OmegaConf
import yaml
from pathlib import Path


@dataclass
class DataConfig:
    """Configuration for data processing."""
    
    # Data paths
    raw_data_path: str = "data/raw/"
    processed_data_path: str = "data/processed/"
    
    # Synthetic data generation
    n_samples: int = 10000
    random_seed: int = 42
    
    # Feature engineering
    categorical_features: List[str] = field(default_factory=lambda: [
        "health_status", "coverage_type", "region", "occupation"
    ])
    numerical_features: List[str] = field(default_factory=lambda: [
        "age", "coverage_amount", "previous_claims", "income", "credit_score"
    ])
    
    # Time-based splits
    train_start_date: str = "2020-01-01"
    train_end_date: str = "2022-12-31"
    test_start_date: str = "2023-01-01"
    test_end_date: str = "2023-12-31"


@dataclass
class ModelConfig:
    """Configuration for model training."""
    
    # Model selection
    model_type: str = "xgboost"  # Options: linear, xgboost, lightgbm, neural_network
    
    # Cross-validation
    cv_folds: int = 5
    cv_strategy: str = "time_series_split"  # Options: time_series_split, kfold
    
    # Hyperparameters
    hyperparameters: Dict[str, Any] = field(default_factory=lambda: {
        "xgboost": {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42
        },
        "lightgbm": {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42
        },
        "neural_network": {
            "hidden_layers": [128, 64, 32],
            "dropout_rate": 0.2,
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 100,
            "patience": 10
        }
    })


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""
    
    # Metrics to compute
    regression_metrics: List[str] = field(default_factory=lambda: [
        "mae", "mse", "rmse", "mape", "r2", "gini"
    ])
    
    # Insurance-specific metrics
    insurance_metrics: List[str] = field(default_factory=lambda: [
        "lift_curve", "calibration", "profit_margin", "loss_ratio"
    ])
    
    # Backtesting
    backtest_start_date: str = "2023-01-01"
    backtest_end_date: str = "2023-12-31"
    
    # Risk metrics
    confidence_levels: List[float] = field(default_factory=lambda: [0.95, 0.99])


@dataclass
class RiskConfig:
    """Configuration for risk management."""
    
    # Risk limits
    max_premium_increase: float = 0.5  # 50% max increase
    min_premium_decrease: float = 0.1  # 10% min decrease
    
    # Regulatory constraints
    regulatory_compliance: bool = True
    fairness_constraints: bool = True
    
    # Model monitoring
    drift_threshold: float = 0.1
    performance_threshold: float = 0.8


@dataclass
class Config:
    """Main configuration class."""
    
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    
    # General settings
    project_name: str = "insurance_pricing_optimization"
    version: str = "1.0.0"
    random_seed: int = 42
    
    # Logging
    log_level: str = "INFO"
    log_file: Optional[str] = None
    
    # Output paths
    output_dir: str = "assets/"
    model_dir: str = "assets/models/"
    plots_dir: str = "assets/plots/"


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file or return default."""
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return OmegaConf.structured(Config(**config_dict))
    return Config()


def save_config(config: Config, config_path: str) -> None:
    """Save configuration to file."""
    config_dict = OmegaConf.structured(config)
    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)
