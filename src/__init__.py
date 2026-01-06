"""Insurance Pricing Optimization - Research Demo Package."""

__version__ = "1.0.0"
__author__ = "AI Research Team"
__description__ = "Insurance Pricing Optimization - Research Demo"

# Import main components
from .utils.config import Config, load_config, save_config
from .data.generator import InsuranceDataGenerator, create_time_based_splits
from .features.engineering import InsuranceFeatureEngineer
from .models.insurance_models import (
    LinearInsuranceModel,
    TreeBasedInsuranceModel,
    NeuralInsuranceModel,
    InsuranceModelEnsemble,
    create_model_from_config,
    evaluate_model_performance
)
from .evaluation.metrics import InsuranceEvaluator, InsuranceBacktester

__all__ = [
    # Configuration
    "Config",
    "load_config", 
    "save_config",
    
    # Data
    "InsuranceDataGenerator",
    "create_time_based_splits",
    
    # Features
    "InsuranceFeatureEngineer",
    
    # Models
    "LinearInsuranceModel",
    "TreeBasedInsuranceModel", 
    "NeuralInsuranceModel",
    "InsuranceModelEnsemble",
    "create_model_from_config",
    "evaluate_model_performance",
    
    # Evaluation
    "InsuranceEvaluator",
    "InsuranceBacktester",
]
