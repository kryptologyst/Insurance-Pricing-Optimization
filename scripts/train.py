#!/usr/bin/env python3
"""Main training script for insurance pricing optimization.

This script demonstrates a complete insurance pricing optimization pipeline
using modern machine learning techniques and insurance-specific evaluation metrics.

DISCLAIMER: This is a research demonstration only. Not intended for investment advice.
Results may be inaccurate and should not be used for actual insurance pricing decisions.
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from utils.config import Config, load_config, save_config
from data.generator import InsuranceDataGenerator, create_time_based_splits, save_data
from features.engineering import InsuranceFeatureEngineer, create_feature_groups
from models.insurance_models import (
    create_model_from_config, 
    evaluate_model_performance,
    InsuranceModelEnsemble
)
from evaluation.metrics import InsuranceEvaluator, InsuranceBacktester

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('insurance_pricing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    import random
    random.seed(seed)
    
    # Set PyTorch seed if available
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def generate_data(config: Config) -> pd.DataFrame:
    """Generate synthetic insurance data."""
    logger.info("Generating synthetic insurance data")
    
    generator = InsuranceDataGenerator(random_seed=config.random_seed)
    data = generator.generate_full_dataset(config.data.n_samples)
    
    # Save raw data
    os.makedirs(config.data.raw_data_path, exist_ok=True)
    save_data(data, f"{config.data.raw_data_path}/insurance_data.csv")
    
    logger.info(f"Generated {len(data)} samples with {len(data.columns)} features")
    return data


def prepare_features(data: pd.DataFrame, config: Config) -> tuple:
    """Prepare features for modeling."""
    logger.info("Preparing features for modeling")
    
    # Initialize feature engineer
    feature_engineer = InsuranceFeatureEngineer(
        categorical_features=config.data.categorical_features,
        numerical_features=config.data.numerical_features
    )
    
    # Create derived features
    data_with_features = feature_engineer.create_derived_features(data)
    
    # Create time-based splits
    train_data, test_data = create_time_based_splits(
        data_with_features,
        config.data.train_start_date,
        config.data.train_end_date,
        config.data.test_start_date,
        config.data.test_end_date
    )
    
    # Fit preprocessor on training data
    feature_engineer.fit_preprocessor(train_data)
    
    # Transform features
    X_train = feature_engineer.transform_features(train_data)
    X_test = feature_engineer.transform_features(test_data)
    
    # Extract targets
    y_train = train_data['insurance_premium'].values
    y_test = test_data['insurance_premium'].values
    
    logger.info(f"Training features shape: {X_train.shape}")
    logger.info(f"Test features shape: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, feature_engineer, train_data, test_data


def train_models(X_train: np.ndarray, y_train: np.ndarray, config: Config) -> Dict[str, Any]:
    """Train multiple models and return results."""
    logger.info("Training insurance pricing models")
    
    models = {}
    results = {}
    
    # Define model configurations
    model_configs = {
        'linear': {'model_type': 'linear', 'alpha': 1.0},
        'xgboost': {'model_type': 'xgboost', **config.model.hyperparameters['xgboost']},
        'lightgbm': {'model_type': 'lightgbm', **config.model.hyperparameters['lightgbm']},
        'neural_network': {'model_type': 'neural_network', **config.model.hyperparameters['neural_network']}
    }
    
    # Train individual models
    for name, model_config in model_configs.items():
        logger.info(f"Training {name} model")
        
        try:
            model = create_model_from_config(model_config['model_type'], model_config)
            model.fit(X_train, y_train)
            
            models[name] = model
            logger.info(f"{name} model trained successfully")
            
        except Exception as e:
            logger.error(f"Failed to train {name} model: {e}")
            continue
    
    # Create ensemble
    if len(models) > 1:
        logger.info("Creating ensemble model")
        ensemble_models = list(models.values())
        ensemble = InsuranceModelEnsemble(ensemble_models)
        ensemble.fit(X_train, y_train)
        models['ensemble'] = ensemble
    
    return models


def evaluate_models(models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray, 
                   test_data: pd.DataFrame, config: Config) -> Dict[str, Dict[str, float]]:
    """Evaluate all trained models."""
    logger.info("Evaluating models")
    
    evaluator = InsuranceEvaluator(config.evaluation.confidence_levels)
    results = {}
    
    for name, model in models.items():
        logger.info(f"Evaluating {name} model")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        regression_metrics = evaluator.calculate_regression_metrics(y_test, y_pred)
        insurance_metrics = evaluator.calculate_insurance_metrics(y_test, y_pred, test_data['insurance_premium'].values)
        risk_metrics = evaluator.calculate_risk_metrics(y_test, y_pred)
        
        # Combine all metrics
        results[name] = {
            **regression_metrics,
            **insurance_metrics,
            **risk_metrics
        }
        
        logger.info(f"{name} - MAE: {regression_metrics['mae']:.2f}, "
                   f"R²: {regression_metrics['r2']:.3f}, "
                   f"Gini: {insurance_metrics['gini_coefficient']:.3f}")
    
    return results


def run_backtesting(models: Dict[str, Any], test_data: pd.DataFrame, 
                   X_test: np.ndarray, config: Config) -> Dict[str, Any]:
    """Run backtesting for all models."""
    logger.info("Running backtesting")
    
    backtester = InsuranceBacktester()
    backtest_results = {}
    
    for name, model in models.items():
        logger.info(f"Running backtest for {name} model")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Run backtest
        results = backtester.run_backtest(
            test_data, 
            y_pred, 
            test_data['insurance_premium'].values,  # Using premium as proxy for actual losses
            test_data['insurance_premium'].values
        )
        
        backtest_results[name] = results
        
        # Plot results
        os.makedirs(f"{config.plots_dir}/backtests", exist_ok=True)
        backtester.plot_results(f"{config.plots_dir}/backtests/{name}_backtest.png")
    
    return backtest_results


def create_visualizations(results: Dict[str, Dict[str, float]], 
                         models: Dict[str, Any], X_test: np.ndarray, 
                         y_test: np.ndarray, feature_engineer: InsuranceFeatureEngineer,
                         config: Config) -> None:
    """Create comprehensive visualizations."""
    logger.info("Creating visualizations")
    
    os.makedirs(config.plots_dir, exist_ok=True)
    
    # Model comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Performance metrics comparison
    metrics_df = pd.DataFrame(results).T
    metrics_df[['mae', 'rmse', 'r2', 'gini_coefficient']].plot(kind='bar', ax=axes[0, 0])
    axes[0, 0].set_title('Model Performance Comparison')
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Predictions vs actual
    best_model_name = min(results.keys(), key=lambda x: results[x]['mae'])
    best_model = models[best_model_name]
    y_pred_best = best_model.predict(X_test)
    
    axes[0, 1].scatter(y_test, y_pred_best, alpha=0.6)
    axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 1].set_xlabel('Actual Premium')
    axes[0, 1].set_ylabel('Predicted Premium')
    axes[0, 1].set_title(f'Predictions vs Actual ({best_model_name})')
    
    # Feature importance (if available)
    if hasattr(best_model, 'get_feature_importance'):
        importance = best_model.get_feature_importance()
        if importance is not None:
            importance_df = feature_engineer.get_feature_importance_dataframe(importance)
            top_features = importance_df.head(10)
            
            axes[1, 0].barh(range(len(top_features)), top_features['importance'])
            axes[1, 0].set_yticks(range(len(top_features)))
            axes[1, 0].set_yticklabels(top_features['feature'])
            axes[1, 0].set_xlabel('Importance')
            axes[1, 0].set_title('Top 10 Feature Importance')
    
    # Error distribution
    errors = y_test - y_pred_best
    axes[1, 1].hist(errors, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 1].set_xlabel('Prediction Error')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Error Distribution')
    axes[1, 1].axvline(0, color='red', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(f"{config.plots_dir}/model_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create detailed results table
    results_df = pd.DataFrame(results).T
    results_df.to_csv(f"{config.output_dir}/model_results.csv")
    
    logger.info(f"Visualizations saved to {config.plots_dir}")


def save_models(models: Dict[str, Any], config: Config) -> None:
    """Save trained models."""
    logger.info("Saving trained models")
    
    os.makedirs(config.model_dir, exist_ok=True)
    
    for name, model in models.items():
        model_path = f"{config.model_dir}/{name}_model.pkl"
        model.save_model(model_path)
    
    logger.info(f"Models saved to {config.model_dir}")


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Insurance Pricing Optimization Training')
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--output-dir', type=str, default='assets', help='Output directory')
    parser.add_argument('--n-samples', type=int, default=10000, help='Number of samples to generate')
    parser.add_argument('--model-type', type=str, default='xgboost', help='Model type to train')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    config.data.n_samples = args.n_samples
    config.model.model_type = args.model_type
    config.output_dir = args.output_dir
    config.model_dir = f"{args.output_dir}/models"
    config.plots_dir = f"{args.output_dir}/plots"
    
    # Set random seeds
    set_random_seeds(config.random_seed)
    
    logger.info("Starting insurance pricing optimization pipeline")
    logger.info(f"Configuration: {config}")
    
    try:
        # Generate data
        data = generate_data(config)
        
        # Prepare features
        X_train, X_test, y_train, y_test, feature_engineer, train_data, test_data = prepare_features(data, config)
        
        # Train models
        models = train_models(X_train, y_train, config)
        
        # Evaluate models
        results = evaluate_models(models, X_test, y_test, test_data, config)
        
        # Run backtesting
        backtest_results = run_backtesting(models, test_data, X_test, config)
        
        # Create visualizations
        create_visualizations(results, models, X_test, y_test, feature_engineer, config)
        
        # Save models
        save_models(models, config)
        
        # Print summary
        print("\n" + "="*80)
        print("INSURANCE PRICING OPTIMIZATION - TRAINING COMPLETE")
        print("="*80)
        print(f"Generated {len(data)} samples")
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        print(f"Features: {X_train.shape[1]}")
        print("\nModel Performance Summary:")
        
        for name, metrics in results.items():
            print(f"\n{name.upper()}:")
            print(f"  MAE: ${metrics['mae']:.2f}")
            print(f"  RMSE: ${metrics['rmse']:.2f}")
            print(f"  R²: {metrics['r2']:.3f}")
            print(f"  Gini: {metrics['gini_coefficient']:.3f}")
        
        print("\n" + "="*80)
        print("DISCLAIMER: This is a research demonstration only.")
        print("Not intended for investment advice or actual insurance pricing.")
        print("Results may be inaccurate and should not be used for real decisions.")
        print("="*80)
        
        logger.info("Training pipeline completed successfully")
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
