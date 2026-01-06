#!/usr/bin/env python3
"""Quick demo script for insurance pricing optimization.

This script demonstrates the basic functionality of the insurance pricing
optimization system with a minimal example.

DISCLAIMER: This is a research demonstration only. Not intended for investment advice.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Run a quick demo of the insurance pricing system."""
    
    print("🏥 Insurance Pricing Optimization - Quick Demo")
    print("=" * 60)
    print("DISCLAIMER: Research demonstration only. Not for actual insurance pricing.")
    print("=" * 60)
    
    try:
        # Import modules
        from utils.config import Config
        from data.generator import InsuranceDataGenerator
        from features.engineering import InsuranceFeatureEngineer
        from models.insurance_models import create_model_from_config
        from evaluation.metrics import InsuranceEvaluator
        
        print("✅ All modules imported successfully")
        
        # Load configuration
        config = Config()
        config.data.n_samples = 1000  # Small dataset for demo
        config.random_seed = 42
        
        print(f"📊 Configuration loaded: {config.data.n_samples} samples")
        
        # Generate data
        print("🔄 Generating synthetic insurance data...")
        generator = InsuranceDataGenerator(random_seed=config.random_seed)
        data = generator.generate_full_dataset(config.data.n_samples)
        
        print(f"✅ Generated {len(data)} samples with {len(data.columns)} features")
        
        # Feature engineering
        print("🔧 Creating derived features...")
        feature_engineer = InsuranceFeatureEngineer(
            categorical_features=config.data.categorical_features,
            numerical_features=config.data.numerical_features
        )
        
        data_with_features = feature_engineer.create_derived_features(data)
        feature_engineer.fit_preprocessor(data_with_features)
        
        X = feature_engineer.transform_features(data_with_features)
        y = data_with_features['insurance_premium'].values
        
        print(f"✅ Features prepared: {X.shape[1]} features, {X.shape[0]} samples")
        
        # Train model
        print("🤖 Training XGBoost model...")
        model = create_model_from_config('xgboost', config.model.hyperparameters['xgboost'])
        model.fit(X, y)
        
        print("✅ Model trained successfully")
        
        # Make predictions
        predictions = model.predict(X)
        
        # Evaluate
        print("📈 Evaluating model performance...")
        evaluator = InsuranceEvaluator()
        metrics = evaluator.calculate_regression_metrics(y, predictions)
        insurance_metrics = evaluator.calculate_insurance_metrics(y, predictions, y)
        
        print("\n📊 Performance Results:")
        print(f"  MAE: ${metrics['mae']:.2f}")
        print(f"  RMSE: ${metrics['rmse']:.2f}")
        print(f"  R²: {metrics['r2']:.3f}")
        print(f"  Gini: {insurance_metrics['gini_coefficient']:.3f}")
        print(f"  Lift at 10%: {insurance_metrics['lift_at_10']:.2f}x")
        
        # Feature importance
        if hasattr(model, 'get_feature_importance'):
            importance = model.get_feature_importance()
            if importance is not None:
                importance_df = feature_engineer.get_feature_importance_dataframe(importance)
                top_features = importance_df.head(5)
                
                print("\n🔍 Top 5 Most Important Features:")
                for _, row in top_features.iterrows():
                    print(f"  {row['feature']}: {row['importance']:.3f}")
        
        print("\n🎉 Demo completed successfully!")
        print("\n" + "=" * 60)
        print("Next steps:")
        print("1. Run 'python scripts/train.py' for full training pipeline")
        print("2. Run 'streamlit run demo/app.py' for interactive demo")
        print("3. Check 'README.md' for detailed documentation")
        print("=" * 60)
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please install required dependencies: pip install -r requirements.txt")
        return 1
        
    except Exception as e:
        print(f"❌ Error: {e}")
        logger.error(f"Demo failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
