"""Feature engineering for insurance pricing optimization."""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Any
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import logging

logger = logging.getLogger(__name__)


class InsuranceFeatureEngineer:
    """Feature engineering for insurance pricing models."""
    
    def __init__(self, categorical_features: List[str], numerical_features: List[str]):
        """Initialize feature engineer.
        
        Args:
            categorical_features: List of categorical feature names
            numerical_features: List of numerical feature names
        """
        self.categorical_features = categorical_features
        self.numerical_features = numerical_features
        self.preprocessor = None
        self.feature_names = None
        
    def create_derived_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create derived features for insurance pricing.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with additional derived features
        """
        logger.info("Creating derived features")
        
        df = data.copy()
        
        # Age-based features
        df['age_group'] = pd.cut(df['age'], bins=[0, 25, 35, 50, 65, 100], 
                                labels=['Young', 'Adult', 'Middle', 'Senior', 'Elderly'])
        
        # Income-based features
        df['income_per_coverage'] = df['income'] / df['coverage_amount']
        df['income_group'] = pd.cut(df['income'], bins=5, labels=['Low', 'Lower-Mid', 'Mid', 'Upper-Mid', 'High'])
        
        # Risk score (composite)
        risk_factors = []
        
        # Age risk
        age_risk = np.where(df['age'] < 25, 2, 
                           np.where(df['age'] < 35, 1,
                                   np.where(df['age'] < 50, 0,
                                           np.where(df['age'] < 65, 1, 2))))
        risk_factors.append(age_risk)
        
        # Health risk
        health_risk = np.where(df['health_status'] == 'Excellent', 0,
                              np.where(df['health_status'] == 'Good', 1,
                                      np.where(df['health_status'] == 'Fair', 2, 3)))
        risk_factors.append(health_risk)
        
        # Claims risk
        claims_risk = np.minimum(df['previous_claims'], 5)  # Cap at 5
        risk_factors.append(claims_risk)
        
        # Smoking risk
        smoking_risk = np.where(df['smoking'], 2, 0)
        risk_factors.append(smoking_risk)
        
        # Driving risk
        driving_risk = np.where(df['driving_record'] == 'Clean', 0,
                               np.where(df['driving_record'] == 'Minor', 1, 3))
        risk_factors.append(driving_risk)
        
        # Calculate composite risk score
        df['risk_score'] = np.sum(risk_factors, axis=0)
        
        # Coverage adequacy (income vs coverage)
        df['coverage_adequacy'] = df['coverage_amount'] / (df['income'] * 5)  # 5x income rule
        
        # Credit score categories
        df['credit_category'] = pd.cut(df['credit_score'], 
                                      bins=[0, 580, 670, 740, 850],
                                      labels=['Poor', 'Fair', 'Good', 'Excellent'])
        
        # Regional risk (simplified)
        regional_risk = np.where(df['region'] == 'Urban', 1.2,
                                np.where(df['region'] == 'Suburban', 1.0, 0.8))
        df['regional_risk_factor'] = regional_risk
        
        # Occupation risk
        occupation_risk = np.where(df['occupation'].isin(['Professional', 'Manager']), 0.8,
                                  np.where(df['occupation'].isin(['Sales', 'Service']), 1.0,
                                          np.where(df['occupation'] == 'Manual', 1.3, 1.1)))
        df['occupation_risk_factor'] = occupation_risk
        
        # Interaction features
        df['age_health_interaction'] = df['age'] * health_risk
        df['income_claims_interaction'] = df['income'] / (df['previous_claims'] + 1)
        
        # Time-based features (if timestamp available)
        if 'timestamp' in df.columns:
            df['year'] = df['timestamp'].dt.year
            df['month'] = df['timestamp'].dt.month
            df['quarter'] = df['timestamp'].dt.quarter
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            
            # Seasonal patterns
            df['is_peak_season'] = df['month'].isin([1, 2, 3, 11, 12])  # Winter months
        
        logger.info(f"Created {len(df.columns) - len(data.columns)} derived features")
        return df
    
    def fit_preprocessor(self, data: pd.DataFrame) -> None:
        """Fit the preprocessing pipeline.
        
        Args:
            data: Training data for fitting preprocessor
        """
        logger.info("Fitting preprocessing pipeline")
        
        # Create preprocessing pipeline
        categorical_transformer = Pipeline([
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        numerical_transformer = Pipeline([
            ('scaler', StandardScaler())
        ])
        
        # Combine transformers
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('cat', categorical_transformer, self.categorical_features),
                ('num', numerical_transformer, self.numerical_features)
            ],
            remainder='passthrough'
        )
        
        # Fit the preprocessor
        self.preprocessor.fit(data)
        
        # Get feature names
        self._get_feature_names(data)
        
        logger.info(f"Preprocessor fitted with {len(self.feature_names)} features")
    
    def transform_features(self, data: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted preprocessor.
        
        Args:
            data: Data to transform
            
        Returns:
            Transformed feature array
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit_preprocessor first.")
        
        return self.preprocessor.transform(data)
    
    def _get_feature_names(self, data: pd.DataFrame) -> None:
        """Get feature names after preprocessing."""
        feature_names = []
        
        # Categorical features (one-hot encoded)
        for feature in self.categorical_features:
            if feature in data.columns:
                unique_values = data[feature].unique()
                for value in unique_values:
                    feature_names.append(f"{feature}_{value}")
        
        # Numerical features
        feature_names.extend(self.numerical_features)
        
        # Remaining features
        remaining_features = [col for col in data.columns 
                             if col not in self.categorical_features + self.numerical_features
                             and col != 'insurance_premium' and col != 'customer_id']
        feature_names.extend(remaining_features)
        
        self.feature_names = feature_names
    
    def get_feature_importance_dataframe(self, importance_scores: np.ndarray) -> pd.DataFrame:
        """Create DataFrame with feature importance scores.
        
        Args:
            importance_scores: Feature importance scores
            
        Returns:
            DataFrame with feature names and importance scores
        """
        if self.feature_names is None:
            raise ValueError("Feature names not available. Fit preprocessor first.")
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)


def create_feature_groups() -> Dict[str, List[str]]:
    """Define feature groups for analysis.
    
    Returns:
        Dictionary mapping group names to feature lists
    """
    return {
        'demographics': ['age', 'gender', 'region', 'occupation'],
        'financial': ['income', 'credit_score', 'coverage_amount'],
        'health': ['health_status', 'smoking'],
        'risk': ['previous_claims', 'driving_record', 'risk_score'],
        'derived': ['age_group', 'income_group', 'credit_category', 'risk_score'],
        'interactions': ['age_health_interaction', 'income_claims_interaction']
    }


def calculate_feature_correlations(data: pd.DataFrame, target_col: str = 'insurance_premium') -> pd.DataFrame:
    """Calculate correlations between features and target.
    
    Args:
        data: Input DataFrame
        target_col: Target column name
        
    Returns:
        DataFrame with correlation scores
    """
    # Select only numerical columns
    numerical_cols = data.select_dtypes(include=[np.number]).columns
    numerical_cols = [col for col in numerical_cols if col != target_col]
    
    correlations = data[numerical_cols].corrwith(data[target_col]).abs().sort_values(ascending=False)
    
    return pd.DataFrame({
        'feature': correlations.index,
        'correlation': correlations.values
    })


def detect_feature_drift(train_data: pd.DataFrame, test_data: pd.DataFrame, 
                        features: List[str]) -> Dict[str, float]:
    """Detect feature drift between train and test sets.
    
    Args:
        train_data: Training data
        test_data: Test data
        features: List of features to check
        
    Returns:
        Dictionary with drift scores for each feature
    """
    drift_scores = {}
    
    for feature in features:
        if feature in train_data.columns and feature in test_data.columns:
            train_mean = train_data[feature].mean()
            test_mean = test_data[feature].mean()
            
            # Calculate drift as relative change
            drift = abs(test_mean - train_mean) / train_mean if train_mean != 0 else 0
            drift_scores[feature] = drift
    
    return drift_scores
