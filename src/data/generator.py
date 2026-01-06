"""Data generation and processing for insurance pricing optimization."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class InsuranceDataGenerator:
    """Generate synthetic insurance data for pricing optimization."""
    
    def __init__(self, random_seed: int = 42):
        """Initialize the data generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def generate_customer_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """Generate synthetic customer data for insurance pricing.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with customer features
        """
        logger.info(f"Generating {n_samples} synthetic insurance customer records")
        
        # Basic demographics
        age = np.random.randint(18, 80, n_samples)
        gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.52, 0.48])
        
        # Geographic and socioeconomic factors
        regions = ['Urban', 'Suburban', 'Rural']
        region = np.random.choice(regions, n_samples, p=[0.4, 0.45, 0.15])
        
        occupations = [
            'Professional', 'Manager', 'Sales', 'Service', 'Manual', 'Student', 'Retired'
        ]
        occupation = np.random.choice(occupations, n_samples, p=[0.25, 0.15, 0.15, 0.15, 0.15, 0.05, 0.10])
        
        # Income correlated with age and occupation
        income_base = np.where(occupation == 'Professional', 80000,
                              np.where(occupation == 'Manager', 70000,
                                      np.where(occupation == 'Sales', 50000,
                                              np.where(occupation == 'Service', 35000,
                                                      np.where(occupation == 'Manual', 40000,
                                                              np.where(occupation == 'Student', 20000, 30000))))))
        
        income = np.random.normal(income_base, income_base * 0.3)
        income = np.maximum(income, 15000)  # Minimum income
        
        # Credit score (correlated with income)
        credit_score = np.random.normal(650 + (income - 50000) / 1000, 50)
        credit_score = np.clip(credit_score, 300, 850)
        
        # Health status (correlated with age)
        health_probabilities = np.where(age < 30, [0.4, 0.4, 0.15, 0.05],
                                       np.where(age < 50, [0.3, 0.4, 0.25, 0.05],
                                               np.where(age < 65, [0.2, 0.3, 0.35, 0.15],
                                                       [0.1, 0.2, 0.4, 0.3])))
        
        health_status = np.array([
            np.random.choice(['Excellent', 'Good', 'Fair', 'Poor'], p=probs)
            for probs in health_probabilities
        ])
        
        # Coverage details
        coverage_types = ['Basic', 'Standard', 'Premium', 'Comprehensive']
        coverage_type = np.random.choice(coverage_types, n_samples, p=[0.2, 0.4, 0.3, 0.1])
        
        # Coverage amount (correlated with income and age)
        base_coverage = income * np.random.uniform(2, 8, n_samples)
        base_coverage = np.where(age > 60, base_coverage * 1.5, base_coverage)
        coverage_amount = np.random.normal(base_coverage, base_coverage * 0.2)
        coverage_amount = np.maximum(coverage_amount, 50000)  # Minimum coverage
        
        # Claims history (correlated with age, health, and risk factors)
        claim_probability = np.where(health_status == 'Poor', 0.3,
                                   np.where(health_status == 'Fair', 0.2,
                                           np.where(health_status == 'Good', 0.1, 0.05)))
        
        claim_probability += np.where(age > 60, 0.1, 0)
        claim_probability += np.where(occupation == 'Manual', 0.05, 0)
        
        previous_claims = np.random.poisson(claim_probability * 5, n_samples)  # Claims over 5 years
        previous_claims = np.minimum(previous_claims, 10)  # Cap at 10 claims
        
        # Risk factors
        smoking = np.random.choice([True, False], n_samples, p=[0.15, 0.85])
        driving_record = np.random.choice(['Clean', 'Minor', 'Major'], n_samples, p=[0.7, 0.25, 0.05])
        
        # Generate timestamps (simulate data over time)
        start_date = datetime(2020, 1, 1)
        end_date = datetime(2023, 12, 31)
        timestamps = pd.date_range(start_date, end_date, periods=n_samples)
        
        # Create DataFrame
        data = pd.DataFrame({
            'customer_id': range(n_samples),
            'timestamp': timestamps,
            'age': age,
            'gender': gender,
            'region': region,
            'occupation': occupation,
            'income': income,
            'credit_score': credit_score,
            'health_status': health_status,
            'coverage_type': coverage_type,
            'coverage_amount': coverage_amount,
            'previous_claims': previous_claims,
            'smoking': smoking,
            'driving_record': driving_record
        })
        
        return data
    
    def generate_premium_data(self, customer_data: pd.DataFrame) -> pd.DataFrame:
        """Generate realistic insurance premiums based on customer features.
        
        Args:
            customer_data: Customer feature data
            
        Returns:
            DataFrame with premium calculations
        """
        logger.info("Generating insurance premiums based on customer features")
        
        # Base premium calculation (simplified actuarial model)
        base_premium = customer_data['coverage_amount'] * 0.01  # 1% of coverage as base
        
        # Age factor
        age_factor = np.where(customer_data['age'] < 25, 1.5,
                             np.where(customer_data['age'] < 30, 1.2,
                                     np.where(customer_data['age'] < 50, 1.0,
                                             np.where(customer_data['age'] < 65, 1.3, 2.0))))
        
        # Health factor
        health_factor = np.where(customer_data['health_status'] == 'Excellent', 0.8,
                                np.where(customer_data['health_status'] == 'Good', 1.0,
                                        np.where(customer_data['health_status'] == 'Fair', 1.3, 1.8)))
        
        # Claims factor
        claims_factor = 1 + (customer_data['previous_claims'] * 0.2)
        
        # Coverage type factor
        coverage_factor = np.where(customer_data['coverage_type'] == 'Basic', 0.7,
                                  np.where(customer_data['coverage_type'] == 'Standard', 1.0,
                                          np.where(customer_data['coverage_type'] == 'Premium', 1.4, 2.0)))
        
        # Risk factors
        smoking_factor = np.where(customer_data['smoking'], 1.5, 1.0)
        driving_factor = np.where(customer_data['driving_record'] == 'Clean', 1.0,
                                 np.where(customer_data['driving_record'] == 'Minor', 1.2, 1.8))
        
        # Regional factor
        regional_factor = np.where(customer_data['region'] == 'Urban', 1.2,
                                  np.where(customer_data['region'] == 'Suburban', 1.0, 0.8))
        
        # Calculate final premium
        premium = (base_premium * age_factor * health_factor * claims_factor * 
                  coverage_factor * smoking_factor * driving_factor * regional_factor)
        
        # Add some randomness and market factors
        market_factor = np.random.normal(1.0, 0.1, len(customer_data))
        premium = premium * market_factor
        
        # Ensure minimum premium
        premium = np.maximum(premium, 200)
        
        # Add profit margin and administrative costs
        premium = premium * 1.15  # 15% margin
        
        return customer_data.assign(insurance_premium=premium)
    
    def generate_full_dataset(self, n_samples: int = 10000) -> pd.DataFrame:
        """Generate complete insurance dataset.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            Complete dataset with features and target
        """
        customer_data = self.generate_customer_data(n_samples)
        full_data = self.generate_premium_data(customer_data)
        
        logger.info(f"Generated dataset with {len(full_data)} samples and {len(full_data.columns)} features")
        return full_data


def create_time_based_splits(
    data: pd.DataFrame,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create time-based train/test splits.
    
    Args:
        data: Input DataFrame with timestamp column
        train_start: Training start date
        train_end: Training end date
        test_start: Test start date
        test_end: Test end date
        
    Returns:
        Tuple of (train_data, test_data)
    """
    train_mask = (data['timestamp'] >= train_start) & (data['timestamp'] <= train_end)
    test_mask = (data['timestamp'] >= test_start) & (data['timestamp'] <= test_end)
    
    train_data = data[train_mask].copy()
    test_data = data[test_mask].copy()
    
    logger.info(f"Train set: {len(train_data)} samples")
    logger.info(f"Test set: {len(test_data)} samples")
    
    return train_data, test_data


def save_data(data: pd.DataFrame, filepath: str) -> None:
    """Save data to file.
    
    Args:
        data: DataFrame to save
        filepath: Path to save file
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    if filepath.endswith('.parquet'):
        data.to_parquet(filepath, index=False)
    elif filepath.endswith('.csv'):
        data.to_csv(filepath, index=False)
    else:
        raise ValueError("Unsupported file format. Use .csv or .parquet")
    
    logger.info(f"Data saved to {filepath}")


def load_data(filepath: str) -> pd.DataFrame:
    """Load data from file.
    
    Args:
        filepath: Path to data file
        
    Returns:
        Loaded DataFrame
    """
    if filepath.endswith('.parquet'):
        data = pd.read_parquet(filepath)
    elif filepath.endswith('.csv'):
        data = pd.read_csv(filepath)
    else:
        raise ValueError("Unsupported file format. Use .csv or .parquet")
    
    logger.info(f"Data loaded from {filepath}: {len(data)} samples")
    return data
