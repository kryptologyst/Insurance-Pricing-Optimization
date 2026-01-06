# Insurance Pricing Optimization - Research Demo

**DISCLAIMER: This is a research demonstration only. Not intended for investment advice or actual insurance pricing decisions. Results may be inaccurate and should not be used for real-world insurance pricing. This project is for educational and research purposes only.**

## Overview

This project demonstrates modern machine learning techniques for insurance pricing optimization using synthetic data. It showcases advanced modeling approaches, insurance-specific evaluation metrics, and comprehensive risk management frameworks suitable for research and educational purposes.

## Features

- **Advanced ML Models**: XGBoost, LightGBM, Neural Networks, and Ensemble methods
- **Insurance-Specific Metrics**: Gini coefficient, lift curves, calibration analysis
- **Risk Management**: VaR, ES, drawdown analysis, and regulatory compliance
- **Interactive Demo**: Streamlit application for model exploration
- **Comprehensive Evaluation**: Time-series cross-validation and backtesting
- **Feature Engineering**: Automated feature creation and importance analysis
- **Reproducible Research**: Deterministic seeding and configuration management

## Project Structure

```
insurance-pricing-optimization/
├── src/                          # Source code
│   ├── data/                     # Data generation and processing
│   ├── features/                 # Feature engineering
│   ├── models/                   # ML models
│   ├── evaluation/               # Metrics and backtesting
│   └── utils/                    # Utilities and configuration
├── configs/                      # Configuration files
├── scripts/                      # Training and evaluation scripts
├── demo/                         # Streamlit demo application
├── tests/                        # Unit tests
├── assets/                       # Output artifacts
│   ├── models/                   # Trained models
│   ├── plots/                    # Visualizations
│   └── results/                  # Evaluation results
├── data/                         # Data storage
│   ├── raw/                      # Raw data
│   └── processed/                # Processed data
├── requirements.txt              # Python dependencies
├── pyproject.toml               # Project configuration
└── README.md                     # This file
```

## Installation

### Prerequisites

- Python 3.10 or higher
- pip or conda package manager

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Insurance-Pricing-Optimization.git
   cd Insurance-Pricing-Optimization
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install development dependencies** (optional):
   ```bash
   pip install -e .
   ```

## Quick Start

### 1. Generate Data and Train Models

```bash
python scripts/train.py --n-samples 10000 --model-type xgboost
```

### 2. Run Interactive Demo

```bash
streamlit run demo/app.py
```

### 3. View Results

The training script will generate:
- Model performance metrics in `assets/model_results.csv`
- Visualizations in `assets/plots/`
- Trained models in `assets/models/`

## Usage Examples

### Basic Training

```python
from src.utils.config import Config
from src.data.generator import InsuranceDataGenerator
from src.models.insurance_models import create_model_from_config

# Load configuration
config = Config()

# Generate data
generator = InsuranceDataGenerator(random_seed=42)
data = generator.generate_full_dataset(10000)

# Train model
model = create_model_from_config('xgboost', config.model.hyperparameters['xgboost'])
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)
```

### Custom Configuration

```python
from src.utils.config import Config, save_config

# Create custom configuration
config = Config()
config.data.n_samples = 50000
config.model.model_type = 'neural_network'
config.model.hyperparameters['neural_network']['epochs'] = 200

# Save configuration
save_config(config, 'configs/custom_config.yaml')
```

### Model Evaluation

```python
from src.evaluation.metrics import InsuranceEvaluator

evaluator = InsuranceEvaluator()
metrics = evaluator.calculate_regression_metrics(y_true, y_pred)
insurance_metrics = evaluator.calculate_insurance_metrics(y_true, y_pred, premiums)
```

## Configuration

The project uses a flexible configuration system. Key configuration options:

### Data Configuration
- `n_samples`: Number of synthetic samples to generate
- `categorical_features`: List of categorical feature names
- `numerical_features`: List of numerical feature names
- Time-based split dates for train/test

### Model Configuration
- `model_type`: Model to use (linear, xgboost, lightgbm, neural_network)
- `cv_folds`: Number of cross-validation folds
- `hyperparameters`: Model-specific parameters

### Evaluation Configuration
- `regression_metrics`: Standard ML metrics
- `insurance_metrics`: Insurance-specific metrics
- `confidence_levels`: Risk metric confidence levels

## Models

### Linear Models
- **Linear Regression**: Baseline model
- **Ridge Regression**: L2 regularization
- **Lasso Regression**: L1 regularization
- **Elastic Net**: Combined L1/L2 regularization

### Tree-Based Models
- **XGBoost**: Gradient boosting with advanced features
- **LightGBM**: Fast gradient boosting
- **Random Forest**: Ensemble of decision trees
- **Gradient Boosting**: Traditional gradient boosting

### Neural Networks
- **Multi-layer Perceptron**: Deep neural network
- **Dropout Regularization**: Prevents overfitting
- **Early Stopping**: Automatic training termination

### Ensemble Methods
- **Weighted Averaging**: Combines multiple models
- **Stacking**: Meta-learning approach

## Evaluation Metrics

### Standard Regression Metrics
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Square Error
- **R²**: Coefficient of Determination
- **MAPE**: Mean Absolute Percentage Error

### Insurance-Specific Metrics
- **Gini Coefficient**: Model discrimination ability
- **Lift Curves**: Performance at different percentiles
- **Calibration Error**: Prediction reliability
- **Profit Margin**: Business impact assessment
- **Loss Ratio**: Actuarial accuracy

### Risk Metrics
- **VaR**: Value at Risk at different confidence levels
- **ES**: Expected Shortfall
- **Maximum Drawdown**: Worst-case scenario
- **Sharpe Ratio**: Risk-adjusted returns

## Interactive Demo

The Streamlit demo provides:

1. **Premium Calculator**: Interactive tool to explore how different factors affect premium predictions
2. **Model Analysis**: Visualizations of model performance and predictions
3. **Performance Metrics**: Comprehensive evaluation metrics and charts
4. **Feature Insights**: Feature importance and correlation analysis

### Running the Demo

```bash
streamlit run demo/app.py
```

The demo will be available at `http://localhost:8501`

## Data Schema

### Customer Features
- **Demographics**: age, gender, region, occupation
- **Financial**: income, credit_score
- **Health**: health_status, smoking
- **Insurance**: coverage_type, coverage_amount, previous_claims
- **Risk Factors**: driving_record, risk_score

### Generated Features
- **Age Groups**: Categorical age ranges
- **Income Groups**: Income quintiles
- **Risk Score**: Composite risk assessment
- **Coverage Adequacy**: Income-to-coverage ratio
- **Interaction Terms**: Feature combinations

## Backtesting

The project includes a comprehensive backtesting framework:

- **Time-series Validation**: Proper temporal splits
- **Risk Management**: Position sizing and drawdown control
- **Performance Metrics**: Sharpe ratio, max drawdown, win rate
- **Visualization**: Equity curves and trade analysis

## Risk Management

### Regulatory Compliance
- **Fairness Constraints**: Prevent discriminatory pricing
- **Rate Limits**: Maximum premium increases/decreases
- **Model Monitoring**: Drift detection and performance tracking

### Model Governance
- **Audit Trail**: Complete model versioning
- **Feature Validation**: Data quality checks
- **Performance Monitoring**: Ongoing model assessment

## Development

### Code Quality
- **Type Hints**: Full type annotation
- **Documentation**: Google/NumPy style docstrings
- **Formatting**: Black code formatting
- **Linting**: Ruff static analysis

### Testing
```bash
pytest tests/
```

### Pre-commit Hooks
```bash
pre-commit install
pre-commit run --all-files
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{insurance_pricing_optimization,
  title={Insurance Pricing Optimization - Research Demo},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Insurance-Pricing-Optimization}
}
```

## Support

For questions or issues:
- Create an issue on GitHub
- Check the documentation
- Review the demo application

## Disclaimer

**IMPORTANT**: This project is for research and educational purposes only. It is not intended for:
- Actual insurance pricing decisions
- Investment advice
- Commercial use without proper validation
- Regulatory compliance without review

The models and results may be inaccurate and should not be used for real-world insurance pricing decisions. Always consult with qualified professionals for actual insurance and financial decisions.

---

**Last Updated**: December 2024
**Version**: 1.0.0
# Insurance-Pricing-Optimization
