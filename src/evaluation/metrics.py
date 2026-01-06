"""Evaluation metrics and backtesting for insurance pricing models."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import logging

logger = logging.getLogger(__name__)


class InsuranceEvaluator:
    """Comprehensive evaluation for insurance pricing models."""
    
    def __init__(self, confidence_levels: List[float] = [0.95, 0.99]):
        """Initialize evaluator.
        
        Args:
            confidence_levels: Confidence levels for risk metrics
        """
        self.confidence_levels = confidence_levels
    
    def calculate_regression_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate standard regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of regression metrics
        """
        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mape': self._calculate_mape(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'adjusted_r2': self._calculate_adjusted_r2(y_true, y_pred, len(y_true))
        }
        
        return metrics
    
    def calculate_insurance_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                  premiums: np.ndarray) -> Dict[str, float]:
        """Calculate insurance-specific metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            premiums: Premium amounts
            
        Returns:
            Dictionary of insurance metrics
        """
        metrics = {
            'gini_coefficient': self._calculate_gini_coefficient(y_true, y_pred),
            'lift_at_10': self._calculate_lift_at_percentile(y_true, y_pred, 0.1),
            'lift_at_20': self._calculate_lift_at_percentile(y_true, y_pred, 0.2),
            'profit_margin': self._calculate_profit_margin(y_true, y_pred, premiums),
            'loss_ratio': self._calculate_loss_ratio(y_true, y_pred, premiums),
            'calibration_error': self._calculate_calibration_error(y_true, y_pred)
        }
        
        return metrics
    
    def calculate_risk_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate risk metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of risk metrics
        """
        metrics = {}
        
        for conf_level in self.confidence_levels:
            alpha = 1 - conf_level
            var = np.percentile(y_true - y_pred, alpha * 100)
            es = np.mean(y_true[y_true - y_pred <= var] - y_pred[y_true - y_pred <= var])
            
            metrics[f'var_{int(conf_level*100)}'] = var
            metrics[f'es_{int(conf_level*100)}'] = es
        
        # Additional risk metrics
        metrics['max_error'] = np.max(np.abs(y_true - y_pred))
        metrics['error_std'] = np.std(y_true - y_pred)
        metrics['error_skewness'] = self._calculate_skewness(y_true - y_pred)
        metrics['error_kurtosis'] = self._calculate_kurtosis(y_true - y_pred)
        
        return metrics
    
    def create_lift_curve(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Create lift curve for model evaluation.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            n_bins: Number of bins for lift curve
            
        Returns:
            Tuple of (percentiles, lift_values)
        """
        # Sort by predicted values
        sorted_indices = np.argsort(y_pred)[::-1]
        sorted_true = y_true[sorted_indices]
        
        # Calculate cumulative lift
        n_samples = len(sorted_true)
        bin_size = n_samples // n_bins
        
        percentiles = []
        lift_values = []
        
        for i in range(n_bins):
            start_idx = i * bin_size
            end_idx = min((i + 1) * bin_size, n_samples)
            
            bin_true = sorted_true[start_idx:end_idx]
            bin_mean = np.mean(bin_true)
            overall_mean = np.mean(y_true)
            
            percentile = (i + 1) / n_bins
            lift = bin_mean / overall_mean if overall_mean > 0 else 0
            
            percentiles.append(percentile)
            lift_values.append(lift)
        
        return np.array(percentiles), np.array(lift_values)
    
    def create_calibration_plot(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Create calibration plot data.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            n_bins: Number of bins for calibration
            
        Returns:
            Tuple of (predicted_means, actual_means)
        """
        # Create bins based on predicted values
        bin_edges = np.linspace(y_pred.min(), y_pred.max(), n_bins + 1)
        bin_indices = np.digitize(y_pred, bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        predicted_means = []
        actual_means = []
        
        for i in range(n_bins):
            mask = bin_indices == i
            if np.sum(mask) > 0:
                predicted_means.append(np.mean(y_pred[mask]))
                actual_means.append(np.mean(y_true[mask]))
        
        return np.array(predicted_means), np.array(actual_means)
    
    def cross_validate_time_series(self, model, X: np.ndarray, y: np.ndarray, 
                                  cv_folds: int = 5) -> Dict[str, List[float]]:
        """Perform time series cross-validation.
        
        Args:
            model: Model to validate
            X: Features
            y: Targets
            cv_folds: Number of CV folds
            
        Returns:
            Dictionary of CV scores
        """
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        cv_scores = {
            'mae': [],
            'rmse': [],
            'r2': [],
            'gini': []
        }
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Fit model
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            # Calculate metrics
            cv_scores['mae'].append(mean_absolute_error(y_val, y_pred))
            cv_scores['rmse'].append(np.sqrt(mean_squared_error(y_val, y_pred)))
            cv_scores['r2'].append(r2_score(y_val, y_pred))
            cv_scores['gini'].append(self._calculate_gini_coefficient(y_val, y_pred))
        
        return cv_scores
    
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error."""
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    def _calculate_adjusted_r2(self, y_true: np.ndarray, y_pred: np.ndarray, n: int, p: int = None) -> float:
        """Calculate adjusted R-squared."""
        r2 = r2_score(y_true, y_pred)
        if p is None:
            p = len(y_true)  # Assume all features are used
        return 1 - (1 - r2) * (n - 1) / (n - p - 1)
    
    def _calculate_gini_coefficient(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Gini coefficient."""
        # Sort by predicted values
        sorted_indices = np.argsort(y_pred)[::-1]
        sorted_true = y_true[sorted_indices]
        
        # Calculate cumulative sums
        n = len(sorted_true)
        cumsum_true = np.cumsum(sorted_true)
        
        # Calculate Gini
        gini = (2 * np.sum(cumsum_true * np.arange(1, n + 1))) / (n * np.sum(sorted_true)) - (n + 1) / n
        
        return gini
    
    def _calculate_lift_at_percentile(self, y_true: np.ndarray, y_pred: np.ndarray, percentile: float) -> float:
        """Calculate lift at given percentile."""
        threshold = np.percentile(y_pred, (1 - percentile) * 100)
        top_indices = y_pred >= threshold
        
        if np.sum(top_indices) == 0:
            return 0.0
        
        top_true_mean = np.mean(y_true[top_indices])
        overall_mean = np.mean(y_true)
        
        return top_true_mean / overall_mean if overall_mean > 0 else 0.0
    
    def _calculate_profit_margin(self, y_true: np.ndarray, y_pred: np.ndarray, premiums: np.ndarray) -> float:
        """Calculate profit margin."""
        # Simplified profit calculation: premiums - predicted losses
        predicted_profit = premiums - y_pred
        actual_profit = premiums - y_true
        
        return np.mean(predicted_profit) / np.mean(premiums) * 100
    
    def _calculate_loss_ratio(self, y_true: np.ndarray, y_pred: np.ndarray, premiums: np.ndarray) -> float:
        """Calculate loss ratio."""
        predicted_loss_ratio = np.mean(y_pred) / np.mean(premiums)
        actual_loss_ratio = np.mean(y_true) / np.mean(premiums)
        
        return abs(predicted_loss_ratio - actual_loss_ratio) * 100
    
    def _calculate_calibration_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate calibration error."""
        pred_means, actual_means = self.create_calibration_plot(y_true, y_pred)
        return np.mean(np.abs(pred_means - actual_means))
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness."""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 3)
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis."""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 4) - 3


class InsuranceBacktester:
    """Backtesting framework for insurance pricing strategies."""
    
    def __init__(self, initial_capital: float = 1000000):
        """Initialize backtester.
        
        Args:
            initial_capital: Initial capital for backtesting
        """
        self.initial_capital = initial_capital
        self.results = None
    
    def run_backtest(self, data: pd.DataFrame, model_predictions: np.ndarray,
                    actual_losses: np.ndarray, premiums: np.ndarray) -> Dict[str, Any]:
        """Run backtest simulation.
        
        Args:
            data: Historical data
            model_predictions: Model predictions
            actual_losses: Actual losses
            premiums: Premium amounts
            
        Returns:
            Backtest results
        """
        logger.info("Running insurance pricing backtest")
        
        # Initialize tracking variables
        capital = self.initial_capital
        portfolio_value = []
        cumulative_pnl = []
        trades = []
        
        for i in range(len(data)):
            # Calculate position size based on risk management
            position_size = self._calculate_position_size(capital, premiums[i], model_predictions[i])
            
            # Calculate P&L for this trade
            premium_received = premiums[i] * position_size
            actual_loss = actual_losses[i] * position_size
            net_pnl = premium_received - actual_loss
            
            # Update capital
            capital += net_pnl
            
            # Record trade
            trade = {
                'timestamp': data.iloc[i]['timestamp'] if 'timestamp' in data.columns else i,
                'premium': premium_received,
                'loss': actual_loss,
                'pnl': net_pnl,
                'capital': capital,
                'position_size': position_size
            }
            trades.append(trade)
            
            portfolio_value.append(capital)
            cumulative_pnl.append(net_pnl)
        
        # Calculate performance metrics
        results = self._calculate_performance_metrics(portfolio_value, cumulative_pnl, trades)
        
        self.results = {
            'portfolio_value': portfolio_value,
            'cumulative_pnl': cumulative_pnl,
            'trades': trades,
            'performance_metrics': results
        }
        
        return self.results
    
    def _calculate_position_size(self, capital: float, premium: float, predicted_loss: float) -> float:
        """Calculate position size based on risk management."""
        # Kelly criterion-inspired position sizing
        win_prob = 0.7  # Assume 70% win rate
        avg_win = premium * 0.1  # 10% profit margin
        avg_loss = predicted_loss
        
        kelly_fraction = (win_prob * avg_win - (1 - win_prob) * avg_loss) / avg_win
        kelly_fraction = max(0, min(kelly_fraction, 0.25))  # Cap at 25%
        
        return kelly_fraction * capital / premium
    
    def _calculate_performance_metrics(self, portfolio_value: List[float], 
                                     cumulative_pnl: List[float], 
                                     trades: List[Dict]) -> Dict[str, float]:
        """Calculate backtest performance metrics."""
        portfolio_array = np.array(portfolio_value)
        pnl_array = np.array(cumulative_pnl)
        
        # Basic metrics
        total_return = (portfolio_array[-1] - portfolio_array[0]) / portfolio_array[0]
        annualized_return = (1 + total_return) ** (252 / len(portfolio_array)) - 1
        
        # Risk metrics
        returns = np.diff(portfolio_array) / portfolio_array[:-1]
        volatility = np.std(returns) * np.sqrt(252)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
        
        # Drawdown
        peak = np.maximum.accumulate(portfolio_array)
        drawdown = (portfolio_array - peak) / peak
        max_drawdown = np.min(drawdown)
        
        # Trade statistics
        trade_pnls = [trade['pnl'] for trade in trades]
        win_rate = len([pnl for pnl in trade_pnls if pnl > 0]) / len(trade_pnls)
        avg_trade_pnl = np.mean(trade_pnls)
        
        return {
            'total_return': total_return * 100,
            'annualized_return': annualized_return * 100,
            'volatility': volatility * 100,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown * 100,
            'win_rate': win_rate * 100,
            'avg_trade_pnl': avg_trade_pnl,
            'total_trades': len(trades)
        }
    
    def plot_results(self, save_path: Optional[str] = None) -> None:
        """Plot backtest results."""
        if self.results is None:
            raise ValueError("No backtest results available. Run backtest first.")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Portfolio value
        axes[0, 0].plot(self.results['portfolio_value'])
        axes[0, 0].set_title('Portfolio Value Over Time')
        axes[0, 0].set_ylabel('Portfolio Value ($)')
        
        # Cumulative P&L
        axes[0, 1].plot(self.results['cumulative_pnl'])
        axes[0, 1].set_title('Cumulative P&L')
        axes[0, 1].set_ylabel('Cumulative P&L ($)')
        
        # Drawdown
        portfolio_array = np.array(self.results['portfolio_value'])
        peak = np.maximum.accumulate(portfolio_array)
        drawdown = (portfolio_array - peak) / peak
        axes[1, 0].fill_between(range(len(drawdown)), drawdown, 0, alpha=0.3, color='red')
        axes[1, 0].set_title('Drawdown')
        axes[1, 0].set_ylabel('Drawdown (%)')
        
        # Trade P&L distribution
        trade_pnls = [trade['pnl'] for trade in self.results['trades']]
        axes[1, 1].hist(trade_pnls, bins=50, alpha=0.7)
        axes[1, 1].set_title('Trade P&L Distribution')
        axes[1, 1].set_xlabel('P&L ($)')
        axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
