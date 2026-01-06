"""Streamlit demo for insurance pricing optimization.

This interactive demo allows users to explore the insurance pricing model
and understand how different factors affect premium predictions.

DISCLAIMER: This is a research demonstration only. Not intended for investment advice.
Results may be inaccurate and should not be used for actual insurance pricing decisions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path
import joblib
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.config import Config
from data.generator import InsuranceDataGenerator
from features.engineering import InsuranceFeatureEngineer
from models.insurance_models import create_model_from_config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Insurance Pricing Optimization Demo",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        margin: 0.5rem 0;
    }
    .feature-importance {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #c3e6c3;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🏥 Insurance Pricing Optimization Demo</h1>', unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    <h4>⚠️ IMPORTANT DISCLAIMER</h4>
    <p><strong>This is a research demonstration only.</strong> Not intended for investment advice or actual insurance pricing decisions. 
    Results may be inaccurate and should not be used for real-world insurance pricing. This demo is for educational and research purposes only.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🎛️ Model Controls")

# Model selection
model_type = st.sidebar.selectbox(
    "Select Model Type",
    ["xgboost", "lightgbm", "linear", "neural_network"],
    index=0,
    help="Choose the machine learning model for premium prediction"
)

# Load model (simplified - in production, you'd load from saved models)
@st.cache_data
def load_demo_model(model_type: str):
    """Load demo model for the selected type."""
    try:
        # Create a simple model for demo purposes
        config = {
            'model_type': model_type,
            'random_seed': 42
        }
        
        if model_type in ['xgboost', 'lightgbm']:
            config.update({
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42
            })
        elif model_type == 'neural_network':
            config.update({
                'hidden_layers': [64, 32],
                'dropout_rate': 0.2,
                'learning_rate': 0.001
            })
        
        model = create_model_from_config(model_type, config)
        
        # Generate demo data and fit model
        generator = InsuranceDataGenerator(random_seed=42)
        demo_data = generator.generate_full_dataset(1000)
        
        feature_engineer = InsuranceFeatureEngineer(
            categorical_features=['health_status', 'coverage_type', 'region', 'occupation'],
            numerical_features=['age', 'coverage_amount', 'previous_claims', 'income', 'credit_score']
        )
        
        data_with_features = feature_engineer.create_derived_features(demo_data)
        feature_engineer.fit_preprocessor(data_with_features)
        
        X = feature_engineer.transform_features(data_with_features)
        y = data_with_features['insurance_premium'].values
        
        model.fit(X, y)
        
        return model, feature_engineer, demo_data
        
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

model, feature_engineer, demo_data = load_demo_model(model_type)

if model is None:
    st.error("Failed to load model. Please try again.")
    st.stop()

# Main content tabs
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Premium Calculator", "📊 Model Analysis", "📈 Performance Metrics", "🔍 Feature Insights"])

with tab1:
    st.header("Insurance Premium Calculator")
    st.markdown("Adjust the parameters below to see how they affect the predicted insurance premium.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer Demographics")
        
        age = st.slider("Age", 18, 80, 35, help="Customer's age")
        gender = st.selectbox("Gender", ["Male", "Female"])
        region = st.selectbox("Region", ["Urban", "Suburban", "Rural"])
        occupation = st.selectbox("Occupation", 
                                ["Professional", "Manager", "Sales", "Service", "Manual", "Student", "Retired"])
        
        income = st.number_input("Annual Income ($)", 15000, 200000, 50000, step=1000)
        credit_score = st.slider("Credit Score", 300, 850, 650)
    
    with col2:
        st.subheader("Insurance Details")
        
        health_status = st.selectbox("Health Status", ["Excellent", "Good", "Fair", "Poor"])
        coverage_type = st.selectbox("Coverage Type", ["Basic", "Standard", "Premium", "Comprehensive"])
        coverage_amount = st.number_input("Coverage Amount ($)", 50000, 1000000, 100000, step=10000)
        previous_claims = st.slider("Previous Claims (5 years)", 0, 10, 0)
        
        smoking = st.checkbox("Smoking Status", help="Check if customer is a smoker")
        driving_record = st.selectbox("Driving Record", ["Clean", "Minor", "Major"])
    
    # Create input data
    input_data = pd.DataFrame({
        'age': [age],
        'gender': [gender],
        'region': [region],
        'occupation': [occupation],
        'income': [income],
        'credit_score': [credit_score],
        'health_status': [health_status],
        'coverage_type': [coverage_type],
        'coverage_amount': [coverage_amount],
        'previous_claims': [previous_claims],
        'smoking': [smoking],
        'driving_record': [driving_record]
    })
    
    # Add timestamp for consistency
    input_data['timestamp'] = pd.Timestamp.now()
    
    # Process features
    input_with_features = feature_engineer.create_derived_features(input_data)
    X_input = feature_engineer.transform_features(input_with_features)
    
    # Make prediction
    predicted_premium = model.predict(X_input)[0]
    
    # Display result
    st.markdown("---")
    st.markdown(f"""
    <div class="metric-card">
        <h3>💰 Predicted Insurance Premium</h3>
        <h2 style="color: #1f77b4;">${predicted_premium:,.2f}</h2>
        <p>Based on {model_type.upper()} model</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Show feature impact
    if hasattr(model, 'get_feature_importance'):
        importance = model.get_feature_importance()
        if importance is not None:
            importance_df = feature_engineer.get_feature_importance_dataframe(importance)
            
            st.subheader("🔍 Feature Impact Analysis")
            
            # Create feature impact visualization
            fig = px.bar(
                importance_df.head(10), 
                x='importance', 
                y='feature',
                orientation='h',
                title="Top 10 Most Important Features",
                color='importance',
                color_continuous_scale='Blues'
            )
            fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("Model Analysis")
    
    # Generate sample predictions for visualization
    sample_data = demo_data.sample(100, random_state=42)
    sample_with_features = feature_engineer.create_derived_features(sample_data)
    X_sample = feature_engineer.transform_features(sample_with_features)
    y_sample = sample_with_features['insurance_premium'].values
    y_pred_sample = model.predict(X_sample)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Actual vs Predicted
        fig = px.scatter(
            x=y_sample, 
            y=y_pred_sample,
            title="Actual vs Predicted Premiums",
            labels={'x': 'Actual Premium ($)', 'y': 'Predicted Premium ($)'},
            color=y_sample,
            color_continuous_scale='Blues'
        )
        
        # Add perfect prediction line
        min_val = min(y_sample.min(), y_pred_sample.min())
        max_val = max(y_sample.max(), y_pred_sample.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash')
        ))
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Error distribution
        errors = y_sample - y_pred_sample
        
        fig = px.histogram(
            x=errors,
            title="Prediction Error Distribution",
            labels={'x': 'Prediction Error ($)', 'y': 'Frequency'},
            nbins=30
        )
        fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Perfect Prediction")
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Model performance metrics
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors**2))
    r2 = 1 - np.sum(errors**2) / np.sum((y_sample - np.mean(y_sample))**2)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Mean Absolute Error", f"${mae:.2f}")
    with col2:
        st.metric("Root Mean Square Error", f"${rmse:.2f}")
    with col3:
        st.metric("R² Score", f"{r2:.3f}")

with tab3:
    st.header("Performance Metrics")
    
    # Insurance-specific metrics
    st.subheader("Insurance-Specific Performance Metrics")
    
    # Calculate Gini coefficient
    sorted_indices = np.argsort(y_pred_sample)[::-1]
    sorted_true = y_sample[sorted_indices]
    n = len(sorted_true)
    cumsum_true = np.cumsum(sorted_true)
    gini = (2 * np.sum(cumsum_true * np.arange(1, n + 1))) / (n * np.sum(sorted_true)) - (n + 1) / n
    
    # Calculate lift metrics
    def calculate_lift_at_percentile(y_true, y_pred, percentile):
        threshold = np.percentile(y_pred, (1 - percentile) * 100)
        top_indices = y_pred >= threshold
        if np.sum(top_indices) == 0:
            return 0.0
        top_true_mean = np.mean(y_true[top_indices])
        overall_mean = np.mean(y_true)
        return top_true_mean / overall_mean if overall_mean > 0 else 0.0
    
    lift_10 = calculate_lift_at_percentile(y_sample, y_pred_sample, 0.1)
    lift_20 = calculate_lift_at_percentile(y_sample, y_pred_sample, 0.2)
    
    # Display metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Gini Coefficient", f"{gini:.3f}")
    with col2:
        st.metric("Lift at 10%", f"{lift_10:.2f}x")
    with col3:
        st.metric("Lift at 20%", f"{lift_20:.2f}x")
    
    # Lift curve
    st.subheader("Lift Curve")
    
    percentiles = np.arange(0.1, 1.1, 0.1)
    lift_values = [calculate_lift_at_percentile(y_sample, y_pred_sample, p) for p in percentiles]
    
    fig = px.line(
        x=percentiles * 100,
        y=lift_values,
        title="Lift Curve",
        labels={'x': 'Percentile (%)', 'y': 'Lift'},
        markers=True
    )
    fig.add_hline(y=1, line_dash="dash", line_color="red", annotation_text="No Lift")
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("Feature Insights")
    
    # Feature importance
    if hasattr(model, 'get_feature_importance'):
        importance = model.get_feature_importance()
        if importance is not None:
            importance_df = feature_engineer.get_feature_importance_dataframe(importance)
            
            st.subheader("Feature Importance")
            
            # Top features
            top_features = importance_df.head(15)
            
            fig = px.bar(
                top_features,
                x='importance',
                y='feature',
                orientation='h',
                title="Top 15 Most Important Features",
                color='importance',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(height=500, yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
    
    # Feature correlations
    st.subheader("Feature Correlations with Premium")
    
    # Select numerical features for correlation
    numerical_features = ['age', 'income', 'credit_score', 'coverage_amount', 'previous_claims']
    correlation_data = demo_data[numerical_features + ['insurance_premium']]
    
    corr_matrix = correlation_data.corr()
    
    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        title="Feature Correlation Matrix",
        color_continuous_scale='RdBu_r'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature distributions
    st.subheader("Feature Distributions")
    
    feature_to_plot = st.selectbox("Select Feature to Visualize", numerical_features)
    
    fig = px.histogram(
        demo_data,
        x=feature_to_plot,
        title=f"Distribution of {feature_to_plot.replace('_', ' ').title()}",
        nbins=30
    )
    st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p><strong>Insurance Pricing Optimization Demo</strong> | Research & Educational Purpose Only</p>
    <p>⚠️ This demo is not intended for actual insurance pricing decisions</p>
</div>
""", unsafe_allow_html=True)
