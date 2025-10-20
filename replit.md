# AuraTech Electronics - Inventory Optimization System

## Overview

AuraTech Electronics Inventory Optimization System is a comprehensive AI/ML-powered time-series forecasting and inventory management platform. The system analyzes historical demand data for electronic components, generates accurate demand forecasts using multiple machine learning models (Prophet, ARIMA, LSTM, XGBoost), and calculates optimal inventory policies to minimize costs while maintaining service levels. Built with Streamlit for an interactive web interface, it supports both single and multi-component inventory management with advanced features including automated model selection, alert systems, sensitivity analysis, and Monte Carlo simulation for risk assessment.

**Last Updated:** October 20, 2025

## User Preferences

Preferred communication style: Simple, everyday language.

## Key Features

### Core Functionality
1. **Historical Data Visualization** - Interactive time-series charts showing demand patterns with weekly and monthly seasonality analysis
2. **Multi-Model Forecasting** - Support for 4 ML models (Prophet, ARIMA, LSTM, XGBoost) with manual or automated selection
3. **AutoML Model Selection** - Automatically trains and compares all models, selecting the best performer based on RMSE
4. **Inventory Optimization** - EOQ-based optimization calculating optimal reorder points and order quantities
5. **Cost Analysis** - Comprehensive cost breakdown showing holding, stockout, and ordering costs
6. **Scenario Simulation** - Interactive parameter adjustment to explore different inventory strategies

### Advanced Features (Implemented October 2025)
7. **Multi-Component Management** - Simultaneous forecasting and optimization for multiple components with aggregated analytics
8. **Automated Alert System** - Real-time inventory monitoring with predictive alerts for stockouts and reorder triggers
9. **Sensitivity Analysis** - Parameter impact analysis showing how changes affect total costs and policies
10. **Monte Carlo Simulation** - Risk assessment with probability distributions of costs and stockout events
11. **Data Import/Export** - CSV upload functionality for real-time data feeds and result export capabilities

## System Architecture

### Frontend Architecture
**Decision: Streamlit-based Interactive Dashboard**
- **Problem**: Need for rapid deployment of an interactive analytics dashboard without extensive frontend development
- **Solution**: Streamlit framework with multi-page navigation and session state management
- **Rationale**: Streamlit enables data scientists to build web applications using pure Python, eliminating the need for HTML/CSS/JavaScript expertise
- **Key Components**:
  - 8-page navigation system:
    1. Data Overview (with CSV upload)
    2. Demand Forecasting (manual + AutoML)
    3. Inventory Optimization
    4. Cost Analysis
    5. Scenario Simulation
    6. Multi-Component Management
    7. Alert System
    8. Advanced Analytics (Sensitivity + Monte Carlo)
  - Session state management for persistent data across page interactions
  - Real-time visualization using Plotly for interactive charts and graphs
  - Automatic state reset on data upload to prevent stale artifacts

### Data Processing Layer
**Decision: Pandas-based Data Pipeline**
- **Problem**: Need to handle time-series data with complex temporal patterns
- **Solution**: Pandas DataFrames for data manipulation with NumPy for numerical operations
- **Rationale**: Industry-standard tools for data science workflows with excellent performance
- **Key Features**:
  - CSV data upload with validation and error handling
  - Synthetic data generation with realistic patterns (trend, seasonality, noise, spikes)
  - Support for 90-1095 day historical data windows
  - Date-based indexing for time-series operations
  - Data quality validation and preprocessing

### Forecasting Engine
**Decision: Multi-Model Ensemble Approach with AutoML**
- **Problem**: Different forecasting scenarios require different model strengths, users may not know which to choose
- **Solution**: Modular forecasting system supporting multiple algorithms with automated selection
- **Models Supported**:
  - **Prophet**: Facebook's time-series forecasting tool for handling seasonality and holidays
  - **ARIMA**: Statistical model for univariate time-series with autocorrelation (order auto-selection)
  - **LSTM (TensorFlow)**: Deep learning model (50 units x2 layers) for capturing complex temporal patterns with 30-day lookback
  - **XGBoost**: Gradient boosting regression (100 estimators) for feature-rich forecasting with lag features
- **Rationale**: Provides flexibility to choose the best model for specific demand patterns
- **Fallback Strategy**: Graceful degradation when specific libraries are unavailable, with informative error messages
- **AutoML Component**: 
  - Trains all available models in parallel
  - Compares based on MAE, RMSE, and MAPE metrics
  - Automatically selects model with lowest RMSE
  - Displays comparison table with highlighted best performer
- **Performance Note**: LSTM training (50 epochs) can take 30-60 seconds on CPU; consider reducing epochs for faster response

### Inventory Optimization Engine
**Decision: Classical Operations Research Approach**
- **Problem**: Calculate optimal reorder points and order quantities to minimize total costs
- **Solution**: Implementation of Economic Order Quantity (EOQ) and statistical safety stock calculations
- **Key Parameters**:
  - Holding cost per unit per day (default: $0.50)
  - Stockout cost per unit (default: $25.00)
  - Fixed order cost (default: $100.00)
  - Lead time in days (default: 7)
  - Target service level (default: 95%)
- **Optimization Methods**:
  - EOQ formula: sqrt(2 * D * S / H) for optimal order quantity
  - Safety stock based on demand variability and service level using Z-scores
  - Reorder point calculation incorporating lead time demand plus safety stock
- **Rationale**: Well-established inventory theory provides proven cost minimization strategies
- **90-Day Simulation**: Visual simulation of inventory levels over forecast period with reorder triggers

### Multi-Component Management System
**Decision: Parallel Component Tracking Architecture**
- **Problem**: Manufacturing environments require simultaneous management of multiple components
- **Solution**: MultiComponentHandler class managing independent forecasts and policies per component
- **Implementation Details**:
  - Separate data handler, forecast model, and optimizer per component
  - Component-specific cost parameters
  - Batch forecasting and optimization operations
  - Sample component generator for demonstration (5 components with varied patterns)
- **Features**:
  - Dynamic component addition/removal
  - Individual cost parameters per component
  - Aggregated portfolio analytics
  - Cross-component optimization capabilities
  - Component-wise cost breakdown visualization
  - Total annual cost across all components

### Alert and Monitoring System
**Decision: Predictive Alert Architecture**
- **Problem**: Need proactive notification of inventory issues before they occur
- **Solution**: Real-time monitoring with forward-looking predictive alerts
- **Features**:
  - Current inventory status classification (Critical/Warning/Reorder/High/Optimal)
  - Days of supply calculation
  - Configurable alert thresholds
  - Predictive alerts using forecast data
  - 7-day forward-looking stockout prediction
  - Alert history tracking (placeholder for future implementation)
- **Alert Levels**:
  - 🚨 CRITICAL: Stockout detected (inventory ≤ 0)
  - ⚠️ WARNING: Below safety stock
  - 📋 REORDER: At or below reorder point
  - 📦 HIGH: Inventory > 150% of reorder point
  - ✅ OPTIMAL: Inventory at appropriate levels

### Advanced Analytics Module
**Decision: Risk Assessment and Sensitivity Analysis Tools**
- **Problem**: Need to understand parameter sensitivity and quantify uncertainty
- **Solution**: Dual-approach analytics with deterministic sensitivity and stochastic simulation
- **Sensitivity Analysis**:
  - Parameter selection: Holding Cost, Stockout Cost, Lead Time, Service Level
  - 15-20 point sweep across parameter range
  - Interactive visualization of total cost vs parameter
  - Reorder point and order quantity response curves
- **Monte Carlo Simulation**:
  - 100-5000 simulations with configurable run count
  - 15% demand variation (normally distributed)
  - ±20% cost parameter variations
  - Probability distributions for total cost, stockout events, average inventory
  - 95th/5th percentile risk metrics
  - 90% confidence interval for cost range
- **Performance**: 1000 simulations complete in ~10-15 seconds on CPU

### Computational Framework
**Decision: SciPy for Optimization and Statistical Operations**
- **Problem**: Need robust numerical optimization and statistical functions
- **Solution**: SciPy library for optimization algorithms and probability distributions
- **Usage**:
  - `minimize_scalar` for finding optimal order quantities
  - `stats` module for service level calculations
  - Normal distribution for safety stock computations (Z-scores via `norm.ppf`)

## Technical Architecture

### Module Structure
```
.
├── app.py                         # Main Streamlit application (1,194 lines)
├── forecasting.py                 # Multi-model forecasting engine with AutoML (464 lines)
├── optimization.py                # Inventory optimization algorithms (273 lines)
├── data_handler.py                # Data loading and preprocessing (109 lines)
├── multi_component_handler.py     # Multi-component management (241 lines)
├── utils.py                       # Utility functions and helpers (308 lines)
└── .streamlit/
    └── config.toml                # Streamlit server configuration
```

### Session State Management
**Critical State Variables:**
- `historical_data`: Primary demand dataset (DataFrame)
- `forecast_model`: Current forecasting model instance
- `forecast_data`: 90-day forecast results
- `optimizer`: Inventory optimizer instance
- `policy`: Calculated inventory policy
- `multi_component_handler`: Multi-component manager
- `model_comparison`: AutoML comparison results

**State Reset Logic:**
- Uploading new data resets forecast_model, forecast_data, optimizer, and policy
- Prevents stale forecasts from persisting after data changes
- Ensures consistency across dependent calculations

## External Dependencies

### Machine Learning & Forecasting Libraries (All Optional)
- **Prophet** (prophet==1.1.x): Facebook's forecasting library for time-series with strong seasonal patterns
- **Statsmodels** (statsmodels==0.14.x): ARIMA modeling and seasonal decomposition
- **TensorFlow** (tensorflow==2.20.0): LSTM neural networks for deep learning forecasting
- **XGBoost** (xgboost==3.1.0): Gradient boosting for feature-based forecasting
- **Scikit-learn** (scikit-learn==1.x): Preprocessing utilities (MinMaxScaler) and metrics (MAE, MSE)

### Data Science Stack (Required)
- **Pandas** (pandas==2.x): Primary data manipulation and time-series handling
- **NumPy** (numpy==1.x): Numerical computations and array operations
- **SciPy** (scipy==1.x): Optimization algorithms and statistical distributions

### Visualization & UI (Required)
- **Streamlit** (streamlit==1.x): Web application framework and UI components
- **Plotly** (plotly==5.x): Interactive graphing library (graph_objects and express modules)

### System Design Notes
- All ML libraries (Prophet, Statsmodels, TensorFlow, XGBoost) are optional with fallback mechanisms
- Modular design allows running with minimal dependencies (Pandas, NumPy, SciPy, Streamlit, Plotly)
- No database dependency in current implementation (session-based state management)
- No external API integrations (self-contained system)
- Warning suppression for cleaner user experience
- Availability guards check for each ML library before import

### Performance Considerations
- **LSTM Training**: 50 epochs, ~30-60 seconds on CPU
- **AutoML**: Trains 4 models sequentially, ~60-120 seconds total
- **Monte Carlo**: 1000 simulations, ~10-15 seconds
- **Recommendation**: Consider caching trained models for large-scale production use

### Potential Future Enhancements
- **Database Integration**: PostgreSQL for persistent historical data storage and model artifact caching
- **Message Queue**: Redis or RabbitMQ for real-time alert notifications
- **Cloud Storage**: AWS S3 or Google Cloud Storage for model versioning
- **API Framework**: FastAPI for REST API exposure and microservice architecture
- **Early Stopping**: Implement for LSTM to reduce training time
- **Model Caching**: Save trained models to avoid retraining on page refresh
- **Multi-user Support**: Authentication and user-specific data isolation
- **Email Integration**: Actual email alerts via SendGrid or AWS SES
- **Real-time Data Feeds**: WebSocket or polling for live data updates
