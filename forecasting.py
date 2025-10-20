import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
from pathlib import Path

# Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    st.warning("Prophet not available. Please install it if you want to use Prophet.")

# Statsmodels (optional for future use)
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

# TensorFlow / Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    st.warning("TensorFlow not available. TFT models cannot be loaded.")

# XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    st.warning("XGBoost not available. Please install it to use XGBoost model.")

# Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# -----------------------------
# ForecastingModel Class
# -----------------------------
class ForecastingModel:
    """Unified forecasting model for Prophet, XGBoost, and TFT."""

    def __init__(self, model_type='prophet'):
        self.model_type = model_type.lower()
        self.model = None
        self.fitted = False
        self.historical_data = None
        self.metrics = {}
        self.lookback = 12  # For XGBoost/TFT

        # Validate model availability
        if self.model_type == 'prophet' and not PROPHET_AVAILABLE:
            st.error("Prophet not available. Falling back to XGBoost.")
            self.model_type = 'xgboost'

        if self.model_type == 'xgboost' and not XGBOOST_AVAILABLE:
            st.error("XGBoost not available. Falling back to Prophet.")
            self.model_type = 'prophet'

        if self.model_type == 'tft' and not TENSORFLOW_AVAILABLE:
            st.error("TensorFlow not available. Falling back to XGBoost.")
            self.model_type = 'xgboost'

    # -----------------------------
    # Load pre-trained model
    # -----------------------------
    def load(self, model_path):
        """Load a pre-trained model from disk."""
        model_path = Path(model_path)

        if self.model_type == 'xgboost':
            self.model = xgb.XGBRegressor()
            self.model.load_model(model_path)

        elif self.model_type == 'prophet':
            self.model = joblib.load(model_path)

        elif self.model_type == 'tft':
            # Rebuild model architecture first
            self.model = self._build_tft_model()
            self.model.load_weights(model_path)

        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        self.fitted = True
        st.success(f"{self.model_type.upper()} model loaded successfully.")

    # -----------------------------
    # Optional: Fit model if needed
    # -----------------------------
    def fit(self, data):
        self.historical_data = data.copy()
        try:
            if self.model_type == 'prophet':
                self._fit_prophet(data)
            elif self.model_type == 'xgboost':
                self._fit_xgboost(data)
            elif self.model_type == 'tft':
                self._fit_tft(data)
            self.fitted = True
            self._calculate_metrics()
        except Exception as e:
            st.error(f"Error fitting {self.model_type} model: {str(e)}")
            self.fitted = False

    # -----------------------------
    # Prophet
    # -----------------------------
    def _fit_prophet(self, data):
        prophet_data = data[['date', 'Demand Forecast']].copy()
        prophet_data.columns = ['ds', 'y']

        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode='multiplicative',
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0
        )
        self.model.fit(prophet_data)

    def _forecast_prophet(self, days):
        future = self.model.make_future_dataframe(periods=days)
        forecast = self.model.predict(future)
        forecast_data = forecast.tail(days).copy()

        return pd.DataFrame({
            'date': forecast_data['ds'].dt.date,
            'forecast': np.maximum(forecast_data['yhat'], 0),
            'lower_bound': np.maximum(forecast_data['yhat_lower'], 0),
            'upper_bound': np.maximum(forecast_data['yhat_upper'], 0)
        }).reset_index(drop=True)

    # -----------------------------
    # XGBoost
    # -----------------------------
    def _fit_xgboost(self, data):
        demand_values = data['Demand Forecast'].values
        X, y = [], []
        for i in range(self.lookback, len(demand_values)):
            X.append(demand_values[i-self.lookback:i])
            y.append(demand_values[i])
        X, y = np.array(X), np.array(y)

        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='reg:squarederror',
            random_state=42
        )
        self.model.fit(X, y, verbose=False)

    def _forecast_xgboost(self, days):
        demand_values = self.historical_data['Demand Forecast'].values
        last_seq = demand_values[-self.lookback:]
        predictions = []

        for _ in range(days):
            pred = self.model.predict(last_seq.reshape(1, -1))
            predictions.append(pred[0])
            last_seq = np.append(last_seq[1:], pred)

        forecast_values = np.maximum(predictions, 0)
        std_dev = self.historical_data['Demand Forecast'].std()
        self.historical_data['date'] = pd.to_datetime(self.historical_data['date'], errors='coerce')
        self.historical_data.dropna(subset=['date'], inplace=True)
        last_date = self.historical_data['date'].max()
        forecast_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=days,
            freq='D'
        )

        return pd.DataFrame({
            'date': forecast_dates.date,
            'forecast': forecast_values,
            'lower_bound': np.maximum(forecast_values - 1.96 * std_dev, 0),
            'upper_bound': forecast_values + 1.96 * std_dev
        }).reset_index(drop=True)

    # -----------------------------
    # TFT (LSTM-based placeholder)
    # -----------------------------
    def _build_tft_model(self):
        model = Sequential([
            LSTM(128, input_shape=(self.lookback, 1), return_sequences=True),
            Dropout(0.2),
            LSTM(64),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def _fit_tft(self, data):
        st.warning("TFT fit not implemented. Use pre-trained model.")
        pass

    def _forecast_tft(self, days):
        data_values = self.historical_data['Demand Forecast'].values
        last_seq = data_values[-self.lookback:].reshape(1, self.lookback, 1)
        predictions = []

        for _ in range(days):
            pred = self.model.predict(last_seq)
            predictions.append(pred[0][0])
            last_seq = np.append(last_seq[:,1:,:], [[pred[0]]], axis=1)

        forecast_values = np.maximum(predictions, 0)
        std_dev = self.historical_data['Demand Forecast'].std()
        last_date = self.historical_data['date'].max()
        forecast_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=days,
            freq='D'
        )

        return pd.DataFrame({
            'date': forecast_dates.date,
            'forecast': forecast_values,
            'lower_bound': np.maximum(forecast_values - 1.96 * std_dev, 0),
            'upper_bound': forecast_values + 1.96 * std_dev
        }).reset_index(drop=True)

    # -----------------------------
    # Forecast wrapper
    # -----------------------------
    def forecast(self, days=90):
        if not self.fitted:
            raise ValueError("Model must be fitted or loaded before forecasting.")

        if self.model_type == 'prophet':
            return self._forecast_prophet(days)
        elif self.model_type == 'xgboost':
            return self._forecast_xgboost(days)
        elif self.model_type == 'tft':
            return self._forecast_tft(days)

    # -----------------------------
    # Metrics calculation
    # -----------------------------
    def _calculate_metrics(self):
        if not self.fitted:
            return
        try:
            train_size = len(self.historical_data) - 30
            if train_size < self.lookback:
                train_size = len(self.historical_data) - 10
            train_data = self.historical_data.iloc[:train_size]
            test_data = self.historical_data.iloc[train_size:]

            temp_model = ForecastingModel(self.model_type)
            temp_model.fit(train_data)
            predictions = temp_model.forecast(len(test_data))

            if predictions is not None:
                actual = test_data['Demand Forecast'].values
                predicted = predictions['forecast'].values[:len(actual)]
                self.metrics['mae'] = mean_absolute_error(actual, predicted)
                self.metrics['rmse'] = np.sqrt(mean_squared_error(actual, predicted))
                self.metrics['mape'] = np.mean(np.abs((actual - predicted)/np.maximum(actual,1)))*100
        except Exception as e:
            st.warning(f"Could not calculate metrics: {str(e)}")
            self.metrics = {'mae':0, 'rmse':0, 'mape':0}

    def get_metrics(self):
        return self.metrics

    def get_model_info(self):
        info = {
            'model_type': self.model_type,
            'fitted': self.fitted,
            'data_points': len(self.historical_data) if self.historical_data is not None else 0
        }
        return info
        
    def _calculate_metrics(self, force=False):
        if not force or self.historical_data is None:
                  return

    
