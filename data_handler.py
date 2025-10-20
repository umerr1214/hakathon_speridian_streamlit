import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

class DataHandler:
    """Handles data loading and preprocessing for the inventory optimization system."""
    
    def __init__(self):
        self.data = None
    
    def load_historical_data(self, days=730):
        """
        Generate realistic historical demand data for Component X.
        In a real implementation, this would load from a database or file.
        """
        np.random.seed(42)  # For reproducible results
        
        # Generate date range
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days-1)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Base demand with trend and seasonality
        base_demand = 100
        trend = np.linspace(0, 20, len(dates))  # Slight upward trend
        
        # Seasonal patterns
        # Weekly seasonality (higher demand on weekdays)
        weekly_pattern = np.where(dates.dayofweek < 5, 1.2, 0.8)
        
        # Monthly seasonality (higher demand in certain months)
        monthly_pattern = 1 + 0.3 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
        
        # Generate demand with noise
        seasonal_demand = base_demand + trend
        seasonal_demand *= weekly_pattern * monthly_pattern
        
        # Add realistic noise and occasional spikes
        noise = np.random.normal(0, seasonal_demand * 0.15)
        spikes = np.random.exponential(10, len(dates)) * (np.random.random(len(dates)) < 0.05)
        
        demand = seasonal_demand + noise + spikes
        demand = np.maximum(demand, 0).round().astype(int)  # Ensure non-negative integers
        
        # Create DataFrame
        self.data = pd.DataFrame({
            'date': dates,
            'demand': demand
        })
        
        return self.data
    
    def get_demand_statistics(self):
        """Calculate basic statistics for the demand data."""
        if self.data is None:
            return None
        
        stats = {
            'mean': self.data['demand'].mean(),
            'std': self.data['demand'].std(),
            'min': self.data['demand'].min(),
            'max': self.data['demand'].max(),
            'median': self.data['demand'].median(),
            'total_observations': len(self.data)
        }
        
        return stats
    
    def prepare_forecast_data(self):
        """Prepare data for forecasting models."""
        if self.data is None:
            return None
        
        # Create proper time series format
        forecast_data = self.data.copy()
        forecast_data = forecast_data.sort_values('date').reset_index(drop=True)
        
        return forecast_data
    
    def validate_data(self):
        """Validate the quality of historical data."""
        if self.data is None:
            return False, "No data available"
        
        issues = []
        
        # Check for missing values
        if self.data.isnull().sum().sum() > 0:
            issues.append("Data contains missing values")
        
        # Check for negative demands
        if (self.data['demand'] < 0).any():
            issues.append("Data contains negative demand values")
        
        # Check for data continuity
        date_gaps = self.data['date'].diff().dt.days
        if (date_gaps > 1).any():
            issues.append("Data contains date gaps")
        
        # Check minimum data length
        if len(self.data) < 90:
            issues.append("Insufficient historical data (minimum 90 days required)")
        
        if issues:
            return False, "; ".join(issues)
        else:
            return True, "Data validation passed"
