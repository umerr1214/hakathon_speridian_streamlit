import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st
from forecasting import ForecastingModel
from optimization import InventoryOptimizer

class MultiComponentHandler:
    """Handles forecasting and optimization for multiple components."""
    
    def __init__(self):
        self.components = {}
        self.forecasts = {}
        self.policies = {}
    
    def add_component(self, component_name, historical_data, cost_params=None):
        """
        Add a new component to track.
        
        Args:
            component_name (str): Name of the component
            historical_data (DataFrame): Historical demand data
            cost_params (dict): Cost parameters for optimization
        """
        self.components[component_name] = {
            'data': historical_data,
            'cost_params': cost_params or {
                'holding_cost': 0.50,
                'stockout_cost': 25.0,
                'order_cost': 100.0,
                'lead_time': 7,
                'service_level': 0.95
            }
        }
    
    def remove_component(self, component_name):
        """Remove a component from tracking."""
        if component_name in self.components:
            del self.components[component_name]
            if component_name in self.forecasts:
                del self.forecasts[component_name]
            if component_name in self.policies:
                del self.policies[component_name]
    
    def generate_forecast(self, component_name, model_type='prophet', days=90):
        """
        Generate forecast for a specific component.
        
        Args:
            component_name (str): Name of the component
            model_type (str): Type of forecasting model
            days (int): Number of days to forecast
        
        Returns:
            DataFrame: Forecast data
        """
        if component_name not in self.components:
            raise ValueError(f"Component {component_name} not found")
        
        data = self.components[component_name]['data']
        
        model = ForecastingModel(model_type=model_type)
        model.fit(data)
        forecast = model.forecast(days=days)
        
        self.forecasts[component_name] = {
            'forecast': forecast,
            'model': model,
            'model_type': model_type
        }
        
        return forecast
    
    def generate_all_forecasts(self, model_type='prophet', days=90):
        """Generate forecasts for all components."""
        results = {}
        
        for component_name in self.components.keys():
            try:
                forecast = self.generate_forecast(component_name, model_type, days)
                results[component_name] = {
                    'success': True,
                    'forecast': forecast
                }
            except Exception as e:
                results[component_name] = {
                    'success': False,
                    'error': str(e)
                }
        
        return results
    
    def optimize_component(self, component_name):
        """
        Calculate optimal inventory policy for a component.
        
        Args:
            component_name (str): Name of the component
        
        Returns:
            dict: Inventory policy
        """
        if component_name not in self.forecasts:
            raise ValueError(f"No forecast available for {component_name}")
        
        forecast_data = self.forecasts[component_name]['forecast']
        cost_params = self.components[component_name]['cost_params']
        
        optimizer = InventoryOptimizer(
            holding_cost=cost_params['holding_cost'],
            stockout_cost=cost_params['stockout_cost'],
            order_cost=cost_params['order_cost'],
            lead_time=cost_params['lead_time'],
            service_level=cost_params['service_level']
        )
        
        policy = optimizer.optimize(forecast_data)
        
        self.policies[component_name] = {
            'policy': policy,
            'optimizer': optimizer
        }
        
        return policy
    
    def optimize_all_components(self):
        """Calculate optimal policies for all components."""
        results = {}
        
        for component_name in self.forecasts.keys():
            try:
                policy = self.optimize_component(component_name)
                results[component_name] = {
                    'success': True,
                    'policy': policy
                }
            except Exception as e:
                results[component_name] = {
                    'success': False,
                    'error': str(e)
                }
        
        return results
    
    def get_component_summary(self):
        """Get summary of all components."""
        summary = []
        
        for component_name, component_data in self.components.items():
            data = component_data['data']
            
            row = {
                'Component': component_name,
                'Historical Days': len(data),
                'Avg Demand': f"{data['demand'].mean():.1f}",
                'Std Demand': f"{data['demand'].std():.1f}",
                'Forecasted': 'Yes' if component_name in self.forecasts else 'No',
                'Optimized': 'Yes' if component_name in self.policies else 'No'
            }
            
            if component_name in self.forecasts:
                forecast = self.forecasts[component_name]['forecast']
                row['Forecast Avg'] = f"{forecast['forecast'].mean():.1f}"
                row['Model'] = self.forecasts[component_name]['model_type'].upper()
            
            if component_name in self.policies:
                policy = self.policies[component_name]['policy']
                row['Reorder Point'] = f"{policy['reorder_point']:.0f}"
                row['Order Qty'] = f"{policy['order_quantity']:.0f}"
                row['Total Cost'] = f"${policy['total_cost']:,.0f}"
            
            summary.append(row)
        
        return pd.DataFrame(summary)
    
    def get_total_cost(self):
        """Calculate total inventory cost across all components."""
        total = 0
        for component_name, policy_data in self.policies.items():
            policy = policy_data['policy']
            total += policy.get('total_cost', 0)
        return total
    
    def get_aggregate_forecast(self):
        """Get aggregated forecast across all components."""
        if not self.forecasts:
            return None
        
        # Combine all forecasts
        all_forecasts = []
        
        for component_name, forecast_data in self.forecasts.items():
            forecast = forecast_data['forecast'].copy()
            forecast['component'] = component_name
            all_forecasts.append(forecast)
        
        combined = pd.concat(all_forecasts, ignore_index=True)
        
        # Aggregate by date
        aggregated = combined.groupby('date').agg({
            'forecast': 'sum',
            'lower_bound': 'sum',
            'upper_bound': 'sum'
        }).reset_index()
        
        return aggregated
    
    def generate_sample_components(self, num_components=5):
        """Generate sample components with synthetic data for demonstration."""
        component_names = [
            'Component X',
            'Component Y', 
            'Component Z',
            'Component Alpha',
            'Component Beta'
        ]
        
        from data_handler import DataHandler
        
        for i in range(min(num_components, len(component_names))):
            component_name = component_names[i]
            
            # Generate data with different patterns
            data_handler = DataHandler()
            np.random.seed(42 + i)  # Different seed for each component
            
            # Generate data
            historical_data = data_handler.load_historical_data(days=730)
            
            # Modify demand pattern for variety
            if i == 1:
                historical_data['demand'] = historical_data['demand'] * 1.5
            elif i == 2:
                historical_data['demand'] = historical_data['demand'] * 0.7
            elif i == 3:
                historical_data['demand'] = historical_data['demand'] * 1.2 + 50
            elif i == 4:
                historical_data['demand'] = historical_data['demand'] * 0.9 - 20
            
            # Ensure non-negative
            historical_data['demand'] = np.maximum(historical_data['demand'], 0)
            
            # Different cost parameters
            cost_params = {
                'holding_cost': 0.50 + (i * 0.1),
                'stockout_cost': 20.0 + (i * 5.0),
                'order_cost': 100.0 + (i * 20.0),
                'lead_time': 5 + i,
                'service_level': 0.90 + (i * 0.01)
            }
            
            self.add_component(component_name, historical_data, cost_params)
