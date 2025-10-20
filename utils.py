import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

def calculate_metrics(actual, predicted):
    """
    Calculate forecast accuracy metrics.
    
    Args:
        actual (array-like): Actual values
        predicted (array-like): Predicted values
        
    Returns:
        dict: Dictionary containing various accuracy metrics
    """
    actual = np.array(actual)
    predicted = np.array(predicted)
    
    # Ensure arrays are the same length
    min_length = min(len(actual), len(predicted))
    actual = actual[:min_length]
    predicted = predicted[:min_length]
    
    # Calculate metrics
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    
    # Avoid division by zero for MAPE
    mask = actual != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    else:
        mape = 0
    
    # Mean Error (bias)
    me = np.mean(predicted - actual)
    
    # R-squared
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'me': me,
        'r2': r2
    }

def format_currency(amount):
    """
    Format a number as currency.
    
    Args:
        amount (float): Amount to format
        
    Returns:
        str: Formatted currency string
    """
    if amount < 0:
        return f"-${abs(amount):,.2f}"
    else:
        return f"${amount:,.2f}"

def format_number(number, decimals=2):
    """
    Format a number with thousands separators.
    
    Args:
        number (float): Number to format
        decimals (int): Number of decimal places
        
    Returns:
        str: Formatted number string
    """
    return f"{number:,.{decimals}f}"

def calculate_inventory_turnover(annual_demand, average_inventory):
    """
    Calculate inventory turnover ratio.
    
    Args:
        annual_demand (float): Annual demand
        average_inventory (float): Average inventory level
        
    Returns:
        float: Inventory turnover ratio
    """
    if average_inventory == 0:
        return float('inf')
    return annual_demand / average_inventory

def calculate_days_of_supply(current_inventory, daily_demand):
    """
    Calculate days of supply based on current inventory and demand.
    
    Args:
        current_inventory (float): Current inventory level
        daily_demand (float): Average daily demand
        
    Returns:
        float: Days of supply
    """
    if daily_demand == 0:
        return float('inf')
    return current_inventory / daily_demand

def generate_date_range(start_date, end_date, freq='D'):
    """
    Generate a date range.
    
    Args:
        start_date (str or datetime): Start date
        end_date (str or datetime): End date
        freq (str): Frequency ('D' for daily, 'W' for weekly, etc.)
        
    Returns:
        DatetimeIndex: Date range
    """
    return pd.date_range(start=start_date, end=end_date, freq=freq)

def validate_parameters(params):
    """
    Validate optimization parameters.
    
    Args:
        params (dict): Parameters dictionary
        
    Returns:
        tuple: (is_valid, error_message)
    """
    required_params = ['holding_cost', 'stockout_cost', 'order_cost', 'lead_time', 'service_level']
    
    for param in required_params:
        if param not in params:
            return False, f"Missing parameter: {param}"
        
        if params[param] <= 0:
            return False, f"Parameter {param} must be positive"
    
    if not 0 < params['service_level'] < 1:
        return False, "Service level must be between 0 and 1"
    
    return True, "Parameters are valid"

def create_summary_table(data_dict, title="Summary"):
    """
    Create a formatted summary table for display.
    
    Args:
        data_dict (dict): Data to display
        title (str): Table title
        
    Returns:
        DataFrame: Formatted summary table
    """
    summary_data = []
    
    for key, value in data_dict.items():
        # Format the key for display
        display_key = key.replace('_', ' ').title()
        
        # Format the value based on type
        if isinstance(value, float):
            if 'cost' in key.lower() or 'price' in key.lower():
                display_value = format_currency(value)
            else:
                display_value = format_number(value)
        elif isinstance(value, int):
            display_value = format_number(value, decimals=0)
        else:
            display_value = str(value)
        
        summary_data.append({
            'Metric': display_key,
            'Value': display_value
        })
    
    return pd.DataFrame(summary_data)

def export_results_to_csv(data, filename=None):
    """
    Export results to CSV format.
    
    Args:
        data (DataFrame): Data to export
        filename (str): Optional filename
        
    Returns:
        str: CSV string
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"inventory_results_{timestamp}.csv"
    
    return data.to_csv(index=False)

def calculate_cost_breakdown(policy):
    """
    Calculate detailed cost breakdown from policy.
    
    Args:
        policy (dict): Inventory policy
        
    Returns:
        dict: Detailed cost breakdown
    """
    total_cost = policy.get('total_cost', 0)
    holding_cost = policy.get('holding_cost', 0)
    order_cost = policy.get('order_cost', 0)
    stockout_cost = policy.get('stockout_cost', 0)
    
    breakdown = {
        'holding_cost_pct': (holding_cost / total_cost * 100) if total_cost > 0 else 0,
        'order_cost_pct': (order_cost / total_cost * 100) if total_cost > 0 else 0,
        'stockout_cost_pct': (stockout_cost / total_cost * 100) if total_cost > 0 else 0,
        'total_cost': total_cost,
        'holding_cost': holding_cost,
        'order_cost': order_cost,
        'stockout_cost': stockout_cost
    }
    
    return breakdown

def get_performance_indicators(simulation_data):
    """
    Calculate performance indicators from simulation data.
    
    Args:
        simulation_data (DataFrame): Simulation results
        
    Returns:
        dict: Performance indicators
    """
    if simulation_data.empty:
        return {}
    
    # Calculate stockout events
    stockouts = (simulation_data['inventory_level'] < 0).sum()
    total_days = len(simulation_data)
    stockout_rate = (stockouts / total_days) * 100 if total_days > 0 else 0
    
    # Calculate average inventory
    avg_inventory = simulation_data['inventory_level'].mean()
    max_inventory = simulation_data['inventory_level'].max()
    min_inventory = simulation_data['inventory_level'].min()
    
    # Calculate total demand
    total_demand = simulation_data['demand'].sum() if 'demand' in simulation_data.columns else 0
    
    indicators = {
        'stockout_days': stockouts,
        'stockout_rate_pct': stockout_rate,
        'avg_inventory': avg_inventory,
        'max_inventory': max_inventory,
        'min_inventory': min_inventory,
        'total_demand': total_demand,
        'simulation_days': total_days
    }
    
    return indicators

def create_alert_system(current_inventory, policy):
    """
    Create alerts based on current inventory status.
    
    Args:
        current_inventory (float): Current inventory level
        policy (dict): Inventory policy
        
    Returns:
        list: List of alert messages
    """
    alerts = []
    
    reorder_point = policy.get('reorder_point', 0)
    safety_stock = policy.get('safety_stock', 0)
    
    if current_inventory <= 0:
        alerts.append({
            'level': 'error',
            'message': '🚨 CRITICAL: Stock out! Immediate action required.'
        })
    elif current_inventory <= safety_stock:
        alerts.append({
            'level': 'error',
            'message': '⚠️ WARNING: Inventory below safety stock level!'
        })
    elif current_inventory <= reorder_point:
        alerts.append({
            'level': 'warning',
            'message': '📋 REORDER: Inventory at or below reorder point. Place order now!'
        })
    elif current_inventory > reorder_point * 2:
        alerts.append({
            'level': 'info',
            'message': '📦 INFO: High inventory levels detected. Monitor for excess holding costs.'
        })
    else:
        alerts.append({
            'level': 'success',
            'message': '✅ Inventory levels are optimal.'
        })
    
    return alerts
