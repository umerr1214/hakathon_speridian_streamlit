import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
from scipy.optimize import minimize_scalar
import streamlit as st

class InventoryOptimizer:
    """Inventory optimization system for calculating optimal reorder points and order quantities."""
    
    def __init__(self, holding_cost, stockout_cost, order_cost, lead_time, service_level=0.95):
        """
        Initialize the inventory optimizer.
        
        Args:
            holding_cost (float): Cost per unit per day of holding inventory
            stockout_cost (float): Cost per unit of stockout
            order_cost (float): Fixed cost per order
            lead_time (int): Lead time in days
            service_level (float): Target service level (0-1)
        """
        self.holding_cost = holding_cost
        self.stockout_cost = stockout_cost
        self.order_cost = order_cost
        self.lead_time = lead_time
        self.service_level = service_level
        
        # Store parameters for later use
        self.params = {
            'holding_cost_param': holding_cost,
            'stockout_cost_param': stockout_cost,
            'order_cost_param': order_cost,
            'lead_time_param': lead_time,
            'service_level_param': service_level
        }
    
    def optimize(self, forecast_data):
        """
        Calculate optimal inventory policy based on forecast data.
        
        Args:
            forecast_data (DataFrame): DataFrame with forecast data
            
        Returns:
            dict: Optimal inventory policy parameters
        """
        try:
            # Calculate demand statistics
            avg_demand = forecast_data['forecast'].mean()
            std_demand = forecast_data['forecast'].std()
            
            # Calculate Economic Order Quantity (EOQ)
            # EOQ = sqrt(2 * D * S / H)
            # Where D = annual demand, S = order cost, H = holding cost per unit per year
            annual_demand = avg_demand * 365
            annual_holding_cost = self.holding_cost * 365
            
            eoq = np.sqrt(2 * annual_demand * self.order_cost / annual_holding_cost)
            
            # Calculate safety stock based on service level
            # Safety stock = Z * std_demand * sqrt(lead_time)
            z_score = stats.norm.ppf(self.service_level)
            safety_stock = z_score * std_demand * np.sqrt(self.lead_time)
            safety_stock = max(safety_stock, 0)  # Ensure non-negative
            
            # Calculate reorder point
            # Reorder point = (average demand * lead time) + safety stock
            reorder_point = (avg_demand * self.lead_time) + safety_stock
            
            # Calculate expected costs
            holding_cost = self._calculate_holding_cost(eoq, safety_stock, avg_demand)
            order_cost = self._calculate_order_cost(annual_demand, eoq)
            stockout_cost = self._calculate_stockout_cost(forecast_data, reorder_point, eoq)
            
            total_cost = holding_cost + order_cost + stockout_cost
            
            # Create policy dictionary
            policy = {
                'reorder_point': reorder_point,
                'order_quantity': eoq,
                'safety_stock': safety_stock,
                'total_cost': total_cost,
                'holding_cost': holding_cost,
                'order_cost': order_cost,
                'stockout_cost': stockout_cost,
                'avg_demand': avg_demand,
                'std_demand': std_demand
            }
            
            # Add parameters for reference
            policy.update(self.params)
            
            return policy
            
        except Exception as e:
            st.error(f"Error in optimization: {str(e)}")
            return self._get_fallback_policy()
    
    def _calculate_holding_cost(self, order_quantity, safety_stock, avg_demand):
        """Calculate annual holding cost."""
        # Average inventory = (order_quantity / 2) + safety_stock
        avg_inventory = (order_quantity / 2) + safety_stock
        annual_holding_cost = avg_inventory * self.holding_cost * 365
        return annual_holding_cost
    
    def _calculate_order_cost(self, annual_demand, order_quantity):
        """Calculate annual ordering cost."""
        # Number of orders per year = annual_demand / order_quantity
        orders_per_year = annual_demand / order_quantity
        annual_order_cost = orders_per_year * self.order_cost
        return annual_order_cost
    
    def _calculate_stockout_cost(self, forecast_data, reorder_point, order_quantity):
        """Estimate annual stockout cost based on forecast data."""
        # Simplified stockout cost calculation
        # In practice, this would be more sophisticated
        
        # Calculate probability of stockout during lead time
        lead_time_demand = forecast_data['forecast'].rolling(window=self.lead_time).sum()
        lead_time_demand = lead_time_demand.dropna()
        
        if len(lead_time_demand) == 0:
            return 0
        
        # Estimate stockout events
        stockout_probability = (lead_time_demand > reorder_point).mean()
        
        # Average stockout quantity when it occurs
        stockouts = lead_time_demand[lead_time_demand > reorder_point] - reorder_point
        avg_stockout = stockouts.mean() if len(stockouts) > 0 else 0
        
        # Annual stockout cost
        orders_per_year = forecast_data['forecast'].sum() * (365 / len(forecast_data)) / order_quantity
        annual_stockout_cost = orders_per_year * stockout_probability * avg_stockout * self.stockout_cost
        
        return max(annual_stockout_cost, 0)
    
    def _get_fallback_policy(self):
        """Return a basic fallback policy if optimization fails."""
        return {
            'reorder_point': 100,
            'order_quantity': 200,
            'safety_stock': 50,
            'total_cost': 10000,
            'holding_cost': 5000,
            'order_cost': 2000,
            'stockout_cost': 3000,
            'avg_demand': 50,
            'std_demand': 15
        }
    
    def simulate_inventory(self, forecast_data, policy, initial_inventory):
        """
        Simulate inventory levels over the forecast period.
        
        Args:
            forecast_data (DataFrame): Forecast data
            policy (dict): Inventory policy parameters
            initial_inventory (int): Starting inventory level
            
        Returns:
            DataFrame: Simulation results
        """
        try:
            simulation_data = []
            current_inventory = initial_inventory
            reorder_point = policy['reorder_point']
            order_quantity = policy['order_quantity']
            
            # Track pending orders (order_date, arrival_date, quantity)
            pending_orders = []
            
            for idx, row in forecast_data.iterrows():
                current_date = row['date']
                demand = row['forecast']
                
                # Process arriving orders
                pending_orders = [order for order in pending_orders if order[1] != current_date]
                arriving_orders = [order for order in pending_orders if order[1] == current_date]
                
                # Add arriving inventory
                for order in arriving_orders:
                    current_inventory += order[2]
                
                # Remove arrived orders from pending list
                pending_orders = [order for order in pending_orders if order not in arriving_orders]
                
                # Meet demand
                current_inventory -= demand
                
                # Check if reorder is needed
                if current_inventory <= reorder_point and len(pending_orders) == 0:
                    # Place order
                    arrival_date = current_date + timedelta(days=self.lead_time)
                    pending_orders.append((current_date, arrival_date, order_quantity))
                
                simulation_data.append({
                    'date': current_date,
                    'inventory_level': current_inventory,
                    'demand': demand,
                    'pending_orders': len(pending_orders)
                })
            
            return pd.DataFrame(simulation_data)
            
        except Exception as e:
            st.error(f"Error in inventory simulation: {str(e)}")
            return pd.DataFrame()
    
    def optimize_service_level(self, forecast_data, target_cost):
        """
        Find the optimal service level for a given target total cost.
        
        Args:
            forecast_data (DataFrame): Forecast data
            target_cost (float): Target total cost
            
        Returns:
            float: Optimal service level
        """
        def cost_function(service_level):
            temp_optimizer = InventoryOptimizer(
                self.holding_cost, self.stockout_cost, self.order_cost, 
                self.lead_time, service_level
            )
            policy = temp_optimizer.optimize(forecast_data)
            return abs(policy['total_cost'] - target_cost)
        
        try:
            result = minimize_scalar(cost_function, bounds=(0.8, 0.99), method='bounded')
            return result.x
        except:
            return 0.95  # Default service level
    
    def sensitivity_analysis(self, forecast_data, parameter, value_range):
        """
        Perform sensitivity analysis on a specific parameter.
        
        Args:
            forecast_data (DataFrame): Forecast data
            parameter (str): Parameter to analyze ('holding_cost', 'stockout_cost', etc.)
            value_range (list): Range of values to test
            
        Returns:
            DataFrame: Sensitivity analysis results
        """
        results = []
        
        for value in value_range:
            # Create temporary optimizer with modified parameter
            temp_params = {
                'holding_cost': self.holding_cost,
                'stockout_cost': self.stockout_cost,
                'order_cost': self.order_cost,
                'lead_time': self.lead_time,
                'service_level': self.service_level
            }
            temp_params[parameter] = value
            
            temp_optimizer = InventoryOptimizer(**temp_params)
            policy = temp_optimizer.optimize(forecast_data)
            
            results.append({
                'parameter_value': value,
                'reorder_point': policy['reorder_point'],
                'order_quantity': policy['order_quantity'],
                'total_cost': policy['total_cost'],
                'holding_cost': policy['holding_cost'],
                'stockout_cost': policy['stockout_cost']
            })
        
        return pd.DataFrame(results)
