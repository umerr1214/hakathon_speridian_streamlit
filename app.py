import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from data_handler import DataHandler
from forecasting import ForecastingModel
from optimization import InventoryOptimizer
from utils import calculate_metrics, format_currency
from multi_component_handler import MultiComponentHandler

# Set page configuration
st.set_page_config(
    page_title="AuraTech Electronics - Inventory System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data_handler' not in st.session_state:
    st.session_state.data_handler = DataHandler()
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = None
if 'forecast_model' not in st.session_state:
    st.session_state.forecast_model = None
if 'optimizer' not in st.session_state:
    st.session_state.optimizer = None
if 'multi_component_handler' not in st.session_state:
    st.session_state.multi_component_handler = MultiComponentHandler()


def main():
    st.title("AuraTech Electronics - Component X Inventory Optimization")
    st.markdown("AI/ML Time-Series Forecasting & Inventory Management System")

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Navigate",
        options=["Data Overview", "Demand Forecasting", "Inventory Optimization", "Cost Analysis"]
    )

    # Load or generate historical data
    if st.session_state.historical_data is None:
        with st.spinner("Loading historical demand data..."):
            st.session_state.historical_data = st.session_state.data_handler.load_historical_data()

    # Route to appropriate page
    if page == "Data Overview":
        show_data_overview()
    elif page == "Demand Forecasting":
        show_forecasting()
    elif page == "Inventory Optimization":
        show_optimization()
    elif page == "Cost Analysis":
        show_cost_analysis()


def show_data_overview():
    st.header("Historical Demand Data Overview")

    # Data Upload Section
    st.subheader("Sample Data")

    uploaded_file = st.file_uploader(
        "Upload historical demand CSV (must have 'date' and 'demand' columns)",
        type=["csv"]
    )
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.session_state.uploaded_data = data  # Store original uploaded data
            
            # Let user select date and demand columns
            st.subheader("Map your data columns")
            col1, col2 = st.columns(2)
            with col1:
                date_col = st.selectbox("Select Date Column", data.columns)
            with col2:
                demand_col = st.selectbox("Select Demand Column", data.columns)

            if st.button("Process Data"):
                processed_data = data[[date_col, demand_col]].copy()
                processed_data.rename(columns={date_col: 'date', demand_col: 'demand'}, inplace=True)
                st.session_state.data_handler.data = processed_data.copy()
                processed_data['date'] = pd.to_datetime(processed_data['date'])
                
                st.session_state.historical_data = processed_data
                # Reset dependent states
                st.session_state.forecast_model = None
                st.session_state.forecast_data = None
                st.session_state.optimizer = None
                st.session_state.policy = None

                st.success(f"Processed {len(processed_data)} rows from {uploaded_file.name}")

        except Exception as e:
            st.error(f"Error processing CSV: {e}")

    if st.session_state.historical_data is not None:
        data = st.session_state.historical_data
        st.dataframe(data.head())

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Days", len(data))
        with col2:
            st.metric("Average Daily Demand", f"{data['Demand Forecast'].mean():.1f}")
        with col3:
            st.metric("Max Daily Demand", f"{data['Demand Forecast'].max():.0f}")
        with col4:
            st.metric("Standard Deviation", f"{data['Demand Forecast'].std():.1f}")

        # Time series plot
        st.subheader("Component X Demand Over Time")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['date'],
            y=data['Demand Forecast'],
            mode='lines+markers',
            name='Daily Demand',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=4)
        ))

        fig.update_layout(
            title="Historical Demand Pattern",
            xaxis_title="Date",
            yaxis_title="Demand (Units)",
            hovermode='x unified',
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

        # Data table
        st.subheader("Recent Demand Data")
        st.dataframe(
            data.tail(30).sort_values('date', ascending=False)[['date', 'Demand Forecast']],
            use_container_width=True,
            hide_index=True
        )


def show_forecasting():
    st.header("90-Day Demand Forecasting")

    if st.session_state.historical_data is None:
        st.error("No historical data available for forecasting")
        return

    # Model selection mode
    st.subheader("Forecasting Model Selection")
    model_type = st.selectbox("Select Forecasting Model", ["Prophet", "TFT", "XGBoost"])

    if st.button("Generate Forecast", type="primary"):
        with st.spinner(f"Loading {model_type} model and generating forecast..."):
            # Initialize ForecastingModel
            forecast_model = ForecastingModel(model_type=model_type.lower())

            # Load pre-trained model file
            model_paths = {
                "prophet": "models/prophet.joblib",
                "xgboost": "models/xgboost.json",
                "tft": "models/tft.ckpt"
            }

            forecast_model.load(model_paths[model_type.lower()])

            # Set historical data (required for forecast)
            forecast_model.historical_data = st.session_state.historical_data

            # Generate forecast
            forecast_data = forecast_model.forecast(days=90)

            # Convert to DataFrame and add date column
            if isinstance(forecast_data, np.ndarray):
                dates = pd.to_datetime(st.session_state.historical_data['date']).max() + pd.to_timedelta(np.arange(1, 91), 'D')
                forecast_data = pd.DataFrame({
                    'date': dates,
                    'forecast': forecast_data.flatten()
                })

            # Store in session state
            st.session_state.forecast_model = forecast_model
            st.session_state.forecast_data = forecast_data

            st.success(f"Forecast generated using {model_type} model!")

    if hasattr(st.session_state, 'forecast_data') and st.session_state.forecast_data is not None:
        forecast_data = st.session_state.forecast_data
        historical_data = st.session_state.historical_data

        # Forecast visualization
        st.subheader("90-Day Demand Forecast")

        fig = go.Figure()

        # Historical data
        fig.add_trace(go.Scatter(
            x=historical_data['date'][-90:],
            y=historical_data['Demand Forecast'][-90:],
            mode='lines+markers',
            name='Historical Demand',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=4)
        ))

        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_data['date'],
            y=forecast_data['forecast'],
            mode='lines+markers',
            name='Forecasted Demand',
            line=dict(color='#ff7f0e', width=2, dash='dash'),
            marker=dict(size=4)
        ))

        # Confidence intervals
        if 'lower_bound' in forecast_data.columns and 'upper_bound' in forecast_data.columns:
            fig.add_trace(go.Scatter(
                x=forecast_data['date'].tolist() + forecast_data['date'][::-1].tolist(),
                y=forecast_data['upper_bound'].tolist() + forecast_data['lower_bound'][::-1].tolist(),
                fill='toself',
                fillcolor='rgba(255,127,14,0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                name='Confidence Interval',
                hoverinfo="skip"
            ))

        fig.update_layout(
            title="Historical vs Forecasted Demand",
            xaxis_title="Date",
            yaxis_title="Demand (Units)",
            hovermode='x unified',
            height=500,
            showlegend=True
        )

        st.plotly_chart(fig, use_container_width=True)

        # Forecast statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Avg Forecast Demand", f"{forecast_data['forecast'].mean():.1f}")
        with col2:
            st.metric("Max Forecast Demand", f"{forecast_data['forecast'].max():.0f}")
        with col3:
            st.metric("Min Forecast Demand", f"{forecast_data['forecast'].min():.0f}")
        with col4:
            st.metric("Total 90-Day Demand", f"{forecast_data['forecast'].sum():.0f}")

        # Forecast table
        st.subheader("Detailed Forecast Data")
        display_cols = ['date', 'forecast']
        if 'lower_bound' in forecast_data.columns:
            display_cols.extend(['lower_bound', 'upper_bound'])

        st.dataframe(
            forecast_data[display_cols].round(2),
            use_container_width=True,
            hide_index=True
        )


def show_optimization():
    st.header("Inventory Optimization")

    if not hasattr(st.session_state, 'forecast_data') or st.session_state.forecast_data is None:
        st.warning("Please generate a forecast first in the 'Demand Forecasting' section.")
        return

    st.subheader("Optimization Parameters")

    col1, col2, col3 = st.columns(3)
    with col1:
        holding_cost = st.number_input("Holding Cost per Unit ($/unit/day)", value=0.50, min_value=0.01, step=0.01)
        stockout_cost = st.number_input("Stockout Cost per Unit ($)", value=25.0, min_value=0.01, step=0.1)

    with col2:
        lead_time = st.number_input("Lead Time (days)", value=7, min_value=1, step=1)
        order_cost = st.number_input("Fixed Order Cost ($)", value=100.0, min_value=0.01, step=1.0)

    with col3:
        service_level = st.slider("Service Level (%)", min_value=80, max_value=99, value=95, step=1)
        current_inventory = st.number_input("Current Inventory Level", value=500, min_value=0, step=1)

    if st.button("Calculate Optimal Inventory Policy", type="primary"):
        with st.spinner("Optimizing inventory policy..."):
            optimizer = InventoryOptimizer(
                holding_cost=holding_cost,
                stockout_cost=stockout_cost,
                order_cost=order_cost,
                lead_time=lead_time,
                service_level=service_level / 100
            )

            policy = optimizer.optimize(st.session_state.forecast_data)
            st.session_state.optimizer = optimizer
            st.session_state.policy = policy

    if hasattr(st.session_state, 'policy') and st.session_state.policy is not None:
        policy = st.session_state.policy

        st.subheader("📋 Optimal Inventory Policy")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Reorder Point", f"{policy['reorder_point']:.0f} units")
        with col2:
            st.metric("Economic Order Quantity", f"{policy['order_quantity']:.0f} units")
        with col3:
            st.metric("Safety Stock", f"{policy['safety_stock']:.0f} units")
        with col4:
            st.metric("Expected Total Cost", format_currency(policy['total_cost']))

        # Cost breakdown
        st.subheader("📊 Cost Breakdown")
        cost_data = {
            'Cost Type': ['Holding Cost', 'Stockout Cost', 'Order Cost'],
            'Amount ($)': [
                policy.get('holding_cost', 0),
                policy.get('stockout_cost', 0),
                policy.get('order_cost', 0)
            ]
        }

        fig_pie = px.pie(
            values=cost_data['Amount ($)'],
            names=cost_data['Cost Type'],
            title="Cost Distribution"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        # Inventory simulation
        st.subheader("90-Day Inventory Simulation")

        if st.session_state.optimizer:
            simulation = st.session_state.optimizer.simulate_inventory(
                st.session_state.forecast_data,
                policy,
                current_inventory
            )

            if not simulation.empty:
                fig_sim = go.Figure()

                # Inventory levels
                fig_sim.add_trace(go.Scatter(
                    x=simulation['date'],
                    y=simulation['inventory_level'],
                    mode='lines',
                    name='Inventory Level',
                    line=dict(color='#2ca02c', width=2)
                ))

                # Reorder point line
                fig_sim.add_hline(
                    y=policy['reorder_point'],
                    line_dash="dash",
                    line_color="red",
                    annotation_text="Reorder Point"
                )

                # Safety stock line
                fig_sim.add_hline(
                    y=policy['safety_stock'],
                    line_dash="dot",
                    line_color="orange",
                    annotation_text="Safety Stock"
                )

                fig_sim.update_layout(
                    title="Inventory Level Simulation",
                    xaxis_title="Date",
                    yaxis_title="Inventory (Units)",
                    height=500
                )

                st.plotly_chart(fig_sim, use_container_width=True)
            else:
                st.warning("Could not generate inventory simulation.")


def show_cost_analysis():
    st.header("Cost Analysis Dashboard")

    if not hasattr(st.session_state, 'policy'):
        st.warning("Please run inventory optimization first.")
        return

    policy = st.session_state.policy

    # Cost sensitivity analysis
    st.subheader(" Cost Sensitivity Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Holding Cost Impact")
        holding_costs = np.linspace(0.1, 2.0, 20)
        total_costs = []

        for hc in holding_costs:
            temp_optimizer = InventoryOptimizer(
                holding_cost=hc,
                stockout_cost=policy.get('stockout_cost_param', 25.0),
                order_cost=policy.get('order_cost_param', 100.0),
                lead_time=policy.get('lead_time_param', 7),
                service_level=policy.get('service_level_param', 0.95)
            )
            temp_policy = temp_optimizer.optimize(st.session_state.forecast_data)
            total_costs.append(temp_policy['total_cost'])

        fig_holding = px.line(
            x=holding_costs,
            y=total_costs,
            title="Total Cost vs Holding Cost",
            labels={'x': 'Holding Cost ($/unit/day)', 'y': 'Total Cost ($)'}
        )
        st.plotly_chart(fig_holding, use_container_width=True)

    with col2:
        st.subheader("Service Level Impact")
        service_levels = np.linspace(0.85, 0.99, 15)
        reorder_points = []

        for sl in service_levels:
            temp_optimizer = InventoryOptimizer(
                holding_cost=policy.get('holding_cost_param', 0.5),
                stockout_cost=policy.get('stockout_cost_param', 25.0),
                order_cost=policy.get('order_cost_param', 100.0),
                lead_time=policy.get('lead_time_param', 7),
                service_level=sl
            )
            temp_policy = temp_optimizer.optimize(st.session_state.forecast_data)
            reorder_points.append(temp_policy['reorder_point'])

        fig_service = px.line(
            x=service_levels * 100,
            y=reorder_points,
            title="Reorder Point vs Service Level",
            labels={'x': 'Service Level (%)', 'y': 'Reorder Point (Units)'}
        )
        st.plotly_chart(fig_service, use_container_width=True)

    # Cost comparison table
    st.subheader("Cost Comparison")

    scenarios = {
        'Current Optimized': policy,
        'Conservative (99% Service)': None,
        'Aggressive (90% Service)': None
    }

    # Calculate alternative scenarios
    conservative_optimizer = InventoryOptimizer(
        holding_cost=policy.get('holding_cost_param', 0.5),
        stockout_cost=policy.get('stockout_cost_param', 25.0),
        order_cost=policy.get('order_cost_param', 100.0),
        lead_time=policy.get('lead_time_param', 7),
        service_level=0.99
    )
    scenarios['Conservative (99% Service)'] = conservative_optimizer.optimize(st.session_state.forecast_data)

    aggressive_optimizer = InventoryOptimizer(
        holding_cost=policy.get('holding_cost_param', 0.5),
        stockout_cost=policy.get('stockout_cost_param', 25.0),
        order_cost=policy.get('order_cost_param', 100.0),
        lead_time=policy.get('lead_time_param', 7),
        service_level=0.90
    )
    scenarios['Aggressive (90% Service)'] = aggressive_optimizer.optimize(st.session_state.forecast_data)

    comparison_data = []
    for scenario_name, scenario_policy in scenarios.items():
        if scenario_policy:
            comparison_data.append({
                'Scenario': scenario_name,
                'Reorder Point': f"{scenario_policy['reorder_point']:.0f}",
                'Order Quantity': f"{scenario_policy['order_quantity']:.0f}",
                'Safety Stock': f"{scenario_policy['safety_stock']:.0f}",
                'Total Cost': format_currency(scenario_policy['total_cost']),
                'Holding Cost': format_currency(scenario_policy.get('holding_cost', 0)),
                'Stockout Cost': format_currency(scenario_policy.get('stockout_cost', 0))
            })

    st.table(pd.DataFrame(comparison_data))

    # Break-even analysis
    st.subheader("Break-even Analysis")
    st.info("The break-even point shows where holding costs equal stockout costs, indicating the optimal balance.")

    current_holding = policy.get('holding_cost', 0)
    current_stockout = policy.get('stockout_cost', 0)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Current Holding Cost", format_currency(current_holding))
    with col2:
        st.metric("Current Stockout Cost", format_currency(current_stockout))

    if abs(current_holding - current_stockout) / max(current_holding, current_stockout) < 0.1:
        st.success("✅ Current policy achieves good cost balance!")
    elif current_holding > current_stockout:
        st.warning("⚠️ Holding costs exceed stockout costs. Consider reducing inventory levels.")
    else:
        st.warning("⚠️ Stockout costs exceed holding costs. Consider increasing inventory levels.")


if __name__ == "__main__":
    main()
