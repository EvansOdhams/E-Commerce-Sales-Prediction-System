"""
E-Commerce Sales Prediction Web Application
Streamlit UI with Supabase Integration
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from supabase import create_client, Client
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="E-Commerce Sales Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Supabase client
@st.cache_resource
def init_supabase():
    """Initialize Supabase client"""
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_KEY")
    
    if not supabase_url or not supabase_key:
        st.warning("⚠️ Supabase credentials not found. Some features may be limited.")
        return None
    
    try:
        supabase: Client = create_client(supabase_url, supabase_key)
        return supabase
    except Exception as e:
        st.error(f"Error connecting to Supabase: {str(e)}")
        return None

# Load model and preprocessing objects
@st.cache_resource
def load_model():
    """Load the trained model and preprocessing objects"""
    try:
        with open('models/best_sales_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('models/feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        return model, scaler, feature_columns
    except FileNotFoundError:
        st.error("Model files not found. Please ensure model files are in the 'models' directory.")
        return None, None, None

def predict_future_sales(model, scaler, feature_columns, last_date, last_values, days_ahead=30):
    """
    Predict future sales for the next N days
    
    Parameters:
    - model: Trained model
    - scaler: Fitted scaler
    - feature_columns: List of feature column names
    - last_date: Last date in the training data
    - last_values: Dictionary with last known values for lag features
    - days_ahead: Number of days to predict ahead
    """
    predictions = []
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days_ahead, freq='D')
    
    # Initialize with last known values
    current_values = last_values.copy()
    
    for date in future_dates:
        # Create feature vector
        features = {
            'Year': date.year,
            'Month': date.month,
            'Day': date.day,
            'DayOfWeek': date.dayofweek,
            'Quarter': date.quarter,
            'IsWeekend': 1 if date.dayofweek >= 5 else 0,
            'Sales_Lag1': current_values.get('Sales_Lag1', 0),
            'Sales_Lag7': current_values.get('Sales_Lag7', 0),
            'Sales_Lag30': current_values.get('Sales_Lag30', 0),
            'Sales_MA7': current_values.get('Sales_MA7', 0),
            'Sales_MA30': current_values.get('Sales_MA30', 0),
            'Sales_Std7': current_values.get('Sales_Std7', 0),
        }
        
        # Add other features (set to average or last known values)
        for col in feature_columns:
            if col not in features:
                features[col] = current_values.get(col, 0)
        
        # Create DataFrame
        feature_df = pd.DataFrame([features])[feature_columns]
        
        # Scale and predict
        feature_scaled = scaler.transform(feature_df)
        prediction = model.predict(feature_scaled)[0]
        
        predictions.append(max(0, prediction))  # Ensure non-negative
        
        # Update lag values for next iteration
        current_values['Sales_Lag1'] = prediction
        if len(predictions) >= 7:
            current_values['Sales_Lag7'] = predictions[-7]
        if len(predictions) >= 30:
            current_values['Sales_Lag30'] = predictions[-30]
    
    return pd.DataFrame({
        'Date': future_dates,
        'PredictedSales': predictions
    })

def save_prediction_to_supabase(supabase, prediction_data):
    """Save prediction data to Supabase"""
    if supabase is None:
        return False
    
    try:
        # Convert DataFrame to dictionary format
        records = prediction_data.to_dict('records')
        
        # Add timestamp
        for record in records:
            record['created_at'] = datetime.now().isoformat()
            record['Date'] = record['Date'].isoformat() if isinstance(record['Date'], pd.Timestamp) else str(record['Date'])
        
        # Insert into Supabase
        response = supabase.table('sales_predictions').insert(records).execute()
        return True
    except Exception as e:
        st.error(f"Error saving to Supabase: {str(e)}")
        return False

def process_uploaded_data(uploaded_file):
    """Process uploaded CSV file"""
    try:
        df = pd.read_csv(uploaded_file)
        
        # Basic validation
        required_columns = ['InvoiceDate', 'Quantity', 'UnitPrice']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.error(f"Missing required columns: {', '.join(missing_columns)}")
            return None
        
        # Process the data similar to notebook
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        df['TotalSales'] = df['Quantity'] * df['UnitPrice']
        
        # Aggregate to daily level
        daily_sales = df.groupby(df['InvoiceDate'].dt.date).agg({
            'TotalSales': 'sum',
            'Quantity': 'sum',
            'InvoiceNo': 'nunique',
            'CustomerID': 'nunique',
            'StockCode': 'nunique'
        }).rename(columns={
            'InvoiceNo': 'NumTransactions',
            'CustomerID': 'NumCustomers',
            'StockCode': 'NumProducts'
        })
        
        daily_sales.index = pd.to_datetime(daily_sales.index)
        daily_sales = daily_sales.sort_index()
        
        return daily_sales
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        return None

# Main application
def main():
    # Header
    st.markdown('<h1 class="main-header">📊 E-Commerce Sales Prediction System</h1>', unsafe_allow_html=True)
    
    # Initialize Supabase
    supabase = init_supabase()
    
    # Load model
    model, scaler, feature_columns = load_model()
    
    if model is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a page", ["Predictions", "Upload Data", "Historical Data", "About"])
    
    if page == "Predictions":
        st.header("🔮 Sales Predictions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            days_ahead = st.number_input("Days to Predict", min_value=1, max_value=90, value=30, step=1)
        
        with col2:
            last_date_input = st.date_input("Last Known Date", value=datetime.now().date())
        
        # Default values (these should be loaded from your latest data)
        st.subheader("Last Known Values")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            sales_lag1 = st.number_input("Sales (Yesterday)", value=50000.0, step=1000.0)
            sales_lag7 = st.number_input("Sales (7 days ago)", value=48000.0, step=1000.0)
        
        with col2:
            sales_lag30 = st.number_input("Sales (30 days ago)", value=45000.0, step=1000.0)
            sales_ma7 = st.number_input("7-Day Moving Average", value=49000.0, step=1000.0)
        
        with col3:
            sales_ma30 = st.number_input("30-Day Moving Average", value=47000.0, step=1000.0)
            sales_std7 = st.number_input("7-Day Std Dev", value=5000.0, step=500.0)
        
        with col4:
            num_transactions = st.number_input("Num Transactions", value=1000, step=10)
            num_customers = st.number_input("Num Customers", value=800, step=10)
        
        if st.button("Generate Predictions", type="primary"):
            with st.spinner("Generating predictions..."):
                last_date = pd.Timestamp(last_date_input)
                last_values = {
                    'Sales_Lag1': sales_lag1,
                    'Sales_Lag7': sales_lag7,
                    'Sales_Lag30': sales_lag30,
                    'Sales_MA7': sales_ma7,
                    'Sales_MA30': sales_ma30,
                    'Sales_Std7': sales_std7,
                    'Quantity': sales_lag1 / 10,  # Estimate
                    'NumTransactions': num_transactions,
                    'NumCustomers': num_customers,
                    'NumProducts': 1000,  # Default
                    'Year': last_date.year,
                    'Month': last_date.month,
                    'Day': last_date.day,
                    'DayOfWeek': last_date.dayofweek,
                    'Quarter': last_date.quarter,
                    'IsWeekend': 1 if last_date.dayofweek >= 5 else 0,
                    'CustomerDailySales': sales_lag1 / num_customers if num_customers > 0 else 0,
                    'CustomerDailyQuantity': (sales_lag1 / 10) / num_customers if num_customers > 0 else 0,
                    'CustomerDailyTransactions': num_transactions / num_customers if num_customers > 0 else 0,
                }
                
                predictions = predict_future_sales(model, scaler, feature_columns, last_date, last_values, days_ahead)
                
                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Predicted Sales", f"${predictions['PredictedSales'].sum():,.2f}")
                with col2:
                    st.metric("Average Daily Sales", f"${predictions['PredictedSales'].mean():,.2f}")
                with col3:
                    st.metric("Peak Day Sales", f"${predictions['PredictedSales'].max():,.2f}")
                with col4:
                    st.metric("Lowest Day Sales", f"${predictions['PredictedSales'].min():,.2f}")
                
                # Visualize predictions
                fig = px.line(
                    predictions, 
                    x='Date', 
                    y='PredictedSales',
                    title='Future Sales Predictions',
                    labels={'PredictedSales': 'Predicted Sales ($)', 'Date': 'Date'}
                )
                fig.update_traces(line_color='#1f77b4', line_width=3)
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
                
                # Display table
                st.subheader("Detailed Predictions")
                st.dataframe(predictions.style.format({'PredictedSales': '${:,.2f}'}), use_container_width=True)
                
                # Save to Supabase
                if supabase and st.button("Save Predictions to Database"):
                    if save_prediction_to_supabase(supabase, predictions):
                        st.success("✅ Predictions saved to Supabase!")
                    else:
                        st.error("Failed to save predictions.")
                
                # Download option
                csv = predictions.to_csv(index=False)
                st.download_button(
                    label="Download Predictions as CSV",
                    data=csv,
                    file_name=f"sales_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
    
    elif page == "Upload Data":
        st.header("📤 Upload New Data")
        st.write("Upload a CSV file with sales data to get predictions")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            st.success("File uploaded successfully!")
            
            # Process the data
            processed_data = process_uploaded_data(uploaded_file)
            
            if processed_data is not None:
                st.subheader("Processed Data Summary")
                st.dataframe(processed_data.head(10), use_container_width=True)
                
                # Visualize uploaded data
                fig = px.line(
                    processed_data.reset_index(),
                    x='InvoiceDate',
                    y='TotalSales',
                    title='Uploaded Sales Data',
                    labels={'TotalSales': 'Total Sales ($)', 'InvoiceDate': 'Date'}
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Save to Supabase
                if supabase:
                    if st.button("Save Data to Supabase"):
                        try:
                            records = processed_data.reset_index().to_dict('records')
                            for record in records:
                                record['created_at'] = datetime.now().isoformat()
                                record['InvoiceDate'] = record['InvoiceDate'].isoformat() if isinstance(record['InvoiceDate'], pd.Timestamp) else str(record['InvoiceDate'])
                            
                            response = supabase.table('sales_data').insert(records).execute()
                            st.success("✅ Data saved to Supabase!")
                        except Exception as e:
                            st.error(f"Error saving data: {str(e)}")
    
    elif page == "Historical Data":
        st.header("📈 Historical Data")
        
        if supabase:
            try:
                # Fetch historical predictions
                response = supabase.table('sales_predictions').select("*").order('created_at', desc=True).limit(100).execute()
                
                if response.data:
                    df = pd.DataFrame(response.data)
                    st.subheader("Recent Predictions")
                    st.dataframe(df, use_container_width=True)
                else:
                    st.info("No historical predictions found.")
            except Exception as e:
                st.error(f"Error fetching data: {str(e)}")
        else:
            st.warning("Supabase not configured. Cannot fetch historical data.")
    
    else:  # About page
        st.header("ℹ️ About This Application")
        st.markdown("""
        ### E-Commerce Sales Prediction System
        
        This application provides:
        
        - **Sales Predictions**: Forecast future sales using machine learning models
        - **Data Upload**: Upload CSV files for analysis and prediction
        - **Historical Data**: View past predictions stored in Supabase
        
        ### Features
        
        - Multiple ML models (Linear Regression, Random Forest, Gradient Boosting, XGBoost)
        - Time-series forecasting with lag features
        - Interactive visualizations
        - Database integration with Supabase
        
        ### Model Information
        
        The prediction model uses:
        - Time-based features (day, month, quarter, etc.)
        - Lag features (previous day, week, month sales)
        - Rolling statistics (moving averages, standard deviation)
        - Customer aggregated features
        
        ### Data Requirements
        
        CSV files should contain:
        - `InvoiceDate`: Date of transaction
        - `Quantity`: Quantity sold
        - `UnitPrice`: Price per unit
        - `InvoiceNo`: Invoice number (optional)
        - `CustomerID`: Customer identifier (optional)
        - `StockCode`: Product code (optional)
        """)

if __name__ == "__main__":
    main()

