"""
E-Commerce Sales Prediction Web Application
Streamlit UI with SQLite Database Integration (No Supabase Required!)
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
import os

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

# Database file path
DB_PATH = "sales_prediction.db"

# Initialize SQLite database
@st.cache_resource
def init_database():
    """Initialize SQLite database and create tables if they don't exist"""
    # Use check_same_thread=False to allow use across Streamlit's threads
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    cursor = conn.cursor()
    
    # Create sales_predictions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sales_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            Date TEXT NOT NULL,
            PredictedSales REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create sales_data table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sales_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            InvoiceDate TEXT NOT NULL,
            TotalSales REAL,
            Quantity INTEGER,
            NumTransactions INTEGER,
            NumCustomers INTEGER,
            NumProducts INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create model_metadata table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            model_version TEXT,
            training_date TEXT,
            test_r2_score REAL,
            test_mae REAL,
            test_rmse REAL,
            feature_columns TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    return conn

# Load model and preprocessing objects
@st.cache_resource
def load_model():
    """Load the trained model and preprocessing objects"""
    try:
        # Load the trained model
        with open('models/best_sales_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load the scaler used during training
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Load the feature columns (must match training)
        with open('models/feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        
        # Verify model is loaded correctly
        if model is None or scaler is None or feature_columns is None:
            raise ValueError("Model components not loaded correctly")
        
        return model, scaler, feature_columns
    except FileNotFoundError as e:
        st.error(f"❌ Model files not found: {str(e)}")
        st.error("Please ensure these files exist in the 'models/' directory:")
        st.error("- best_sales_model.pkl")
        st.error("- scaler.pkl")
        st.error("- feature_columns.pkl")
        return None, None, None
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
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
        
        # Create DataFrame with features in the correct order
        feature_df = pd.DataFrame([features])[feature_columns]
        
        # Scale features using the same scaler from training
        feature_scaled = scaler.transform(feature_df)
        
        # Use the ACTUAL TRAINED MODEL to make prediction (not hardcoded!)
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

def save_prediction_to_db(conn, prediction_data):
    """Save prediction data to SQLite database"""
    try:
        cursor = conn.cursor()
        
        for _, row in prediction_data.iterrows():
            cursor.execute('''
                INSERT INTO sales_predictions (Date, PredictedSales)
                VALUES (?, ?)
            ''', (row['Date'].isoformat() if isinstance(row['Date'], pd.Timestamp) else str(row['Date']), 
                  row['PredictedSales']))
        
        conn.commit()
        return True
    except Exception as e:
        st.error(f"Error saving to database: {str(e)}")
        return False

def get_historical_predictions(conn, limit=100):
    """Get historical predictions from database"""
    try:
        query = f'SELECT * FROM sales_predictions ORDER BY created_at DESC LIMIT {limit}'
        df = pd.read_sql_query(query, conn)
        if not df.empty:
            df['Date'] = pd.to_datetime(df['Date'])
            df['created_at'] = pd.to_datetime(df['created_at'])
        return df
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return pd.DataFrame()

def save_sales_data_to_db(conn, sales_data):
    """Save sales data to SQLite database"""
    try:
        cursor = conn.cursor()
        
        for date, row in sales_data.iterrows():
            cursor.execute('''
                INSERT INTO sales_data (InvoiceDate, TotalSales, Quantity, NumTransactions, NumCustomers, NumProducts)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                date.isoformat() if isinstance(date, pd.Timestamp) else str(date),
                row.get('TotalSales', 0),
                int(row.get('Quantity', 0)),
                int(row.get('NumTransactions', 0)),
                int(row.get('NumCustomers', 0)),
                int(row.get('NumProducts', 0))
            ))
        
        conn.commit()
        return True
    except Exception as e:
        st.error(f"Error saving data: {str(e)}")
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
    
    # Initialize database
    conn = init_database()
    
    # Load model
    model, scaler, feature_columns = load_model()
    
    if model is None:
        st.stop()
    
    # Display model info in sidebar
    with st.sidebar:
        st.divider()
        st.subheader("🤖 Model Information")
        st.success("✅ Model Loaded Successfully")
        st.caption(f"Model Type: {type(model).__name__}")
        st.caption(f"Features: {len(feature_columns)}")
        st.caption("Using trained model for predictions")
    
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
            with st.spinner("Generating predictions using trained ML model..."):
                # Verify model is loaded
                if model is None or scaler is None:
                    st.error("❌ Model not loaded! Please check model files in 'models/' directory.")
                    st.stop()
                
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
                
                # Show model verification
                st.success(f"✅ Predictions generated using {type(model).__name__} model")
                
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
                
                # Save to database
                if st.button("Save Predictions to Database"):
                    if save_prediction_to_db(conn, predictions):
                        st.success("✅ Predictions saved to SQLite database!")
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
                
                # Save to database
                if st.button("Save Data to Database"):
                    if save_sales_data_to_db(conn, processed_data):
                        st.success("✅ Data saved to SQLite database!")
                    else:
                        st.error("Failed to save data.")
    
    elif page == "Historical Data":
        st.header("📈 Historical Data")
        
        # Fetch historical predictions
        df = get_historical_predictions(conn, limit=100)
        
        if not df.empty:
            st.subheader("Recent Predictions")
            st.dataframe(df, use_container_width=True)
            
            # Show database info
            st.info(f"📊 Total predictions stored: {len(df)}")
        else:
            st.info("No historical predictions found. Generate some predictions first!")
    
    else:  # About page
        st.header("ℹ️ About This Application")
        st.markdown("""
        ### E-Commerce Sales Prediction System
        
        This application provides:
        
        - **Sales Predictions**: Forecast future sales using machine learning models
        - **Data Upload**: Upload CSV files for analysis and prediction
        - **Historical Data**: View past predictions stored in SQLite database
        
        ### Features
        
        - Multiple ML models (Linear Regression, Random Forest, Gradient Boosting, XGBoost)
        - Time-series forecasting with lag features
        - Interactive visualizations
        - **SQLite database integration** (no external services required!)
        
        ### Database
        
        This app uses SQLite, a lightweight, file-based database that:
        - Requires no setup or configuration
        - Works completely offline
        - Stores data locally in `sales_prediction.db`
        - Perfect for development and demos
        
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
    
    # Note: Don't close the connection - it's cached and will be reused
    # Closing it causes threading issues in Streamlit

if __name__ == "__main__":
    main()

