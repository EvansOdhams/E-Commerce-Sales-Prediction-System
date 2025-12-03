# E-Commerce Sales Prediction - Google Colab Notebook Guide

This guide provides a complete, cell-by-cell implementation for building a data integration and prediction system for e-commerce sales. Follow along as you implement each cell in Google Colab.

---

## Cell 1: Install Required Libraries

```python
# Install all necessary libraries
!pip install pandas numpy scikit-learn matplotlib seaborn plotly xgboost lightgbm supabase python-dotenv -q
```

**Explanation**: We're installing all the libraries we'll need for data processing, visualization, machine learning, and database connectivity. The `-q` flag makes the installation quiet.

---

## Cell 2: Import Libraries

```python
# Import all necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Machine Learning libraries
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
```

**Explanation**: Importing all necessary libraries for data manipulation, visualization, and machine learning. We're using multiple ML algorithms to compare performance.

---

## Cell 3: Load and Explore Raw Data

```python
# Load the dataset
# Note: Upload the Online Retail.xlsx file to Colab first using the file uploader
from google.colab import files
uploaded = files.upload()

# Read the Excel file
df = pd.read_excel('Online Retail.xlsx')

# Display basic information
print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nFirst 5 rows:")
df.head()
```

**Explanation**: Loading the raw data file. In Colab, you'll need to upload the file first. This gives us our initial view of the data structure.

---

## Cell 4: Initial Data Inspection

```python
# Check data types and missing values
print("=" * 50)
print("DATA TYPES")
print("=" * 50)
print(df.dtypes)
print("\n" + "=" * 50)
print("MISSING VALUES")
print("=" * 50)
missing_values = df.isnull().sum()
missing_percent = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_values,
    'Percentage': missing_percent
})
print(missing_df[missing_df['Missing Count'] > 0])
print("\n" + "=" * 50)
print("BASIC STATISTICS")
print("=" * 50)
print(df.describe())
```

**Explanation**: Understanding the data structure, identifying missing values, and getting basic statistical summaries. This helps us plan our data cleaning strategy.

---

## Cell 5: Data Cleaning - Handle Missing Values

```python
# Create a copy for cleaning
df_clean = df.copy()

# Check missing values in key columns
print("Missing values before cleaning:")
print(df_clean[['CustomerID', 'Description', 'InvoiceDate']].isnull().sum())

# Remove rows where CustomerID is missing (we need customer info for analysis)
df_clean = df_clean.dropna(subset=['CustomerID'])

# Fill missing descriptions with 'Unknown'
df_clean['Description'] = df_clean['Description'].fillna('Unknown')

# Convert InvoiceDate to datetime
df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])

# Remove rows with negative quantities (returns/cancellations will be handled separately)
df_clean = df_clean[df_clean['Quantity'] > 0]

# Remove rows with zero or negative unit prices
df_clean = df_clean[df_clean['UnitPrice'] > 0]

print(f"\nData shape after cleaning: {df_clean.shape}")
print(f"Rows removed: {df.shape[0] - df_clean.shape[0]}")
```

**Explanation**: Cleaning the data by removing invalid entries and handling missing values. We're keeping returns separate for now as they represent different business events.

---

## Cell 6: Handle Duplicates and Outliers

```python
# Check for duplicate rows
print(f"Duplicate rows: {df_clean.duplicated().sum()}")

# Remove exact duplicates
df_clean = df_clean.drop_duplicates()

# Handle outliers in Quantity and UnitPrice using IQR method
def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

# Remove outliers (be careful - we'll keep a reasonable range)
print(f"Shape before outlier removal: {df_clean.shape}")

# Cap extreme values instead of removing (to preserve data volume)
df_clean['Quantity'] = df_clean['Quantity'].clip(upper=df_clean['Quantity'].quantile(0.99))
df_clean['UnitPrice'] = df_clean['UnitPrice'].clip(upper=df_clean['UnitPrice'].quantile(0.99))

print(f"Shape after outlier treatment: {df_clean.shape}")
```

**Explanation**: Removing duplicates and handling outliers. We're capping extreme values rather than removing them to preserve data volume for better model training.

---

## Cell 7: Create Sales Amount Feature

```python
# Create TotalSales feature (Quantity * UnitPrice)
df_clean['TotalSales'] = df_clean['Quantity'] * df_clean['UnitPrice']

# Display summary
print("Sales Summary:")
print(f"Total Sales Amount: ${df_clean['TotalSales'].sum():,.2f}")
print(f"Average Transaction Value: ${df_clean['TotalSales'].mean():.2f}")
print(f"Number of Transactions: {len(df_clean):,}")
```

**Explanation**: Creating a derived feature that represents the total sales amount per transaction. This will be crucial for our prediction model.

---

## Cell 8: Exploratory Data Analysis - Time-based Analysis

```python
# Extract time-based features
df_clean['Year'] = df_clean['InvoiceDate'].dt.year
df_clean['Month'] = df_clean['InvoiceDate'].dt.month
df_clean['Day'] = df_clean['InvoiceDate'].dt.day
df_clean['DayOfWeek'] = df_clean['InvoiceDate'].dt.dayofweek
df_clean['DayName'] = df_clean['InvoiceDate'].dt.day_name()
df_clean['Hour'] = df_clean['InvoiceDate'].dt.hour
df_clean['Quarter'] = df_clean['InvoiceDate'].dt.quarter

# Monthly sales trend
monthly_sales = df_clean.groupby(['Year', 'Month'])['TotalSales'].sum().reset_index()
monthly_sales['Date'] = pd.to_datetime(monthly_sales[['Year', 'Month']].assign(Day=1))

plt.figure(figsize=(14, 6))
plt.plot(monthly_sales['Date'], monthly_sales['TotalSales'], marker='o', linewidth=2)
plt.title('Monthly Sales Trend', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Total Sales ($)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nMonthly Sales Summary:")
print(monthly_sales.tail(10))
```

**Explanation**: Extracting time-based features and visualizing monthly sales trends. This helps us understand seasonality and patterns in the data.

---

## Cell 9: EDA - Day of Week Analysis

```python
# Sales by day of week
day_sales = df_clean.groupby('DayName')['TotalSales'].sum().reindex([
    'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'
])

plt.figure(figsize=(10, 6))
day_sales.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Total Sales by Day of Week', fontsize=16, fontweight='bold')
plt.xlabel('Day of Week', fontsize=12)
plt.ylabel('Total Sales ($)', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

print("\nSales by Day of Week:")
print(day_sales)
```

**Explanation**: Analyzing sales patterns by day of week to identify which days are most profitable.

---

## Cell 10: EDA - Hourly Sales Pattern

```python
# Sales by hour
hourly_sales = df_clean.groupby('Hour')['TotalSales'].sum()

plt.figure(figsize=(12, 6))
hourly_sales.plot(kind='line', marker='o', linewidth=2, color='coral')
plt.title('Sales by Hour of Day', fontsize=16, fontweight='bold')
plt.xlabel('Hour', fontsize=12)
plt.ylabel('Total Sales ($)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(range(0, 24))
plt.tight_layout()
plt.show()

print("\nPeak Sales Hours:")
print(hourly_sales.nlargest(5))
```

**Explanation**: Understanding hourly sales patterns to identify peak shopping times.

---

## Cell 11: EDA - Geographic Analysis

```python
# Sales by country
country_sales = df_clean.groupby('Country')['TotalSales'].sum().sort_values(ascending=False).head(15)

plt.figure(figsize=(12, 6))
country_sales.plot(kind='barh', color='teal', edgecolor='black')
plt.title('Top 15 Countries by Sales', fontsize=16, fontweight='bold')
plt.xlabel('Total Sales ($)', fontsize=12)
plt.ylabel('Country', fontsize=12)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()

print("\nTop 10 Countries by Sales:")
print(country_sales.head(10))
```

**Explanation**: Analyzing sales by country to understand geographic distribution of customers.

---

## Cell 12: EDA - Product Analysis

```python
# Top products by sales
top_products = df_clean.groupby('Description')['TotalSales'].sum().sort_values(ascending=False).head(20)

plt.figure(figsize=(12, 8))
top_products.plot(kind='barh', color='purple', edgecolor='black')
plt.title('Top 20 Products by Sales', fontsize=16, fontweight='bold')
plt.xlabel('Total Sales ($)', fontsize=12)
plt.ylabel('Product', fontsize=12)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()

print("\nTop 10 Products:")
print(top_products.head(10))
```

**Explanation**: Identifying best-selling products to understand product popularity.

---

## Cell 13: EDA - Customer Behavior Analysis

```python
# Customer purchase frequency
customer_stats = df_clean.groupby('CustomerID').agg({
    'InvoiceNo': 'nunique',
    'TotalSales': 'sum',
    'Quantity': 'sum'
}).rename(columns={
    'InvoiceNo': 'PurchaseFrequency',
    'TotalSales': 'TotalSpent',
    'Quantity': 'TotalItems'
})

customer_stats['AvgOrderValue'] = customer_stats['TotalSpent'] / customer_stats['PurchaseFrequency']

print("Customer Statistics Summary:")
print(customer_stats.describe())

# Visualize customer segments
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].hist(customer_stats['PurchaseFrequency'], bins=50, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Purchase Frequency Distribution', fontweight='bold')
axes[0, 0].set_xlabel('Number of Purchases')
axes[0, 0].set_ylabel('Number of Customers')

axes[0, 1].hist(customer_stats['TotalSpent'], bins=50, color='lightgreen', edgecolor='black')
axes[0, 1].set_title('Total Spending Distribution', fontweight='bold')
axes[0, 1].set_xlabel('Total Spent ($)')
axes[0, 1].set_ylabel('Number of Customers')

axes[1, 0].scatter(customer_stats['PurchaseFrequency'], customer_stats['TotalSpent'], alpha=0.5)
axes[1, 0].set_title('Purchase Frequency vs Total Spending', fontweight='bold')
axes[1, 0].set_xlabel('Purchase Frequency')
axes[1, 0].set_ylabel('Total Spent ($)')

axes[1, 1].hist(customer_stats['AvgOrderValue'], bins=50, color='salmon', edgecolor='black')
axes[1, 1].set_title('Average Order Value Distribution', fontweight='bold')
axes[1, 1].set_xlabel('Average Order Value ($)')
axes[1, 1].set_ylabel('Number of Customers')

plt.tight_layout()
plt.show()
```

**Explanation**: Analyzing customer behavior patterns including purchase frequency, total spending, and average order value to segment customers.

---

## Cell 14: Feature Engineering - Create Aggregated Features

```python
# Create daily aggregated dataset for prediction
daily_sales = df_clean.groupby(df_clean['InvoiceDate'].dt.date).agg({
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

# Add time-based features
daily_sales['Year'] = daily_sales.index.year
daily_sales['Month'] = daily_sales.index.month
daily_sales['Day'] = daily_sales.index.day
daily_sales['DayOfWeek'] = daily_sales.index.dayofweek
daily_sales['Quarter'] = daily_sales.index.quarter
daily_sales['IsWeekend'] = (daily_sales['DayOfWeek'] >= 5).astype(int)

# Add lag features (previous day sales)
daily_sales['Sales_Lag1'] = daily_sales['TotalSales'].shift(1)
daily_sales['Sales_Lag7'] = daily_sales['TotalSales'].shift(7)
daily_sales['Sales_Lag30'] = daily_sales['TotalSales'].shift(30)

# Add rolling statistics
daily_sales['Sales_MA7'] = daily_sales['TotalSales'].rolling(window=7).mean()
daily_sales['Sales_MA30'] = daily_sales['TotalSales'].rolling(window=30).mean()
daily_sales['Sales_Std7'] = daily_sales['TotalSales'].rolling(window=7).std()

# Remove rows with NaN (from lag and rolling features)
daily_sales = daily_sales.dropna()

print(f"Daily sales dataset shape: {daily_sales.shape}")
print("\nFirst few rows:")
daily_sales.head()
```

**Explanation**: Creating aggregated daily features including lag features and rolling statistics. These features help capture temporal patterns and trends.

---

## Cell 15: Feature Engineering - Customer Aggregated Features

```python
# Create customer-level aggregated features
customer_daily = df_clean.groupby([df_clean['InvoiceDate'].dt.date, 'CustomerID']).agg({
    'TotalSales': 'sum',
    'Quantity': 'sum',
    'InvoiceNo': 'nunique'
}).reset_index()

customer_daily.columns = ['Date', 'CustomerID', 'CustomerDailySales', 'CustomerDailyQuantity', 'CustomerDailyTransactions']
customer_daily['Date'] = pd.to_datetime(customer_daily['Date'])

# Merge customer features back to daily sales
daily_sales_with_customers = daily_sales.copy()
daily_sales_with_customers['Date'] = daily_sales_with_customers.index

# Calculate average sales per customer per day
customer_agg = customer_daily.groupby('Date').agg({
    'CustomerDailySales': 'mean',
    'CustomerDailyQuantity': 'mean',
    'CustomerDailyTransactions': 'mean'
}).reset_index()

daily_sales_with_customers = daily_sales_with_customers.merge(
    customer_agg, 
    left_on='Date', 
    right_on='Date', 
    how='left'
)

daily_sales_with_customers = daily_sales_with_customers.set_index('Date')
daily_sales_with_customers = daily_sales_with_customers.fillna(0)

print("Dataset with customer features:")
print(daily_sales_with_customers.head())
print(f"\nShape: {daily_sales_with_customers.shape}")
```

**Explanation**: Adding customer-level aggregated features to capture customer behavior patterns in daily predictions.

---

## Cell 16: Prepare Data for Modeling

```python
# Select features for modeling
feature_columns = [
    'Quantity', 'NumTransactions', 'NumCustomers', 'NumProducts',
    'Year', 'Month', 'Day', 'DayOfWeek', 'Quarter', 'IsWeekend',
    'Sales_Lag1', 'Sales_Lag7', 'Sales_Lag30',
    'Sales_MA7', 'Sales_MA30', 'Sales_Std7',
    'CustomerDailySales', 'CustomerDailyQuantity', 'CustomerDailyTransactions'
]

# Target variable
target_column = 'TotalSales'

# Create modeling dataset
model_data = daily_sales_with_customers[feature_columns + [target_column]].copy()

# Remove any remaining NaN values
model_data = model_data.dropna()

print(f"Modeling dataset shape: {model_data.shape}")
print(f"\nFeatures: {len(feature_columns)}")
print(f"Target: {target_column}")
print("\nFeature summary:")
print(model_data[feature_columns].describe())
```

**Explanation**: Preparing the final dataset for modeling by selecting relevant features and the target variable.

---

## Cell 17: Train-Test Split

```python
# Split data chronologically (important for time series)
split_date = model_data.index.max() - pd.Timedelta(days=60)  # Last 60 days for testing

train_data = model_data[model_data.index <= split_date]
test_data = model_data[model_data.index > split_date]

X_train = train_data[feature_columns]
y_train = train_data[target_column]
X_test = test_data[feature_columns]
y_test = test_data[target_column]

print(f"Training set: {len(X_train)} days ({X_train.index.min()} to {X_train.index.max()})")
print(f"Test set: {len(X_test)} days ({X_test.index.min()} to {X_test.index.max()})")
print(f"\nTraining features shape: {X_train.shape}")
print(f"Test features shape: {X_test.shape}")
```

**Explanation**: Splitting data chronologically to maintain temporal order. This is crucial for time series prediction to avoid data leakage.

---

## Cell 18: Scale Features

```python
# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for better handling
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_columns, index=X_test.index)

print("Features scaled successfully!")
print(f"Training set mean (first 5 features): {X_train_scaled.iloc[:, :5].mean().values}")
print(f"Training set std (first 5 features): {X_train_scaled.iloc[:, :5].std().values}")
```

**Explanation**: Scaling features to ensure all features are on a similar scale, which improves model performance especially for algorithms sensitive to feature scales.

---

## Cell 19: Model 1 - Linear Regression

```python
# Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# Predictions
y_train_pred_lr = lr_model.predict(X_train_scaled)
y_test_pred_lr = lr_model.predict(X_test_scaled)

# Metrics
train_mae_lr = mean_absolute_error(y_train, y_train_pred_lr)
test_mae_lr = mean_absolute_error(y_test, y_test_pred_lr)
train_rmse_lr = np.sqrt(mean_squared_error(y_train, y_train_pred_lr))
test_rmse_lr = np.sqrt(mean_squared_error(y_test, y_test_pred_lr))
train_r2_lr = r2_score(y_train, y_train_pred_lr)
test_r2_lr = r2_score(y_test, y_test_pred_lr)

print("=" * 60)
print("LINEAR REGRESSION RESULTS")
print("=" * 60)
print(f"Training MAE: ${train_mae_lr:,.2f}")
print(f"Test MAE: ${test_mae_lr:,.2f}")
print(f"Training RMSE: ${train_rmse_lr:,.2f}")
print(f"Test RMSE: ${test_rmse_lr:,.2f}")
print(f"Training R²: {train_r2_lr:.4f}")
print(f"Test R²: {test_r2_lr:.4f}")
```

**Explanation**: Training a Linear Regression model as a baseline. This simple model helps us understand the linear relationships in the data.

---

## Cell 20: Model 2 - Random Forest

```python
# Random Forest Regressor
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)

# Predictions
y_train_pred_rf = rf_model.predict(X_train_scaled)
y_test_pred_rf = rf_model.predict(X_test_scaled)

# Metrics
train_mae_rf = mean_absolute_error(y_train, y_train_pred_rf)
test_mae_rf = mean_absolute_error(y_test, y_test_pred_rf)
train_rmse_rf = np.sqrt(mean_squared_error(y_train, y_train_pred_rf))
test_rmse_rf = np.sqrt(mean_squared_error(y_test, y_test_pred_rf))
train_r2_rf = r2_score(y_train, y_train_pred_rf)
test_r2_rf = r2_score(y_test, y_test_pred_rf)

print("=" * 60)
print("RANDOM FOREST RESULTS")
print("=" * 60)
print(f"Training MAE: ${train_mae_rf:,.2f}")
print(f"Test MAE: ${test_mae_rf:,.2f}")
print(f"Training RMSE: ${train_rmse_rf:,.2f}")
print(f"Test RMSE: ${test_rmse_rf:,.2f}")
print(f"Training R²: {train_r2_rf:.4f}")
print(f"Test R²: {test_r2_rf:.4f}")

# Feature importance
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))
```

**Explanation**: Training a Random Forest model which can capture non-linear relationships and feature interactions. We also examine feature importance to understand which features matter most.

---

## Cell 21: Model 3 - Gradient Boosting

```python
# Gradient Boosting Regressor
gb_model = GradientBoostingRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)

gb_model.fit(X_train_scaled, y_train)

# Predictions
y_train_pred_gb = gb_model.predict(X_train_scaled)
y_test_pred_gb = gb_model.predict(X_test_scaled)

# Metrics
train_mae_gb = mean_absolute_error(y_train, y_train_pred_gb)
test_mae_gb = mean_absolute_error(y_test, y_test_pred_gb)
train_rmse_gb = np.sqrt(mean_squared_error(y_train, y_train_pred_gb))
test_rmse_gb = np.sqrt(mean_squared_error(y_test, y_test_pred_gb))
train_r2_gb = r2_score(y_train, y_train_pred_gb)
test_r2_gb = r2_score(y_test, y_test_pred_gb)

print("=" * 60)
print("GRADIENT BOOSTING RESULTS")
print("=" * 60)
print(f"Training MAE: ${train_mae_gb:,.2f}")
print(f"Test MAE: ${test_mae_gb:,.2f}")
print(f"Training RMSE: ${train_rmse_gb:,.2f}")
print(f"Test RMSE: ${test_rmse_gb:,.2f}")
print(f"Training R²: {train_r2_gb:.4f}")
print(f"Test R²: {test_r2_gb:.4f}")
```

**Explanation**: Training a Gradient Boosting model, which often performs well on structured data and can capture complex patterns.

---

## Cell 22: Model 4 - XGBoost

```python
# XGBoost Regressor
xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train_scaled, y_train)

# Predictions
y_train_pred_xgb = xgb_model.predict(X_train_scaled)
y_test_pred_xgb = xgb_model.predict(X_test_scaled)

# Metrics
train_mae_xgb = mean_absolute_error(y_train, y_train_pred_xgb)
test_mae_xgb = mean_absolute_error(y_test, y_test_pred_xgb)
train_rmse_xgb = np.sqrt(mean_squared_error(y_train, y_train_pred_xgb))
test_rmse_xgb = np.sqrt(mean_squared_error(y_test, y_test_pred_xgb))
train_r2_xgb = r2_score(y_train, y_train_pred_xgb)
test_r2_xgb = r2_score(y_test, y_test_pred_xgb)

print("=" * 60)
print("XGBOOST RESULTS")
print("=" * 60)
print(f"Training MAE: ${train_mae_xgb:,.2f}")
print(f"Test MAE: ${test_mae_xgb:,.2f}")
print(f"Training RMSE: ${train_rmse_xgb:,.2f}")
print(f"Test RMSE: ${test_rmse_xgb:,.2f}")
print(f"Training R²: {train_r2_xgb:.4f}")
print(f"Test R²: {test_r2_xgb:.4f}")
```

**Explanation**: Training an XGBoost model, which is known for excellent performance on tabular data and handles missing values well.

---

## Cell 23: Model Comparison

```python
# Compare all models
models_comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest', 'Gradient Boosting', 'XGBoost'],
    'Train MAE': [train_mae_lr, train_mae_rf, train_mae_gb, train_mae_xgb],
    'Test MAE': [test_mae_lr, test_mae_rf, test_mae_gb, test_mae_xgb],
    'Train RMSE': [train_rmse_lr, train_rmse_rf, train_rmse_gb, train_rmse_xgb],
    'Test RMSE': [test_rmse_lr, test_rmse_rf, test_rmse_gb, test_rmse_xgb],
    'Train R²': [train_r2_lr, train_r2_rf, train_r2_gb, train_r2_xgb],
    'Test R²': [test_r2_lr, test_r2_rf, test_r2_gb, test_r2_xgb]
})

print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)
print(models_comparison.to_string(index=False))

# Visualize comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# MAE comparison
axes[0].bar(models_comparison['Model'], models_comparison['Test MAE'], color=['skyblue', 'lightgreen', 'coral', 'purple'])
axes[0].set_title('Test MAE Comparison', fontweight='bold', fontsize=14)
axes[0].set_ylabel('Mean Absolute Error ($)')
axes[0].tick_params(axis='x', rotation=45)
axes[0].grid(axis='y', alpha=0.3)

# R² comparison
axes[1].bar(models_comparison['Model'], models_comparison['Test R²'], color=['skyblue', 'lightgreen', 'coral', 'purple'])
axes[1].set_title('Test R² Comparison', fontweight='bold', fontsize=14)
axes[1].set_ylabel('R² Score')
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()

# Select best model
best_model_idx = models_comparison['Test R²'].idxmax()
best_model_name = models_comparison.loc[best_model_idx, 'Model']
print(f"\nBest Model: {best_model_name}")
```

**Explanation**: Comparing all models to select the best performing one based on test metrics. Visualization helps us see the differences clearly.

---

## Cell 24: Cross-Validation

```python
# Perform Time Series Cross-Validation on best model
# Using TimeSeriesSplit to maintain temporal order
tscv = TimeSeriesSplit(n_splits=5)

# Select best model based on previous comparison
best_model = rf_model  # Update this based on your best model

cv_scores = cross_val_score(
    best_model, 
    X_train_scaled, 
    y_train, 
    cv=tscv, 
    scoring='neg_mean_absolute_error',
    n_jobs=-1
)

print("=" * 60)
print("CROSS-VALIDATION RESULTS")
print("=" * 60)
print(f"CV MAE Scores: {-cv_scores}")
print(f"Mean CV MAE: ${-cv_scores.mean():,.2f}")
print(f"Std CV MAE: ${cv_scores.std():,.2f}")
print(f"95% Confidence Interval: [${-cv_scores.mean() - 1.96*cv_scores.std():,.2f}, ${-cv_scores.mean() + 1.96*cv_scores.std():,.2f}]")
```

**Explanation**: Performing cross-validation to ensure our model generalizes well and doesn't overfit. Time series cross-validation maintains temporal order.

---

## Cell 25: Visualize Predictions

```python
# Use best model for visualization (update based on your best model)
best_predictions = y_test_pred_rf  # Update this
best_model_name = "Random Forest"  # Update this

# Create prediction comparison dataframe
pred_comparison = pd.DataFrame({
    'Date': test_data.index,
    'Actual': y_test.values,
    'Predicted': best_predictions
})

# Plot actual vs predicted
plt.figure(figsize=(16, 6))
plt.plot(pred_comparison['Date'], pred_comparison['Actual'], label='Actual', linewidth=2, marker='o')
plt.plot(pred_comparison['Date'], pred_comparison['Predicted'], label='Predicted', linewidth=2, marker='s', alpha=0.7)
plt.title(f'Actual vs Predicted Sales - {best_model_name}', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Total Sales ($)', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Scatter plot
plt.figure(figsize=(8, 8))
plt.scatter(pred_comparison['Actual'], pred_comparison['Predicted'], alpha=0.6)
plt.plot([pred_comparison['Actual'].min(), pred_comparison['Actual'].max()], 
         [pred_comparison['Actual'].min(), pred_comparison['Actual'].max()], 
         'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Sales ($)', fontsize=12)
plt.ylabel('Predicted Sales ($)', fontsize=12)
plt.title(f'Actual vs Predicted Scatter Plot - {best_model_name}', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

**Explanation**: Visualizing predictions against actual values to assess model performance visually. This helps identify patterns in prediction errors.

---

## Cell 26: Save Model and Preprocessing Objects

```python
# Save the best model and preprocessing objects
import pickle

# Save model
with open('best_sales_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

# Save scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save feature columns list
with open('feature_columns.pkl', 'wb') as f:
    pickle.dump(feature_columns, f)

# Save cleaned and integrated dataset
daily_sales_with_customers.to_csv('cleaned_integrated_dataset.csv')

print("Model and preprocessing objects saved successfully!")
print("Files saved:")
print("- best_sales_model.pkl")
print("- scaler.pkl")
print("- feature_columns.pkl")
print("- cleaned_integrated_dataset.csv")

# Download files
from google.colab import files
files.download('best_sales_model.pkl')
files.download('scaler.pkl')
files.download('feature_columns.pkl')
files.download('cleaned_integrated_dataset.csv')
```

**Explanation**: Saving the trained model and preprocessing objects so we can use them later for predictions. Downloading them for use in deployment.

---

## Cell 27: Future Sales Prediction Function

```python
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
        
        predictions.append(prediction)
        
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

# Example: Predict next 30 days
last_date = model_data.index.max()
last_values = {
    'Sales_Lag1': daily_sales_with_customers['TotalSales'].iloc[-1],
    'Sales_Lag7': daily_sales_with_customers['TotalSales'].iloc[-7] if len(daily_sales_with_customers) >= 7 else 0,
    'Sales_Lag30': daily_sales_with_customers['TotalSales'].iloc[-30] if len(daily_sales_with_customers) >= 30 else 0,
    'Sales_MA7': daily_sales_with_customers['Sales_MA7'].iloc[-1],
    'Sales_MA30': daily_sales_with_customers['Sales_MA30'].iloc[-1],
    'Sales_Std7': daily_sales_with_customers['Sales_Std7'].iloc[-1],
    'Quantity': daily_sales_with_customers['Quantity'].iloc[-1],
    'NumTransactions': daily_sales_with_customers['NumTransactions'].iloc[-1],
    'NumCustomers': daily_sales_with_customers['NumCustomers'].iloc[-1],
    'NumProducts': daily_sales_with_customers['NumProducts'].iloc[-1],
    'CustomerDailySales': daily_sales_with_customers['CustomerDailySales'].iloc[-1],
    'CustomerDailyQuantity': daily_sales_with_customers['CustomerDailyQuantity'].iloc[-1],
    'CustomerDailyTransactions': daily_sales_with_customers['CustomerDailyTransactions'].iloc[-1],
}

future_predictions = predict_future_sales(best_model, scaler, feature_columns, last_date, last_values, days_ahead=30)

print("Future Sales Predictions (Next 30 Days):")
print(future_predictions.head(10))

# Visualize future predictions
plt.figure(figsize=(14, 6))
plt.plot(future_predictions['Date'], future_predictions['PredictedSales'], marker='o', linewidth=2, color='green', label='Predicted')
plt.title('Future Sales Predictions (Next 30 Days)', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Predicted Sales ($)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

**Explanation**: Creating a function to predict future sales and demonstrating it with a 30-day forecast. This function will be used in the deployment interface.

---

## Cell 28: Summary and Challenges

```python
print("=" * 80)
print("PROJECT SUMMARY")
print("=" * 80)
print("\n1. DATA INTEGRATION:")
print("   - Successfully integrated sales, customer, and product data")
print("   - Handled missing values, duplicates, and outliers")
print("   - Created unified dataset with time-based and aggregated features")
print(f"   - Final dataset: {len(model_data)} days of data")

print("\n2. EXPLORATORY DATA ANALYSIS:")
print("   - Analyzed sales trends over time")
print("   - Identified patterns by day of week, hour, and geography")
print("   - Examined customer behavior and product popularity")

print("\n3. FEATURE ENGINEERING:")
print(f"   - Created {len(feature_columns)} features including:")
print("     * Time-based features (day, month, quarter, etc.)")
print("     * Lag features (previous day, week, month sales)")
print("     * Rolling statistics (moving averages, standard deviation)")
print("     * Customer aggregated features")

print("\n4. MODELING:")
print(f"   - Trained and evaluated {len(models_comparison)} models")
print(f"   - Best model: {best_model_name}")
print(f"   - Test R² Score: {models_comparison.loc[models_comparison['Model']==best_model_name, 'Test R²'].values[0]:.4f}")
print(f"   - Test MAE: ${models_comparison.loc[models_comparison['Model']==best_model_name, 'Test MAE'].values[0]:,.2f}")

print("\n5. CHALLENGES FACED:")
print("   - Handling missing CustomerID values (removed incomplete records)")
print("   - Managing temporal dependencies in time series data")
print("   - Creating meaningful lag features without data leakage")
print("   - Balancing model complexity with generalization")
print("   - Handling outliers without losing important data points")

print("\n6. NEXT STEPS:")
print("   - Deploy model as web service (Streamlit/Flask)")
print("   - Integrate with Supabase for data storage")
print("   - Create user interface for predictions")
print("   - Set up automated retraining pipeline")
```

**Explanation**: Summarizing the entire project, key findings, challenges faced, and next steps for deployment.

---

## Notes for Implementation:

1. **Upload Data**: Make sure to upload `Online Retail.xlsx` to Colab before running Cell 3
2. **Model Selection**: Update the best model selection in Cells 23-25 based on your results
3. **Hyperparameter Tuning**: Consider adding a cell for hyperparameter optimization using GridSearchCV or RandomizedSearchCV
4. **Feature Selection**: You may want to experiment with feature selection techniques
5. **Model Ensemble**: Consider creating an ensemble of top-performing models

---

## Additional Optional Cells:

### Cell 29: Hyperparameter Tuning (Optional)

```python
from sklearn.model_selection import RandomizedSearchCV

# Example for Random Forest
param_distributions = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_random = RandomizedSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_distributions,
    n_iter=20,
    cv=tscv,
    scoring='neg_mean_absolute_error',
    random_state=42,
    n_jobs=-1
)

rf_random.fit(X_train_scaled, y_train)
print("Best parameters:", rf_random.best_params_)
print("Best score:", -rf_random.best_score_)
```

---

This completes the comprehensive notebook guide! Follow these cells step-by-step in Google Colab to build your complete data integration and prediction system.

