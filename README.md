# E-Commerce Sales Prediction System

A comprehensive data integration and prediction system for e-commerce platforms that integrates data from multiple sources and applies machine learning techniques to predict future sales.

## 🚀 Features

- **Data Integration**: Integrates sales, customer, and product data from multiple sources
- **Data Cleaning**: Handles missing values, outliers, and duplicate records
- **Exploratory Data Analysis**: Comprehensive EDA with visualizations
- **Feature Engineering**: Creates time-based, lag, and aggregated features
- **Multiple ML Models**: Implements Linear Regression, Random Forest, Gradient Boosting, and XGBoost
- **Web Interface**: Streamlit-based UI for predictions and data upload
- **Database Integration**: Supabase for data storage and retrieval
- **Model Evaluation**: Cross-validation and comprehensive metrics

## 📁 Project Structure

```
.
├── data/                          # Raw data files
│   ├── Online Retail.xlsx
│   ├── data.csv
│   └── data.zip
├── models/                        # Trained models (create this folder)
│   ├── best_sales_model.pkl
│   ├── scaler.pkl
│   └── feature_columns.pkl
├── COLAB_NOTEBOOK_GUIDE.md       # Complete notebook guide
├── app.py                         # Streamlit application
├── requirements.txt               # Python dependencies
├── setup_supabase.sql            # Database schema
├── .env.example                  # Environment variables template
└── README.md                     # This file
```

## 🛠️ Setup Instructions

### 1. Google Colab Notebook

1. Open Google Colab
2. Upload `COLAB_NOTEBOOK_GUIDE.md` and follow the cell-by-cell instructions
3. Upload your `Online Retail.xlsx` file when prompted
4. Run all cells sequentially
5. Download the trained model files (`best_sales_model.pkl`, `scaler.pkl`, `feature_columns.pkl`)

### 2. Local/Streamlit Setup

#### Prerequisites
- Python 3.8 or higher
- pip package manager

#### Installation Steps

1. **Clone or download this repository**

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up Supabase**
   - Create a project at [supabase.com](https://supabase.com)
   - Go to SQL Editor and run `setup_supabase.sql`
   - Get your project URL and anon key from Settings > API

5. **Configure environment variables**
```bash
cp .env.example .env
# Edit .env and add your Supabase credentials
```

6. **Place model files**
   - Create a `models/` directory
   - Place your trained model files from Colab:
     - `best_sales_model.pkl`
     - `scaler.pkl`
     - `feature_columns.pkl`

7. **Run the Streamlit app**
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📊 Usage

### Google Colab Notebook

1. Follow the `COLAB_NOTEBOOK_GUIDE.md` step-by-step
2. Each cell includes explanations and code
3. Run cells sequentially to build the complete pipeline
4. Download model files at the end

### Streamlit Application

#### Predictions Page
- Enter the number of days to predict
- Provide last known values (sales, transactions, etc.)
- Click "Generate Predictions" to see forecasts
- Save predictions to Supabase or download as CSV

#### Upload Data Page
- Upload a CSV file with sales data
- View processed data and visualizations
- Save data to Supabase for future use

#### Historical Data Page
- View past predictions stored in Supabase
- Analyze prediction history

## 🗄️ Database Schema

The application uses three main tables in Supabase:

1. **sales_data**: Stores uploaded sales transactions
2. **sales_predictions**: Stores generated predictions
3. **model_metadata**: Stores model information and performance metrics

See `setup_supabase.sql` for the complete schema.

## 📈 Model Performance

The system trains and evaluates multiple models:
- **Linear Regression**: Baseline model
- **Random Forest**: Captures non-linear relationships
- **Gradient Boosting**: Handles complex patterns
- **XGBoost**: Optimized gradient boosting

Models are evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Cross-validation

## 🚢 Deployment

### Deploy to Streamlit Cloud

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Set environment variables in the dashboard
5. Deploy!

### Deploy to Render

1. Create a new Web Service on Render
2. Connect your GitHub repository
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. Add environment variables from `.env`
6. Deploy!

## 📝 Data Format

### Input CSV Format

Your CSV file should contain:
- `InvoiceDate`: Date of transaction (YYYY-MM-DD)
- `Quantity`: Quantity sold (integer)
- `UnitPrice`: Price per unit (decimal)
- `InvoiceNo`: Invoice number (optional)
- `CustomerID`: Customer identifier (optional)
- `StockCode`: Product code (optional)
- `Country`: Country name (optional)

## 🔧 Troubleshooting

### Model files not found
- Ensure model files are in the `models/` directory
- Check file names match exactly: `best_sales_model.pkl`, `scaler.pkl`, `feature_columns.pkl`

### Supabase connection errors
- Verify your `.env` file has correct credentials
- Check Supabase project is active
- Ensure tables are created using `setup_supabase.sql`

### Import errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+)

## 📚 Documentation

- **Notebook Guide**: See `COLAB_NOTEBOOK_GUIDE.md` for detailed implementation
- **Problem Statement**: See `.cursor/PROBLEM_STATEMENT.md` for project requirements

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is for educational purposes.

## 👤 Author

Developed for CSC 802 - Systems and Data Integration

---

**Note**: Make sure to train your models in Google Colab first before using the Streamlit app, as the app requires pre-trained model files.

