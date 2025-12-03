-- Supabase Database Schema Setup
-- Run this SQL in your Supabase SQL Editor

-- Table for storing sales data
CREATE TABLE IF NOT EXISTS sales_data (
    id BIGSERIAL PRIMARY KEY,
    InvoiceDate TIMESTAMP NOT NULL,
    TotalSales DECIMAL(10, 2),
    Quantity INTEGER,
    NumTransactions INTEGER,
    NumCustomers INTEGER,
    NumProducts INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Table for storing sales predictions
CREATE TABLE IF NOT EXISTS sales_predictions (
    id BIGSERIAL PRIMARY KEY,
    Date DATE NOT NULL,
    PredictedSales DECIMAL(10, 2) NOT NULL,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Table for storing model metadata
CREATE TABLE IF NOT EXISTS model_metadata (
    id BIGSERIAL PRIMARY KEY,
    model_name VARCHAR(255) NOT NULL,
    model_version VARCHAR(50),
    training_date TIMESTAMP,
    test_r2_score DECIMAL(5, 4),
    test_mae DECIMAL(10, 2),
    test_rmse DECIMAL(10, 2),
    feature_columns JSONB,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Create indexes for better query performance
CREATE INDEX IF NOT EXISTS idx_sales_data_date ON sales_data(InvoiceDate);
CREATE INDEX IF NOT EXISTS idx_sales_data_created ON sales_data(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_date ON sales_predictions(Date);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON sales_predictions(created_at);

-- Enable Row Level Security (RLS) - Optional
-- ALTER TABLE sales_data ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE sales_predictions ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE model_metadata ENABLE ROW LEVEL SECURITY;

-- Create policies for public access (adjust based on your security needs)
-- CREATE POLICY "Allow public read access" ON sales_data FOR SELECT USING (true);
-- CREATE POLICY "Allow public insert access" ON sales_data FOR INSERT WITH CHECK (true);
-- CREATE POLICY "Allow public read access" ON sales_predictions FOR SELECT USING (true);
-- CREATE POLICY "Allow public insert access" ON sales_predictions FOR INSERT WITH CHECK (true);

