import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def fetch_stock_data(ticker, period='2y'):
    """
    Fetch stock data from Yahoo Finance
    ticker: Stock symbol (e.g., 'RELIANCE.NS' for Reliance on NSE)
    period: Time period (default: 2 years)
    """
    print(f"Fetching data for {ticker}...")
    
    # Download data
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    
    # Reset index to make Date a column
    df.reset_index(inplace=True)
    
    # Display basic info
    print(f"\nData fetched successfully!")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"Total rows: {len(df)}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Save to CSV
    filename = f"{ticker.replace('.NS', '')}_stock_data.csv"
    df.to_csv(filename, index=False)
    print(f"\nData saved to {filename}")
    
    return df

if __name__ == "__main__":
    # Using Reliance Industries as example (NIFTY 50 stock)
    ticker = "RELIANCE.NS"
    df = fetch_stock_data(ticker)
