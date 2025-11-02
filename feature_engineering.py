import pandas as pd
import numpy as np
import ta

def load_and_clean_data(filename):
    """Load data and handle missing values"""
    print("Loading data...")
    df = pd.read_csv(filename)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    print(f"Initial shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    
    # Handle missing values
    df = df.dropna()
    print(f"Shape after removing missing values: {df.shape}")
    
    return df

def create_target(df):
    """Create target variable: 1 if next day close > today close, else 0"""
    df['Next_Close'] = df['Close'].shift(-1)
    df['Target'] = (df['Next_Close'] > df['Close']).astype(int)
    df = df[:-1]  # Remove last row (no next day data)
    print(f"\nTarget distribution:\n{df['Target'].value_counts()}")
    return df

def add_technical_indicators(df):
    """Add technical indicators as features"""
    print("\nAdding technical indicators...")
    
    # Price-based features
    df['Returns'] = df['Close'].pct_change()
    df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Moving Averages
    df['SMA_5'] = ta.trend.sma_indicator(df['Close'], window=5)
    df['SMA_10'] = ta.trend.sma_indicator(df['Close'], window=10)
    df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
    df['EMA_12'] = ta.trend.ema_indicator(df['Close'], window=12)
    df['EMA_26'] = ta.trend.ema_indicator(df['Close'], window=26)
    
    # RSI
    df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
    
    # MACD
    macd = ta.trend.MACD(df['Close'])
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()
    df['MACD_Diff'] = macd.macd_diff()
    
    # Bollinger Bands
    bollinger = ta.volatility.BollingerBands(df['Close'])
    df['BB_High'] = bollinger.bollinger_hband()
    df['BB_Low'] = bollinger.bollinger_lband()
    df['BB_Mid'] = bollinger.bollinger_mavg()
    
    # Volume indicators
    df['Volume_SMA_20'] = ta.trend.sma_indicator(df['Volume'], window=20)
    df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA_20']
    
    # Volatility
    df['ATR'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'])
    
    # Lag features
    for lag in [1, 2, 3, 5]:
        df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
        df[f'Volume_Lag_{lag}'] = df['Volume'].shift(lag)
        df[f'Returns_Lag_{lag}'] = df['Returns'].shift(lag)
    
    # Drop NaN values created by indicators
    df = df.dropna()
    
    print(f"Shape after feature engineering: {df.shape}")
    print(f"Total features: {df.shape[1]}")
    
    return df

if __name__ == "__main__":
    # Load and process data
    df = load_and_clean_data('RELIANCE_stock_data.csv')
    df = create_target(df)
    df = add_technical_indicators(df)
    
    # Save processed data
    df.to_csv('processed_stock_data.csv', index=False)
    print("\nProcessed data saved to 'processed_stock_data.csv'")
    print(f"\nFeature columns: {list(df.columns)}")
