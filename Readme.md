# Stock Price Movement Prediction - GoalFi Assignment

## Project Overview
This project predicts next-day stock price movements (Up/Down) for Indian equities using machine learning techniques. Built as part of the Data Science & ML Intern assignment for GoalFi at IIT Kanpur.

## Tech Stack
- **Python 3.x**
- **Libraries:** pandas, numpy, scikit-learn, XGBoost, yfinance, ta (technical analysis), matplotlib, seaborn, streamlit, plotly

## Project Structure
stock_prediction_project/
├── data_collection.py # Fetches stock data from Yahoo Finance
├── feature_engineering.py # Creates technical indicators
├── model_training.py # Baseline Random Forest model
├── advanced_modeling.py # XGBoost with cross-validation
├── app.py # Streamlit dashboard (Bonus)
├── processed_stock_data.csv # Processed dataset with features
├── RELIANCE_stock_data.csv # Raw downloaded data
└── README.md # Project documentation



## Features Implemented
- **30+ Technical Indicators:** SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Volume ratios, Lag features
- **Multiple ML Models:** Random Forest, XGBoost
- **Time-Series Cross-Validation:** Using TimeSeriesSplit for robust evaluation
- **Interactive Dashboard:** Streamlit web app with real-time predictions

## Results
- **Best Model:** XGBoost Classifier
- **Test Accuracy:** ~55%
- **Cross-Validation Mean Accuracy:** ~52%

## Key Insights
1. **Top Features:** SMA_5, Close_Lag_1, Low price, MACD indicators
2. **Challenge:** Stock price movements are inherently noisy; 55-60% accuracy is realistic for next-day binary classification
3. **Limitations:** Model uses only technical indicators; sentiment analysis and news data could improve performance

## How to Run

### Setup
python -m venv venv
venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scikit-learn yfinance ta imbalanced-learn xgboost lightgbm streamlit plotly



### Data Collection
python data_collection.py



### Feature Engineering
python feature_engineering.py



### Model Training
python advanced_modeling.py



### Launch Dashboard (Bonus)
streamlit run app.py



## Future Improvements
- Add sentiment analysis from news/social media
- Incorporate macroeconomic indicators
- Try LSTM/GRU for sequential modeling
- Extend prediction window (2-3 days instead of next day)
- Hyperparameter tuning with GridSearchCV

## Author
Mohit Parihar  
IIT Kanpur, Computer Science & Engineering  
Assignment for GoalFi Data Science & ML Intern Position