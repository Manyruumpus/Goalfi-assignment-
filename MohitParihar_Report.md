# Stock Price Movement Prediction – GoalFi Data Science Assignment

**Author:** Mohit Parihar  
**Institute:** IIT Kanpur  
**Role:** Data Science & ML Intern Applicant

---

## **1. Introduction**

This project aims to predict next-day up/down movements for Indian NIFTY 50 stocks using historical OHLCV data and machine learning. The end-to-end pipeline includes data collection, feature engineering, classification, and result visualization.

---

## **2. Workflow Summary**

- Data Collection: Downloaded 2 years of Reliance Industries stock data from Yahoo Finance.
- Data Preprocessing: Cleaned and ordered data chronologically; handled missing values.
- Feature Engineering: Computed over 30 technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, lag features, volume ratios, etc.).
- Train-Test Split: Chronological 80-20 split to respect time series nature.
- Model Training: Baseline Random Forest and XGBoost with TimeSeriesSplit cross-validation.
- Evaluation: Used accuracy, cross-validation, confusion matrix, classification report; visualized model predictions.
- Bonus: Built an interactive Streamlit dashboard for live data analysis.

---

## **3. Results & Analysis**

- **Best Model**: XGBoost Classifier
- **Test Accuracy**: 58.70%
- **Cross-Validation Mean**: 51.32%
- **Top Features**: SMA_5, Close_Lag_1, Low price, MACD indicators

**Visual Insights:**
- Feature importance chart highlighted that short-term moving averages and lag features are most informative.
- Actual vs predicted movement plots demonstrate realistic performance, with a significant proportion (~55%) of up/down days correctly forecasted.

---

## **4. Challenges & Limitations**

- Short-term price movements are influenced by unpredictable, external factors (news, sentiment, macro events) that technical indicators cannot capture.
- Binary prediction for the next day is inherently noisy; accuracy above 60% is challenging and uncommon for such problems.

---

## **5. Future Improvements**

- Incorporate news sentiment, Twitter/social media data
- Add macroeconomic features (interest rates, inflation, sector indices)
- Test deep learning models (LSTM, GRU) for sequential patterns
- Extend prediction window (2-3 days)
- Ensemble and tune models for higher robustness

---

## **6. Dashboard Screenshot**



---

## **7. Conclusion**

This project demonstrates an end-to-end approach to financial time series prediction, proper pipeline structuring, and realistic model assessment, with clear areas for further enhancement.

**All code, analysis, and results are included in** `MohitParihar_DataScienceAssignment.ipynb`.