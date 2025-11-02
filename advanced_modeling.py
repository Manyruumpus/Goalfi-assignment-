import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load processed data
df = pd.read_csv('processed_stock_data.csv')

# Feature selection
drop_cols = ['Date', 'Next_Close', 'Dividends', 'Stock Splits', 'Target']
features = [col for col in df.columns if col not in drop_cols]
X = df[features]
y = df['Target']

# TimeSeriesSplit for more robust validation (since it's a time series!)
tscv = TimeSeriesSplit(n_splits=5)
xgb = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')

cv_scores = cross_val_score(xgb, X, y, cv=tscv, scoring='accuracy')
print(f"TimeSeriesSplit Cross-Validation Accuracy Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean()*100:.2f}%")

# Fit on all except last 20% (like before), test on last 20%
split_index = int(0.8 * len(df))
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

xgb.fit(X_train, y_train)
y_pred = xgb.predict(X_test)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print(f"Test Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

import matplotlib.pyplot as plt

# After fitting xgb as before...
feat_importances = xgb.feature_importances_
feature_names = X.columns

# Plot top 15 features
indices = feat_importances.argsort()[::-1][:15]
plt.figure(figsize=(8,6))
plt.barh([feature_names[i] for i in indices[::-1]], feat_importances[indices[::-1]])
plt.xlabel("Feature Importance")
plt.title("Top 15 Features Importance (XGBoost)")
plt.tight_layout()
plt.show()


import pandas as pd
import matplotlib.pyplot as plt

# Load test set results (after prediction steps above)
df = pd.read_csv('processed_stock_data.csv')
split_index = int(0.8 * len(df))
df_test = df.iloc[split_index:].copy()

# Assuming y_pred is the prediction array from previous step
df_test['Prediction'] = y_pred

# Plot predicted vs actual
plt.figure(figsize=(10,5))
plt.plot(df_test['Date'], df_test['Target'], label='Actual (Up=1/Down=0)')
plt.plot(df_test['Date'], df_test['Prediction'], label='Predicted', linestyle='--')
plt.legend()
plt.title('Actual vs Predicted Stock Movements')
plt.xlabel('Date')
plt.ylabel('Up/Down Class')
plt.show()

# Error observation
df_test['Correct'] = (df_test['Target'] == df_test['Prediction'])
accuracy = df_test['Correct'].mean()
print(f"Accuracy on Test Set: {accuracy*100:.2f}%")
print(f"Number of Correct Predictions: {df_test['Correct'].sum()} out of {len(df_test)}")
print("Misclassified Dates and Predictions:")
print(df_test[df_test['Correct'] == False][['Date', 'Target', 'Prediction']].head())
