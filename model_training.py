import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load processed data
df = pd.read_csv('processed_stock_data.csv')

# Drop columns not needed for modeling
drop_cols = ['Date', 'Next_Close', 'Dividends', 'Stock Splits', 'Target']
features = [col for col in df.columns if col not in drop_cols]
X = df[features]
y = df['Target']

# Split (chronological order for time series)
split_index = int(0.8 * len(df))
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

# Model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Prediction and evaluation
y_pred = clf.predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print(f"\nAccuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
