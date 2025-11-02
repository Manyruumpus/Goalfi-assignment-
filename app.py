import streamlit as st
import pandas as pd
import plotly.express as px
from xgboost import XGBClassifier
import joblib

st.title("Stock Up/Down Prediction Dashboard")

# Load processed data
@st.cache_data
def load_data():
    df = pd.read_csv('processed_stock_data.csv')
    return df

df = load_data()

# Data preview
st.subheader("Data Preview")
st.dataframe(df.tail(10))

# Select test range
split_index = int(0.8 * len(df))
df_test = df.iloc[split_index:].copy()
X_test = df_test.drop(columns=['Date', 'Next_Close', 'Dividends', 'Stock Splits', 'Target'])
y_test = df_test['Target']

# Load or train model (train here for simplicity)
@st.cache_data
def train_model(df):
    from sklearn.model_selection import train_test_split
    drop_cols = ['Date', 'Next_Close', 'Dividends', 'Stock Splits', 'Target']
    X = df.drop(columns=drop_cols)
    y = df['Target']
    split_index = int(0.8 * len(df))
    X_train, y_train = X.iloc[:split_index], y.iloc[:split_index]
    model = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train, y_train)
    return model

model = train_model(df)

# Predict
y_pred = model.predict(X_test)
df_test['Prediction'] = y_pred

# Show metrics
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
acc = accuracy_score(y_test, y_pred)
st.metric("Test Accuracy", f"{acc*100:.2f}%")

st.subheader("Confusion Matrix")
st.write(confusion_matrix(y_test, y_pred))

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# Plot predictions vs actual
fig = px.line(df_test, x='Date', y=['Target', 'Prediction'], labels={'value':'Up (1) / Down (0)'})
st.plotly_chart(fig, use_container_width=True)

# Feature Importance Plot
import numpy as np
import matplotlib.pyplot as plt

feature_names = list(X_test.columns)
importances = model.feature_importances_
indices = np.argsort(importances)[::-1][:10]

fig2, ax = plt.subplots()
ax.barh([feature_names[i] for i in indices[::-1]], importances[indices[::-1]])
ax.set_xlabel("Importance")
ax.set_title("Top 10 Feature Importances")
st.pyplot(fig2)
