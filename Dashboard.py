import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# -----------------------
# PAGE SETTINGS
# -----------------------
st.set_page_config(page_title="Stock Dashboard", layout="wide")
st.title("📈 Stock Portfolio Dashboard")

# -----------------------
# USER INPUT
# -----------------------
col1, col2, col3 = st.columns(3)

with col1:
    stock = st.text_input("Stock Symbol", "AAPL").upper()

with col2:
    quantity = st.number_input("Quantity", min_value=1, value=10)

with col3:
    buy_price = st.number_input("Buy Price ($)", min_value=0.01, value=150.0)

# -----------------------
# BUTTON ACTION
# -----------------------
if st.button("Analyze"):

    # Fetch data
    data = yf.download(stock, period="1y")

    if data.empty:
        st.error("❌ Invalid stock symbol or no data found!")
    else:
        # -----------------------
        # CALCULATIONS
        # -----------------------
        current_price = float(data['Close'].iloc[-1])

        investment = quantity * buy_price
        current_value = quantity * current_price
        profit = current_value - investment

        st.divider()

        # -----------------------
        # METRICS
        # -----------------------
        st.subheader("💰 Results")
        m1, m2, m3 = st.columns(3)

        m1.metric("Current Price", f"${current_price:.2f}")
        m2.metric("Current Value", f"${current_value:.2f}")
        m3.metric("Profit / Loss", f"${profit:.2f}", delta=f"{profit:.2f}")

        # -----------------------
        # CHART
        # -----------------------
        st.subheader("📊 Price Trend")
        st.line_chart(data['Close'])

        # -----------------------
        # PREDICTION
        # -----------------------
        st.subheader("🔮 Prediction (Linear Regression)")

        df_pred = data.reset_index()

        y = df_pred['Close'].values.flatten()
        X = np.arange(len(y)).reshape(-1, 1)

        model = LinearRegression()
        model.fit(X, y)

        # Predict 10 days ahead
        future_day = np.array([[len(y) + 10]])
        prediction_array = model.predict(future_day)

        predicted_price = float(prediction_array[0])

        st.info(
            f"📌 Estimated price after 10 days: **${predicted_price:.2f}**"
        )

        st.caption(
            "⚠️ Note: This prediction uses a simple linear regression model and is for educational purposes only."
        )