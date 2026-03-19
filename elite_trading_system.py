import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model
from scipy.stats import t
from streamlit_autorefresh import st_autorefresh

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Elite Trading System", layout="wide")
st.title("Elite Trading + Risk System (Bloomberg Lite)")

# ---------------- AUTO REFRESH ----------------
refresh_interval = st.slider("Auto Refresh (seconds)", 1, 30, 3)
st_autorefresh(interval=refresh_interval * 1000, key="refresh")

# ---------------- INPUTS ----------------
tickers = st.text_input("Tickers", "AAPL,MSFT,GOOGL").split(",")
tickers = [t.strip() for t in tickers]

weights = np.array([1/len(tickers)] * len(tickers))

# ---------------- FAST DATA FETCH ----------------
@st.cache_data(ttl=2)
def load_data(tickers):
    data = yf.download(tickers, period="5d", interval="1m", progress=False)['Close']
    return data.dropna()

prices = load_data(tickers)

# ---------------- LIVE PRICE PANEL ----------------
st.subheader("Live Market Prices")

cols = st.columns(len(tickers))
latest = prices.iloc[-1]
prev = prices.iloc[-2]

for i, ticker in enumerate(tickers):
    change = latest[i] - prev[i]
    pct = (change / prev[i]) * 100
    cols[i].metric(ticker, f"{latest[i]:.2f}", f"{pct:.2f}%")

# ---------------- RETURNS ----------------
returns = prices.pct_change().dropna()

# ---------------- GARCH VOL ----------------
@st.cache_data(ttl=60)
def get_vols(returns):
    vols = []
    for col in returns.columns:
        model = arch_model(returns[col]*100, p=1, q=1)
        res = model.fit(disp='off')
        vols.append(res.conditional_volatility.iloc[-1])
    return np.array(vols)

vols = get_vols(returns)

corr = returns.corr()

# ---------------- MONTE CARLO ----------------
@st.cache_data(ttl=60)
def simulate(prices, vols, corr, sims=200, days=100):
    num_assets = len(prices.columns)
    last_prices = prices.iloc[-1].values

    paths = np.zeros((days, sims, num_assets))
    paths[0] = last_prices

    chol = np.linalg.cholesky(corr)

    for t in range(1, days):
        shocks = np.random.normal(size=(sims, num_assets))
        shocks = shocks @ chol.T

        for i in range(num_assets):
            paths[t,:,i] = paths[t-1,:,i] * np.exp(
                vols[i]/100 * shocks[:,i]
            )
    return paths

paths = simulate(prices, vols, corr)
portfolio = np.sum(paths * weights, axis=2)

# ---------------- RISK ----------------
final_vals = portfolio[-1]
VaR = np.percentile(final_vals, 5)
CVaR = final_vals[final_vals <= VaR].mean()

# ---------------- CHARTS ----------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Price Chart")
    st.line_chart(prices)

with col2:
    st.subheader("Monte Carlo")
    fig, ax = plt.subplots()
    ax.plot(portfolio)
    st.pyplot(fig)

# ---------------- DISTRIBUTION ----------------
st.subheader("Distribution")
fig2, ax2 = plt.subplots()
ax2.hist(final_vals, bins=40)
ax2.axvline(VaR, linestyle='dashed')
st.pyplot(fig2)

# ---------------- RISK METRICS ----------------
st.subheader("Risk Metrics")
st.write(f"VaR (95%): {VaR:.2f}")
st.write(f"CVaR: {CVaR:.2f}")
