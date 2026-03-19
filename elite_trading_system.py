import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
from arch import arch_model
from scipy.stats import t

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Elite Trading System", layout="wide")

st.title("Elite Trading + Risk System")

# -----------------------------
# USER INPUTS
# -----------------------------
tickers = st.text_input("Tickers (comma separated)", "AAPL,MSFT,GOOGL")
tickers = [t.strip() for t in tickers.split(",")]

weights = np.array([1/len(tickers)] * len(tickers))

start_date = st.date_input("Start Date", pd.to_datetime("2020-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("2024-01-01"))

sims = st.slider("Monte Carlo Simulations", 100, 2000, 500)
days = st.slider("Simulation Days", 30, 365, 252)

# -----------------------------
# DATA LOADING
# -----------------------------
@st.cache_data
def load_data(tickers, start, end):
    data = yf.download(tickers, start=start, end=end)['Close']
    returns = data.pct_change().dropna()
    return data, returns

prices, returns = load_data(tickers, start_date, end_date)

# -----------------------------
# GARCH VOLATILITY
# -----------------------------
def fit_garch(returns):
    vols = []
    for col in returns.columns:
        model = arch_model(returns[col]*100, p=1, q=1)
        fitted = model.fit(disp='off')
        vols.append(fitted.conditional_volatility.iloc[-1])
    return np.array(vols)

vols = fit_garch(returns)

# -----------------------------
# CORRELATED FAT-TAIL SHOCKS
# -----------------------------
def generate_shocks(corr, sims, df=5):
    chol = np.linalg.cholesky(corr)
    z = t.rvs(df, size=(sims, corr.shape[0]))
    return z @ chol.T

corr = returns.corr()

# -----------------------------
# MONTE CARLO SIMULATION
# -----------------------------
def simulate(prices, vols, corr, sims, days):
    num_assets = len(prices.columns)
    last_prices = prices.iloc[-1].values

    paths = np.zeros((days, sims, num_assets))
    paths[0] = last_prices

    for t_step in range(1, days):
        shocks = generate_shocks(corr, sims)

        for i in range(num_assets):
            paths[t_step,:,i] = paths[t_step-1,:,i] * np.exp(
                vols[i]/100 * shocks[:,i]
            )

    return paths

paths = simulate(prices, vols, corr, sims, days)
portfolio_paths = np.sum(paths * weights, axis=2)

# -----------------------------
# STRATEGY (Momentum)
# -----------------------------
def generate_signals(prices):
    returns = prices.pct_change()
    momentum = returns.rolling(20).mean()
    signals = np.where(momentum > 0, 1, -1)
    return pd.DataFrame(signals, index=prices.index, columns=prices.columns)

signals = generate_signals(prices)

# -----------------------------
# BACKTEST
# -----------------------------
def backtest(prices, signals, weights):
    returns = prices.pct_change().dropna()
    strat_returns = (returns * signals.shift(1)) @ weights
    equity = (1 + strat_returns).cumprod()
    return equity

equity_curve = backtest(prices, signals, weights)

# -----------------------------
# RISK METRICS
# -----------------------------
final_vals = portfolio_paths[-1]

VaR_95 = np.percentile(final_vals, 5)
CVaR_95 = final_vals[final_vals <= VaR_95].mean()

# -----------------------------
# UI DISPLAY
# -----------------------------
col1, col2 = st.columns(2)

# LEFT: Price Chart
with col1:
    st.subheader("Price Data")
    st.line_chart(prices)

# RIGHT: Equity Curve
with col2:
    st.subheader("Strategy Equity")
    st.line_chart(equity_curve)

# Monte Carlo Plot
st.subheader("Monte Carlo Simulation")
fig1, ax1 = plt.subplots()
ax1.plot(portfolio_paths)
st.pyplot(fig1)

# Distribution Plot
st.subheader("Portfolio Distribution")
fig2, ax2 = plt.subplots()
ax2.hist(final_vals, bins=50)
ax2.axvline(VaR_95, linestyle='dashed')
st.pyplot(fig2)

# Risk Metrics
st.subheader("Risk Metrics")
st.write(f"VaR 95%: {VaR_95:.2f}")
st.write(f"CVaR 95%: {CVaR_95:.2f}")

# -----------------------------
# PAPER TRADING (SIMULATED)
# -----------------------------
st.subheader("Paper Trading Signals")

latest_signal = signals.iloc[-1]

for ticker, signal in latest_signal.items():
    action = "BUY" if signal == 1 else "SELL"
    st.write(f"{ticker}: {action}")
