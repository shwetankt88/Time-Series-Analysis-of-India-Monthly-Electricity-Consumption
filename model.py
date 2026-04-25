"""
======================================================================
Time Series Analysis of India Monthly Electricity Consumption
Jaypee Institute of Information Technology, Noida
Course: Time Series Analysis and Forecasting (25B12MA223)
======================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. DATASET
# India Monthly Electricity Consumption (BU)
# Source: Central Electricity Authority (CEA)
# Period: Jan 2012 – Dec 2023 (144 months)
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# 1. DATASET FROM CSV FILE
# ─────────────────────────────────────────────

data = pd.read_csv("india_electricity_consumption.csv")

data.columns = data.columns.str.strip()

data['Date'] = pd.to_datetime(data['Date'])

data.set_index('Date', inplace=True)

# Do NOT use asfreq yet
data.index = pd.DatetimeIndex(data.index).to_period('M').to_timestamp()

data = data.sort_index()

print("=" * 60)
print("DATASET SUMMARY")
print("=" * 60)
print(data.describe())

# ─────────────────────────────────────────────
# 2. SEGMENTATION
# ─────────────────────────────────────────────
pre_covid    = data[:'2020-02']
during_covid = data['2020-03':'2020-12']
post_covid   = data['2021-01':]

print(f"\nPre-COVID    : {len(pre_covid)} months  ({pre_covid.index[0].date()} to {pre_covid.index[-1].date()})")
print(f"During COVID : {len(during_covid)} months  ({during_covid.index[0].date()} to {during_covid.index[-1].date()})")
print(f"Post-COVID   : {len(post_covid)} months  ({post_covid.index[0].date()} to {post_covid.index[-1].date()})")

# ─────────────────────────────────────────────
# 3. SEASONAL DECOMPOSITION
# ─────────────────────────────────────────────
decomp = seasonal_decompose(data['Consumption'], model='additive', period=12)

fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
comps = [('Original',  data['Consumption'], '#1a237e'),
         ('Trend',     decomp.trend,        '#E53935'),
         ('Seasonal',  decomp.seasonal,     '#43A047'),
         ('Residual',  decomp.resid,        '#FB8C00')]
for ax, (label, series, color) in zip(axes, comps):
    ax.plot(series.index, series, color=color, lw=1.4)
    ax.set_ylabel(label, fontsize=10)
    ax.grid(alpha=0.3)
axes[0].set_title('STL Additive Decomposition — India Electricity Consumption', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('decomposition.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nFigure: decomposition.png saved")

# ─────────────────────────────────────────────
# 4. ADF STATIONARITY TESTS
# ─────────────────────────────────────────────
def adf_test(series, name):
    result = adfuller(series.dropna())
    stationary = result[1] < 0.05
    print(f"\nADF Test [{name}]")
    print(f"  ADF Statistic : {result[0]:.4f}")
    print(f"  p-value       : {result[1]:.6f}")
    print(f"  Conclusion    : {'STATIONARY ✓' if stationary else 'NON-STATIONARY ✗'}")
    return result[1]

print("\n" + "=" * 60)
print("STATIONARITY ANALYSIS (ADF TEST)")
print("=" * 60)
adf_test(data['Consumption'], 'Raw Consumption Series')
adf_test(data['Consumption'].diff(12).dropna(), 'Seasonal Difference (D=1, s=12)')
adf_test(data['Consumption'].diff(12).diff(1).dropna(), 'Seasonal + Regular Difference (D=1, d=1)')

# ─────────────────────────────────────────────
# 5. ACF / PACF PLOTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
plot_acf(data['Consumption'], lags=36, ax=axes[0], color='#1a237e')
axes[0].set_title('ACF — Raw Consumption', fontweight='bold')
plot_pacf(data['Consumption'], lags=36, ax=axes[1], color='#E53935')
axes[1].set_title('PACF — Raw Consumption', fontweight='bold')
for ax in axes: ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('acf_pacf_raw.png', dpi=150, bbox_inches='tight')
plt.close()

diff12 = data['Consumption'].diff(12).dropna()
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
plot_acf(diff12, lags=36, ax=axes[0], color='#1a237e')
axes[0].set_title('ACF — Seasonally Differenced (lag-12)', fontweight='bold')
plot_pacf(diff12, lags=36, ax=axes[1], color='#E53935')
axes[1].set_title('PACF — Seasonally Differenced', fontweight='bold')
for ax in axes: ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('acf_pacf_diff.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nFigures: acf_pacf_raw.png, acf_pacf_diff.png saved")

# ─────────────────────────────────────────────
# 6. MODEL FITTING
# ─────────────────────────────────────────────
def fit_models(train, label):
    y = train['Consumption']
    results = {}

    # AR(2)
    ar = AutoReg(y, lags=2).fit()
    results['AR(2)'] = ar

    # MA(1)
    ma = ARIMA(y, order=(0, 0, 1)).fit()
    results['MA(1)'] = ma

    # ARMA(1,1)
    arma = ARIMA(y, order=(1, 0, 1)).fit()
    results['ARMA(1,1)'] = arma

    # ARIMA(1,1,1)
    arima = ARIMA(y, order=(1, 1, 1)).fit()
    results['ARIMA(1,1,1)'] = arima

    # SARIMA(1,1,1)(1,1,1,12)
    sarima = SARIMAX(y, order=(1,1,1), seasonal_order=(1,1,1,12)).fit(disp=False)
    results['SARIMA(1,1,1)(1,1,1)12'] = sarima

    print(f"\n--- AIC [{label}] ---")
    for name, model in results.items():
        print(f"  {name:30s}: {model.aic:.4f}")

    return results

print("\n" + "=" * 60)
print("MODEL FITTING — AIC COMPARISON")
print("=" * 60)
models_pre    = fit_models(pre_covid,    'Pre-COVID (Jan 2012 – Feb 2020)')
models_during = fit_models(during_covid, 'During COVID (Mar–Dec 2020)')
models_post   = fit_models(post_covid,   'Post-COVID (Jan 2021 – Dec 2023)')

# ─────────────────────────────────────────────
# 7. RMSE — CROSS-PERIOD FORECASTING
# ─────────────────────────────────────────────
def get_forecast(model, name, steps, train_len):
    if name == 'AR(2)':
        return np.array(model.predict(start=train_len, end=train_len + steps - 1))
    else:
        return np.array(model.forecast(steps))

def rmse(actual, pred):
    n = min(len(actual), len(pred))
    return np.sqrt(mean_squared_error(actual[:n], pred[:n]))

print("\n" + "=" * 60)
print("RMSE — CROSS-PERIOD FORECASTING")
print("=" * 60)

# Pre -> During (10 months)
actual_during = during_covid['Consumption'].values
print("\n--- Pre-COVID models forecasting During-COVID (10 months) ---")
for name, model in models_pre.items():
    if 'SARIMA' not in name:
        try:
            pred = get_forecast(model, name, 10, len(pre_covid))
            r = rmse(actual_during, pred)
            print(f"  {name:30s}: RMSE = {r:.4f} BU")
        except Exception as e:
            print(f"  {name}: ERROR — {e}")

# During -> Post (12 months)
actual_post12 = post_covid['Consumption'].values[:12]
print("\n--- During-COVID models forecasting Post-COVID (12 months) ---")
for name, model in models_during.items():
    if 'SARIMA' not in name:
        try:
            pred = get_forecast(model, name, 12, len(during_covid))
            r = rmse(actual_post12, pred)
            print(f"  {name:30s}: RMSE = {r:.4f} BU")
        except Exception as e:
            print(f"  {name}: ERROR — {e}")

# ─────────────────────────────────────────────
# 8. SARIMA FORECAST — 12 months ahead (2024)
# ─────────────────────────────────────────────
print("\nFitting SARIMA on full dataset for 2024 forecast...")
sarima_full = SARIMAX(data['Consumption'], order=(1,1,1),
                       seasonal_order=(1,1,1,12)).fit(disp=False)
forecast_obj = sarima_full.get_forecast(steps=12)
fc_mean = forecast_obj.predicted_mean
fc_ci   = forecast_obj.conf_int()
future_dates = pd.date_range(start='2024-01', periods=12, freq='MS')

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(data.index[-36:], data['Consumption'].iloc[-36:],
        color='#1a237e', lw=1.8, label='Actual (2021–2023)')
ax.plot(future_dates, fc_mean.values, color='#E53935',
        lw=2, linestyle='--', label='SARIMA Forecast (2024)')
ax.fill_between(future_dates, fc_ci.iloc[:, 0], fc_ci.iloc[:, 1],
                alpha=0.2, color='#E53935', label='95% Confidence Interval')
ax.set_title('SARIMA(1,1,1)(1,1,1)₁₂ — 12-Month Forecast for 2024', fontsize=13, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Consumption (Billion Units)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('sarima_forecast.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure: sarima_forecast.png saved")

print("\n" + "=" * 60)
print("2024 MONTHLY FORECAST (BU)")
print("=" * 60)
months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
for m, f, lo, hi in zip(months, fc_mean.values, fc_ci.iloc[:,0], fc_ci.iloc[:,1]):
    print(f"  {m} 2024: {f:.1f} BU  [95% CI: {lo:.1f} – {hi:.1f}]")

print("\n✅ Analysis complete. All figures and results generated.")
