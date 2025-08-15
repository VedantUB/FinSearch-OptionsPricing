import json
import math
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import r2_score

# --- 1. CORE BLACK-SCHOLES FUNCTION ---

def black_scholes(S, K, T, r, sigma, option_type="call"):
    """Calculates the Black-Scholes option price."""
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    if option_type == "call":
        return S * N(d1) - K * math.exp(-r * T) * N(d2)
    elif option_type == "put":
        return K * math.exp(-r * T) * N(-d2) - S * N(-d1)

# --- 2. CONFIGURATION AND DATA LOADING ---

JSON_FILE = "nifty_option_chain.json"
RISK_FREE_RATE = 0.07
ASSUMED_VOLATILITY = 0.15

try:
    with open(JSON_FILE, "r") as f: data = json.load(f)
except FileNotFoundError:
    print(f"Error: The data file '{JSON_FILE}' was not found."); exit()

# --- 3. DATA PREPARATION AND ANALYSIS LOOP ---

records = []
spot_price = data["records"]["underlyingValue"]
timestamp_str = data["records"]["timestamp"]
data_timestamp = datetime.strptime(timestamp_str, "%d-%b-%Y %H:%M:%S")
nearest_expiry_str = data["records"]["expiryDates"][0]
expiry_date = datetime.strptime(nearest_expiry_str, "%d-%b-%Y")
days_to_expiry = (expiry_date - data_timestamp).days
time_to_expiry_years = max(days_to_expiry, 0) / 365.0

for option_data in data["records"]["data"]:
    if option_data["expiryDate"] == nearest_expiry_str:
        strike_price = option_data["strikePrice"]
        market_call, bs_iv_call, bs_const_call = None, None, None
        market_put, bs_iv_put, bs_const_put = None, None, None
        if "CE" in option_data:
            call_option = option_data["CE"]; market_call = call_option.get("lastPrice"); call_iv = call_option.get("impliedVolatility", 0)
            if market_call is not None and market_call > 0:
                if call_iv > 0: bs_iv_call = black_scholes(spot_price, strike_price, time_to_expiry_years, RISK_FREE_RATE, call_iv / 100.0, "call")
                bs_const_call = black_scholes(spot_price, strike_price, time_to_expiry_years, RISK_FREE_RATE, ASSUMED_VOLATILITY, "call")
        if "PE" in option_data:
            put_option = option_data["PE"]; market_put = put_option.get("lastPrice"); put_iv = put_option.get("impliedVolatility", 0)
            if market_put is not None and market_put > 0:
                if put_iv > 0: bs_iv_put = black_scholes(spot_price, strike_price, time_to_expiry_years, RISK_FREE_RATE, put_iv / 100.0, "put")
                bs_const_put = black_scholes(spot_price, strike_price, time_to_expiry_years, RISK_FREE_RATE, ASSUMED_VOLATILITY, "put")
        records.append({"Strike": strike_price, "Market Call": market_call, "BS Call (IV)": bs_iv_call, "BS Call (Const)": bs_const_call, "Market Put": market_put, "BS Put (IV)": bs_iv_put, "BS Put (Const)": bs_const_put})

# --- 4. ACCURACY CALCULATION AND RESULTS ---

df = pd.DataFrame(records)
df["Call Error (IV)"] = abs(df["Market Call"] - df["BS Call (IV)"])
df["Put Error (IV)"] = abs(df["Market Put"] - df["BS Put (IV)"])
df["Call Error (Const)"] = abs(df["Market Call"] - df["BS Call (Const)"])
df["Put Error (Const)"] = abs(df["Market Put"] - df["BS Put (Const)"])

# Create clean dataframes by removing rows where a prediction couldn't be made
df_iv_calls = df.dropna(subset=['Market Call', 'BS Call (IV)'])
df_const_calls = df.dropna(subset=['Market Call', 'BS Call (Const)'])
df_iv_puts = df.dropna(subset=['Market Put', 'BS Put (IV)'])
df_const_puts = df.dropna(subset=['Market Put', 'BS Put (Const)'])

# Calculate MAE and RMSE
mae_call_iv = df_iv_calls["Call Error (IV)"].mean(); rmse_call_iv = np.sqrt((df_iv_calls["Call Error (IV)"] ** 2).mean())
mae_put_iv = df_iv_puts["Put Error (IV)"].mean(); rmse_put_iv = np.sqrt((df_iv_puts["Put Error (IV)"] ** 2).mean())
mae_call_const = df_const_calls["Call Error (Const)"].mean(); rmse_call_const = np.sqrt((df_const_calls["Call Error (Const)"] ** 2).mean())
mae_put_const = df_const_puts["Put Error (Const)"].mean(); rmse_put_const = np.sqrt((df_const_puts["Put Error (Const)"] ** 2).mean())

# Calculate R-squared score
r2_call_iv = r2_score(df_iv_calls['Market Call'], df_iv_calls['BS Call (IV)']); r2_call_const = r2_score(df_const_calls['Market Call'], df_const_calls['BS Call (Const)'])
r2_put_iv = r2_score(df_iv_puts['Market Put'], df_iv_puts['BS Put (IV)']); r2_put_const = r2_score(df_const_puts['Market Put'], df_const_puts['BS Put (Const)'])

# Calculate MAPE only on options priced > ₹1.00 to avoid skew
df_mape_iv_calls = df_iv_calls[df_iv_calls['Market Call'] > 1]; df_mape_const_calls = df_const_calls[df_const_calls['Market Call'] > 1]
df_mape_iv_puts = df_iv_puts[df_iv_puts['Market Put'] > 1]; df_mape_const_puts = df_const_puts[df_const_puts['Market Put'] > 1]
mape_call_iv = (abs(df_mape_iv_calls["Call Error (IV)"] / df_mape_iv_calls["Market Call"]) * 100).mean()
mape_call_const = (abs(df_mape_const_calls["Call Error (Const)"] / df_mape_const_calls["Market Call"]) * 100).mean()
mape_put_iv = (abs(df_mape_iv_puts["Put Error (IV)"] / df_mape_iv_puts["Market Put"]) * 100).mean()
mape_put_const = (abs(df_mape_const_puts["Put Error (Const)"] / df_mape_const_puts["Market Put"]) * 100).mean()

# Calculate the price range for traded options
traded_calls = df[df["Market Call"] > 0]["Market Call"]; traded_puts = df[df["Market Put"] > 0]["Market Put"]
call_price_range = (traded_calls.min(), traded_calls.max()) if not traded_calls.empty else (0, 0)
put_price_range = (traded_puts.min(), traded_puts.max()) if not traded_puts.empty else (0, 0)

# --- 5. DISPLAY OUTPUT ---

print(f"--- Analysis Parameters ---")
print(f"Underlying (Nifty50) Spot Price: {spot_price}")
print(f"Data Timestamp: {data_timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Analyzing Options Expiring on: {nearest_expiry_str} ({days_to_expiry} days remaining)")
print("-" * 27 + "\n")

print("--- Market Price Context ---")
print(f"Call Price Range (Traded): ₹{call_price_range[0]:.2f} to ₹{call_price_range[1]:.2f}")
print(f"Put Price Range (Traded):  ₹{put_price_range[0]:.2f} to ₹{put_price_range[1]:.2f}")
print("-" * 27 + "\n")

print("--- Model Accuracy Comparison ---")
print(f"{'Metric':<12} | {'IV Model (Calls)':<18} | {'Const Vol Model (Calls)':<22}")
print("-" * 58)
print(f"{'R-squared':<12} | {r2_call_iv:<17.2%} | {r2_call_const:<22.2%}")
print(f"{'MAE':<12} | ₹{mae_call_iv:<16.2f} | ₹{mae_call_const:<22.2f}")
print(f"{'RMSE':<12} | ₹{rmse_call_iv:<16.2f} | ₹{rmse_call_const:<22.2f}")
print(f"{'MAPE (>₹1)':<12} | {mape_call_iv:<15.2f}% | {mape_call_const:<21.2f}%")
print("\n")
print(f"{'Metric':<12} | {'IV Model (Puts)':<18} | {'Const Vol Model (Puts)':<22}")
print("-" * 58)
print(f"{'R-squared':<12} | {r2_put_iv:<17.2%} | {r2_put_const:<22.2%}")
print(f"{'MAE':<12} | ₹{mae_put_iv:<16.2f} | ₹{mae_put_const:<22.2f}")
print(f"{'RMSE':<12} | ₹{rmse_put_iv:<16.2f} | ₹{rmse_put_const:<22.2f}")
print(f"{'MAPE (>₹1)':<12} | {mape_put_iv:<15.2f}% | {mape_put_const:<21.2f}%")
print("-" * 27 + "\n")

print("--- Sample Comparison Table (At-the-Money Options) ---")
atm_strikes_df = df.iloc[(df['Strike'] - spot_price).abs().argsort()[:10]].sort_values(by="Strike")
print(atm_strikes_df[['Strike', 'Market Call', 'BS Call (IV)', 'BS Call (Const)']].to_string(index=False, float_format="%.2f"))