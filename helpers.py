import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional
import os

def filter_buy_sells(df: pd.DataFrame, trader_id: int, spec: int):
    """Filter for a specific trader, optionally choosing 0 for both buy/sell, 1 for buy, 2 for sell"""

    if spec == 0:
        mask = (df["BuyTrader"] == trader_id) | (df["SellTrader"] == trader_id)
    elif spec == 1:
        mask = (df["BuyTrader"] == trader_id)
    else:
        mask = (df["SellTrader"] == trader_id)
    return df.loc[mask]

def trader_hours_distribution(df: pd.DataFrame, trader_id: int, spec: int):
    """Graph a distribution over the trading hours by trader"""

    filtered_df = filter_buy_sells(df, trader_id, spec)
    filtered_hourly_df = filtered_df['Time'].dt.hour
    
    plt.figure(figsize=(12,5))
    plt.hist(filtered_hourly_df, bins = 24, range = (9, 16), edgecolor = 'black', alpha = 0.7)
    if spec == 0:
        plt.title(f"Hourly Trading Distribution for Trader {trader_id}")
    elif spec == 1:
        plt.title(f"Hourly Trading Distribution for Trader {trader_id}, Only Buys")
    else:
        plt.title(f"Hourly Trading Distribution for Trader {trader_id}, Only Sells")
    plt.xlabel("Hour of Day")
    plt.ylabel("Number of Trades")
    plt.xticks(range(9, 16))
    plt.grid(True, linestyle = "--", alpha = 0.5)
    plt.show()

def calc_z_score(df: pd.DataFrame, window: int):
    """Calculate rolling z_score depending on window length"""

    rolling_window = df["Spot"].rolling(window = window)
    rolling_mean, rolling_std = rolling_window.mean(), rolling_window.std()

    rolling_z = (df["Spot"] - rolling_mean) / rolling_std
    zscore_df = df.copy()
    zscore_df["Z_SCORE"] = rolling_z
    zscore_df["Z_SCORE"] = zscore_df["Z_SCORE"].fillna(0)
    return zscore_df

def calc_rsi(df: pd.DataFrame, window: int):
    """Calculate RSI to identify overbought/oversold conditions"""

    delta = df["Spot"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()

    avg_gain_smoothed = np.zeros(len(df))
    avg_loss_smoothed = np.zeros(len(df))

    first_valid = window
    avg_gain_smoothed[first_valid] = avg_gain.iloc[first_valid]
    avg_loss_smoothed[first_valid] = avg_loss.iloc[first_valid]

    for i in range(first_valid + 1, len(df)):
        avg_gain_smoothed[i] = (avg_gain_smoothed[i-1] * (window - 1) + gain.iloc[i]) / window
        avg_loss_smoothed[i] = (avg_loss_smoothed[i-1] * (window - 1) + loss.iloc[i]) / window
    
    avg_loss_smoothed[np.isnan(avg_loss_smoothed)] = 1
    with np.errstate(invalid='ignore', divide='ignore'):
        rs = np.where(avg_loss_smoothed == 0, np.nan, avg_gain_smoothed / avg_loss_smoothed)
    rsi = 100 - (100 / (1 + rs))

    rsi_df = df.copy()
    rsi_df['RSI'] = rsi
    rsi_df = rsi_df.dropna(subset=['RSI'])

    return rsi_df

def plot_line_graph(df: pd.DataFrame, y_val: None, y_val_name: str):
    """Plotting line graph over time"""

    df = df.copy()

    if 'Time' not in df.columns:
        df["Time"] = pd.to_datetime(df["Date"] + " " + df["TimeOfDay"])

    plt.figure(figsize=(12, 5))
    plt.plot(df["Time"], df[y_val], color="blue")
    plt.title(f"{y_val_name} over Time")
    plt.ylabel(f"{y_val_name}")

def save_csv(output_folder: str, filename: str, df: Optional[pd.DataFrame] = None, plot: Optional[plt.Figure] = None):
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, filename)
    if df is not None:
        df.to_csv(output_path, index=False)
    if plot is not None:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    #plt.savefig(output_path, dpi=300, bbox_inches="tight")
    #plt.close()
    #print(f"Saved plot to {output_path}")

def read_csv(pathname: str):
    df = pd.read_csv(pathname)
    return df