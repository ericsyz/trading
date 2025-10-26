import pandas as pd
import matplotlib.pyplot as plt
import datetime as dt
import os
import numpy as np
from helpers import calc_z_score

def modify_and_plot_range(
    csv_path: str, focus="all", period=None, z_threshold=None, window=None, start_end_times: tuple = None):
    """
    What to type for period:
        - hour: "2022-01-03 09"
        - day: "2022-01-03"
        - week: "2022-01" or "2022-01-10"
        - month: "2022-01"
        - all: (default)
        - start_end_times: tuple of two strings, e.g. ("2022-01-03 09:00:00", "2022-01-03 15:00:00")
        Filters the data between the two specified times.
    """

    df = pd.read_csv(csv_path)
    df["Time"] = pd.to_datetime(df["Date"] + " " + df["TimeOfDay"])
    df = df.sort_values("Time")

    # Filter based on start and end times if provided
    if start_end_times:
        start_time = pd.to_datetime(start_end_times[0])
        end_time = pd.to_datetime(start_end_times[1])
        df = df[(df["Time"] >= start_time) & (df["Time"] <= end_time)]
        period = f"{start_time} to {end_time}"

    # Otherwise, filter based on focus/period
    elif focus == "hour" and period:
        df = df[df["Time"].dt.strftime("%Y-%m-%d %H") == period]
    elif focus == "day" and period:
        df = df[df["Date"] == period]
    elif focus == "week" and period:
        p = pd.to_datetime(period)
        pdate = p.date()
        monday = pd.Timestamp(pdate - dt.timedelta(days=pdate.weekday()))
        sunday = monday + pd.Timedelta(days=7)
        df = df[(df["Time"] >= monday) & (df["Time"] <= sunday)]
        period = monday.strftime("%Y-%m-%d") + " to " + sunday.strftime("%Y-%m-%d")
    elif focus == "month" and period:
        df = df[df["Time"].dt.strftime("%Y-%m") == period]
    elif focus == "all":
        period = "Entire period"
    else:
        raise ValueError("Invalid focus or period. Example: focus='day', period='2022-01-03'")

    if df.empty:
        print("No data found for that period.")
        return

    df.set_index("Time", inplace=True)
    plt.figure(figsize=(12, 5))
    plt.plot(df.index, df["Spot"], color="blue")

    if z_threshold:
        df = calc_z_score(df, window=window)
        up_spikes = df[df["Z_SCORE"] > z_threshold]
        down_spikes = df[-df["Z_SCORE"] > z_threshold]
        plt.scatter(up_spikes.index, up_spikes["Spot"], color="red")
        plt.scatter(down_spikes.index, down_spikes["Spot"], color="green")
        print(up_spikes, down_spikes)

    plt.title(f"Price over Time ({focus}: {period})")
    plt.ylabel("Price")

    return df


    #os.makedirs(output_folder, exist_ok=True)
    #filename = f"spot_{focus}_{period or 'all'}.png".replace(" ", "_").replace(":", "-")
    #output_path = os.path.join(output_folder, filename)
    #plt.savefig(output_path, dpi=300, bbox_inches="tight")
    #plt.close()
    #print(f"Saved plot to {output_path}")

def compute_price_changes(df: pd.DataFrame, horizons=[5,10,50,100,500,1000]):
    """
    Compute average future price changes per trader for buys and sells separately.
    
    Args:
        df: DataFrame with columns Date, TimeOfDay, Spot, BuyTrader, SellTrader
        horizons (list): list of integers representing steps ahead (trades)
    """
    df = df.copy()
    traders = sorted(set(df["BuyTrader"].unique()).union(df["SellTrader"].unique()))
    changes_df = pd.DataFrame({"ID": traders})

    for N in horizons:
        # Shift Spot column by -N to get the price N trades ahead
        df[f"Spot_next_{N}"] = df["Spot"].shift(-N)
        
        # Price change
        df[f"change_{N}"] = df[f"Spot_next_{N}"] - df["Spot"]

        # Average per trader
        def avg_buy(trader_id):
            mask = df["BuyTrader"] == trader_id
            return df.loc[mask, f"change_{N}"].mean()
        
        def avg_sell(trader_id):
            mask = df["SellTrader"] == trader_id
            return df.loc[mask, f"change_{N}"].mean()

        changes_df[f"Buy_After_{N}"] = changes_df["ID"].apply(avg_buy)
        changes_df[f"Sell_After_{N}"] = changes_df["ID"].apply(avg_sell)

    return changes_df

def compute_pnl_and_returns(df: pd.DataFrame):
    """
    Compute realized and unrealized PnL per trader, allowing short positions,
    calculate average realized PnL per trade, plus returns, volatility, and standard error.
    """
    traders = sorted(set(df["BuyTrader"].unique()).union(df["SellTrader"].unique()))
    
    # Initialize dicts
    positions = {t: 0 for t in traders}       # positive = long, negative = short
    avg_prices = {t: 0.0 for t in traders}   # weighted avg entry price
    realized_pnl = {t: 0.0 for t in traders}
    trade_counts = {t: 0 for t in traders}   # number of trades used to compute avg PnL
    realized_returns = {t: [] for t in traders}  # list of returns per trade

    for idx, row in df.iterrows():
        spot = row["Spot"]

        # BUY
        buy = row["BuyTrader"]
        if not pd.isna(buy):
            pos = positions[buy]
            avg = avg_prices[buy]
            if pos >= 0:
                # increasing long
                new_pos = pos + 1
                new_avg = (pos*avg + spot)/new_pos if new_pos != 0 else 0.0
            else:
                # reducing short
                pnl = avg - spot
                realized_pnl[buy] += pnl
                trade_counts[buy] += 1
                realized_returns[buy].append(pnl / avg if avg != 0 else 0.0)
                new_pos = pos + 1
                if new_pos > 0:
                    new_avg = spot
                else:
                    new_avg = avg
            positions[buy] = new_pos
            avg_prices[buy] = new_avg

        # SELL
        sell = row["SellTrader"]
        if not pd.isna(sell):
            pos = positions[sell]
            avg = avg_prices[sell]
            if pos <= 0:
                # increasing short
                new_pos = pos - 1
                new_avg = (abs(pos)*avg + spot)/abs(new_pos) if new_pos != 0 else 0.0
            else:
                # reducing long
                pnl = spot - avg
                realized_pnl[sell] += pnl
                trade_counts[sell] += 1
                realized_returns[sell].append(pnl / avg if avg != 0 else 0.0)
                new_pos = pos - 1
                if new_pos < 0:
                    new_avg = spot
                else:
                    new_avg = avg
            positions[sell] = new_pos
            avg_prices[sell] = new_avg

    # Compute unrealized PnL at last Spot and returns metrics
    last_spot = df["Spot"].iloc[-1]
    pnl_results = []
    for t in traders:
        pos = positions[t]
        avg = avg_prices[t]
        if pos > 0:
            unrealized = pos * (last_spot - avg)
        elif pos < 0:
            unrealized = abs(pos) * (avg - last_spot)
        else:
            unrealized = 0.0
        total = realized_pnl[t] + unrealized
        avg_realized_per_trade = realized_pnl[t] / trade_counts[t] if trade_counts[t] > 0 else 0.0

        # Compute return metrics
        returns_list = realized_returns[t]
        mean_return = np.mean(returns_list) if returns_list else 0.0
        volatility = np.std(returns_list, ddof=1) if len(returns_list) > 1 else 0.0
        std_error = volatility / np.sqrt(len(returns_list)) if len(returns_list) > 0 else 0.0

        pnl_results.append({
            "ID": t,
            "Realized_PnL": realized_pnl[t],
            "Unrealized_PnL": unrealized,
            "Total_PnL": total,
            "Avg_Realized_PnL_per_Trade": avg_realized_per_trade,
            "Avg_Realized_Return": mean_return,
            "Return_Volatility": volatility,
            "Return_SE": std_error
        })

    pnl_df = pd.DataFrame(pnl_results)
    return pnl_df

def compute_hold_returns(df, window):
    """
    df: historical trades with columns Date, TimeOfDay, Spot, BuyTrader, SellTrader
    """
    df = df.copy()
    df = df.sort_values(["Date", "TimeOfDay"]).reset_index(drop=True)
    
    results = []
    
    for H in window:
        df[f'FutureSpot_{H}m'] = df['Spot'].shift(-H)  # approximate H as number of rows if 1 row ~ 1 minute
        df[f'Return_{H}m'] = 0.0
        
        for idx, row in df.iterrows():
            buyer = row['BuyTrader']
            seller = row['SellTrader']
            spot_now = row['Spot']
            spot_future = row.get(f'FutureSpot_{H}m', np.nan)
            
            if pd.isna(spot_future):
                continue
            
            # Opposite-side returns
            results.append({
                "TraderID": buyer,
                "Side": "Buy",
                "H": H,
                "Return": spot_now - spot_future  # shorting against buyer
            })
            results.append({
                "TraderID": seller,
                "Side": "Sell",
                "H": H,
                "Return": spot_future - spot_now  # buying against seller
            })
    
    results_df = pd.DataFrame(results)

    summary = results_df.groupby(['TraderID','Side','H'])['Return'].agg(
        Mean='mean', Std='std', Count='count'
    ).reset_index()
    summary['SE'] = summary['Std'] / np.sqrt(summary['Count'])
    summary['T'] = summary['Mean'] / summary['SE']
    summary['CI_lower'] = summary['Mean'] - 1.96*summary['SE']
    summary['CI_upper'] = summary['Mean'] + 1.96*summary['SE']
    return summary

