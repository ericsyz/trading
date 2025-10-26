import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from price import compute_pnl_and_returns

def trader_pair_matrix(df, plot=True):
    """
    Compute direct trader-to-trader interactions:
    counts = how many times trader A traded with trader B
    probs = normalized probabilities (row sums to 1)
    """
    traders = sorted(set(df["BuyTrader"].unique()).union(df["SellTrader"].unique()))
    
    # Initialize count matrix
    counts = pd.DataFrame(0, index=traders, columns=traders)

    # Count each Buy-Sell pair
    for idx, row in df.iterrows():
        buy = row["BuyTrader"]
        sell = row["SellTrader"]
        if pd.notna(buy) and pd.notna(sell):
            counts.at[buy, sell] += 1

    # Normalize to probabilities per buyer (row)
    probs = counts.div(counts.sum(axis=1), axis=0).fillna(0)

    if plot:
        plt.figure(figsize=(8,6))
        sns.heatmap(counts, annot=True, fmt="d", cmap="Blues")
        plt.title("Direct Trader-to-Trader Interaction Counts")
        plt.xlabel("Seller")
        plt.ylabel("Buyer")
        plt.show()

        plt.figure(figsize=(8,6))
        sns.heatmap(probs, annot=True, fmt=".2f", cmap="Reds")
        plt.title("Direct Trader-to-Trader Interaction Probabilities")
        plt.xlabel("Seller")
        plt.ylabel("Buyer")
        plt.show()

    return counts, probs

def trader_transition_analysis(df, plot=True, row_normalize=True):
    """
    Compute trader-to-trader transition matrices based on current trades:
    Entry (i,j) = probability that previous trade involved trader j
    given that current trade involves trader i.
    """
    df = df.sort_values(["Date", "TimeOfDay"]).reset_index(drop=True)
    traders = sorted(set(df["BuyTrader"].unique()).union(df["SellTrader"].unique()))

    # Initialize count matrices
    counts_buy_buy = pd.DataFrame(0, index=traders, columns=traders)
    counts_buy_sell = pd.DataFrame(0, index=traders, columns=traders)
    counts_sell_buy = pd.DataFrame(0, index=traders, columns=traders)
    counts_sell_sell = pd.DataFrame(0, index=traders, columns=traders)

    #for i in range(1, len(df)):
    #    prev_buy = df.at[i-1, "BuyTrader"]
    #    prev_sell = df.at[i-1, "SellTrader"]
    #    curr_buy = df.at[i, "BuyTrader"]
    #    curr_sell = df.at[i, "SellTrader"]

    #    # Previous Buy → Current Buy
    #    if pd.notna(prev_buy) and pd.notna(curr_buy):
    #        counts_buy_buy.at[prev_buy, curr_buy] += 1
    #    # Previous Buy → Current Sell
    #    if pd.notna(prev_buy) and pd.notna(curr_sell):
    #        counts_buy_sell.at[prev_buy, curr_sell] += 1
    #    # Previous Sell → Current Buy
    #    if pd.notna(prev_sell) and pd.notna(curr_buy):
    #        counts_sell_buy.at[prev_sell, curr_buy] += 1
    #    # Previous Sell → Current Sell
    #    if pd.notna(prev_sell) and pd.notna(curr_sell):
    #        counts_sell_sell.at[prev_sell, curr_sell] += 1

    # Start from second trade, compare with previous
    for i in range(1, len(df)):
        prev_buy = df.at[i-1, "BuyTrader"]
        prev_sell = df.at[i-1, "SellTrader"]
        curr_buy = df.at[i, "BuyTrader"]
        curr_sell = df.at[i, "SellTrader"]

        # Current Buy → Previous Buy
        if pd.notna(curr_buy) and pd.notna(prev_buy):
            counts_buy_buy.at[curr_buy, prev_buy] += 1
        # Current Buy → Previous Sell
        if pd.notna(curr_buy) and pd.notna(prev_sell):
            counts_buy_sell.at[curr_buy, prev_sell] += 1
        # Current Sell → Previous Buy
        if pd.notna(curr_sell) and pd.notna(prev_buy):
            counts_sell_buy.at[curr_sell, prev_buy] += 1
        # Current Sell → Previous Sell
        if pd.notna(curr_sell) and pd.notna(prev_sell):
            counts_sell_sell.at[curr_sell, prev_sell] += 1

    # Row-normalized (current-trader-centered)
    if row_normalize:
        probs_buy_buy = counts_buy_buy.div(counts_buy_buy.sum(axis=1), axis=0).fillna(0)
        probs_buy_sell = counts_buy_sell.div(counts_buy_sell.sum(axis=1), axis=0).fillna(0)
        probs_sell_buy = counts_sell_buy.div(counts_sell_buy.sum(axis=1), axis=0).fillna(0)
        probs_sell_sell = counts_sell_sell.div(counts_sell_sell.sum(axis=1), axis=0).fillna(0)

    # Column-normalized (previous-trader-centered)
    else:
        probs_buy_buy = counts_buy_buy.div(counts_buy_buy.sum(axis=0), axis=1).fillna(0)
        probs_buy_sell = counts_buy_sell.div(counts_buy_sell.sum(axis=0), axis=1).fillna(0)
        probs_sell_buy = counts_sell_buy.div(counts_sell_buy.sum(axis=0), axis=1).fillna(0)
        probs_sell_sell = counts_sell_sell.div(counts_sell_sell.sum(axis=0), axis=1).fillna(0)

    if plot:
        matrices = [
            (probs_buy_buy, "Curr Buy → Prev Buy"),
            (probs_buy_sell, "Curr Buy → Prev Sell"),
            (probs_sell_buy, "Curr Sell → Prev Buy"),
            (probs_sell_sell, "Curr Sell → Prev Sell")
        ]
        for mat, title in matrices:
            plt.figure(figsize=(8,6))
            sns.heatmap(mat, annot=True, fmt=".2f", cmap="coolwarm")
            plt.title(f"Trader Transition Probabilities: {title}")
            plt.xlabel("Previous Trader")
            plt.ylabel("Current Trader")
            plt.show()

    return {
        "counts_buy_buy": counts_buy_buy,
        "counts_buy_sell": counts_buy_sell,
        "counts_sell_buy": counts_sell_buy,
        "counts_sell_sell": counts_sell_sell,
        "probs_buy_buy": probs_buy_buy,
        "probs_buy_sell": probs_buy_sell,
        "probs_sell_buy": probs_sell_buy,
        "probs_sell_sell": probs_sell_sell
    }

def trader_pair_pnl(df: pd.DataFrame, window: int):
    """
    Compute realized PnL per trader pair.
    Entry (i,j) = cumulative PnL for buyer i and seller j over the dataset.
    """

    df = df.sort_values(["Date", "TimeOfDay"]).reset_index(drop=True)
    traders = sorted(set(df["BuyTrader"].unique()).union(df["SellTrader"].unique()))

    # Initialize PnL matrix
    pnl_matrix = pd.DataFrame(0.0, index=traders, columns=traders)

    # Simple realized PnL: difference between current and next trade price
    for i in range(len(df) - window):
        curr_price = df.at[i, "Spot"]
        next_price = df.at[i + window, "Spot"]

        buyer = df.at[i, "BuyTrader"]
        seller = df.at[i, "SellTrader"]

        if pd.notna(buyer) and pd.notna(seller):
            pnl_matrix.at[buyer, seller] += next_price - curr_price
            #pnl_matrix.at[seller, buyer] += curr_price - next_price

    return pnl_matrix

def trader_futures(base_df: pd.DataFrame, window: int):
    #FUTURE_STEPS = [1, 5, 10, 20, 50, 100, 200, 500]

    df = base_df.copy()

    #for futures in FUTURE_STEPS:
    df["FutureSpot_" + str(window)] = df["Spot"].shift(-window)
    df["PriceChange_" + str(window)] = df["FutureSpot_" + str(window)] - df["Spot"]

    traders = sorted(df["BuyTrader"].unique())
    metrics = pd.DataFrame(
        0.0,
        index=traders,
        columns=[
            "num_buys", "num_sells", 
            "avg_after_buy", "avg_after_sell", 
            "buy_rate", "sell_rate", "total_hit_rate",
            "Realized_PnL", "Unrealized_PnL", "Total_PnL", "Avg_Realized_PnL_per_Trade",
            "Avg_Realized_Return", "Return_Volatility", "Return_SE"

        ]
    )
    for trader in traders:
        buys = df[df["BuyTrader"] == trader]
        sells = df[df["SellTrader"] == trader]

        num_buys = len(buys)
        num_sells = len(sells)

        avg_after_buy = buys["PriceChange_" + str(window)].mean()
        avg_after_sell = sells["PriceChange_" + str(window)].mean()

        buy_hits = (buys["PriceChange_" + str(window)] > 0).sum()
        sell_hits = (sells["PriceChange_" + str(window)] < 0).sum()
        total_trades = num_buys + num_sells
        buy_hit_rate = buy_hits / num_buys if num_buys > 0 else np.nan
        sell_hit_rate = sell_hits / num_sells if num_sells > 0 else np.nan
        total_hit_rate = (buy_hits + sell_hits) / total_trades if total_trades > 0 else np.nan

        pnl_df = compute_pnl_and_returns(df)
        trader_pnl = pnl_df[pnl_df["ID"] == trader].iloc[0]

        metrics.loc[trader] = [
            num_buys,
            num_sells,
            avg_after_buy,
            avg_after_sell,
            buy_hit_rate,
            sell_hit_rate,
            total_hit_rate,
            trader_pnl["Realized_PnL"],
            trader_pnl["Unrealized_PnL"],
            trader_pnl["Total_PnL"],
            trader_pnl["Avg_Realized_PnL_per_Trade"],
            trader_pnl["Avg_Realized_Return"],
            trader_pnl["Return_Volatility"],
            trader_pnl["Return_SE"]
        ]

    return metrics

def trader_aggressiveness(df: pd.DataFrame):
    """
    Compute trader aggressiveness metrics for a multi-day dataset:
      - Average trade price vs daily mid-price
      - Average trade price vs previous trade price (per day)

    Returns a DataFrame with one row per trader.
    """
    # Ensure sorted by day and time
    df = df.sort_values(["Date", "TimeOfDay"]).reset_index(drop=True)

    # --- 1. Daily mid-price ---
    daily_mid = df.groupby('Date')['Spot'].mean().rename('DailyMid')
    df = df.merge(daily_mid, on='Date', how='left')

    # Buy/Sell vs daily mid
    df['Buy_vs_DailyMid'] = df['Spot'] - df['DailyMid']
    df['Sell_vs_DailyMid'] = df['DailyMid'] - df['Spot']

    # --- 2. Previous trade price (per day) ---
    df['PrevPrice'] = df.groupby('Date')['Spot'].shift(1)
    df['Buy_vs_Prev'] = df['Spot'] - df['PrevPrice']
    df['Sell_vs_Prev'] = df['PrevPrice'] - df['Spot']

    # Get list of traders
    traders = sorted(set(df['BuyTrader'].dropna().unique()).union(df['SellTrader'].dropna().unique()))
    
    # Initialize result DataFrame
    metrics = pd.DataFrame(index=traders, columns=[
        'Avg_Buy_vs_DailyMid', 'Avg_Sell_vs_DailyMid',
        'Avg_Buy_vs_Prev', 'Avg_Sell_vs_Prev'
    ], dtype=float)

    # Compute averages per trader
    for t in traders:
        buys = df[df['BuyTrader'] == t]
        sells = df[df['SellTrader'] == t]

        metrics.loc[t, 'Avg_Buy_vs_DailyMid'] = buys['Buy_vs_DailyMid'].mean(skipna=True)
        metrics.loc[t, 'Avg_Sell_vs_DailyMid'] = sells['Sell_vs_DailyMid'].mean(skipna=True)
        metrics.loc[t, 'Avg_Buy_vs_Prev'] = buys['Buy_vs_Prev'].mean(skipna=True)
        metrics.loc[t, 'Avg_Sell_vs_Prev'] = sells['Sell_vs_Prev'].mean(skipna=True)

    return metrics.sort_index()