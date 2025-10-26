import pandas as pd
import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression
from typing import Tuple, Dict

# ---------------------------
# Helpers: future lookup & stats
# ---------------------------
def time_aware_future_return(df: pd.DataFrame, H_minutes: int) -> pd.DataFrame:
    """
    Adds columns:
      - Time (datetime)
      - TargetTime = Time + H_minutes
      - FuturePrice (price at or after TargetTime using merge_asof forward)
      - FutureReturn = FuturePrice - Spot
    Assumes df has Date, TimeOfDay, Spot columns.
    """
    d = df.copy()
    d["Time"] = pd.to_datetime(d["Date"] + " " + d["TimeOfDay"])
    d["Minutes"] = d["Time"].dt.hour * 60 + d["Time"].dt.minute
    d = d.sort_values("Time").reset_index(drop=True)
    d["TargetTime"] = d["Time"] + pd.Timedelta(minutes=H_minutes)

    price_lookup = d[["Time", "Spot"]].drop_duplicates().sort_values("Time").reset_index(drop=True)
    merged = pd.merge_asof(
        left=d.sort_values("TargetTime"),
        right=price_lookup,
        left_on="TargetTime",
        right_on="Time",
        direction="forward",
        suffixes=("", "_Future")
    ).sort_index()
    merged["FuturePrice"] = merged["Spot_Future"]
    merged["FutureReturn"] = merged["FuturePrice"] - merged["Spot"]
    return merged

def load_trader_stats(file_path: str) -> pd.DataFrame:
    """
    Load precomputed trader statistics from a CSV file.
    Expected columns: num_buys,num_sells,avg_after_buy,avg_after_sell,buy_rate,sell_rate,
                      total_hit_rate,Realized_PnL,Unrealized_PnL,Total_PnL,
                      Avg_Realized_PnL_per_Trade,Avg_Realized_Return,Return_Volatility,Return_SE
    Returns a DataFrame indexed by trader id (0–6).
    """
    stats = pd.read_csv(file_path)
    #stats = stats.set_index("TraderID")  # make sure your file has a column "TraderID" or equivalent
    # Fill missing traders with zeros / defaults
    for t in range(7):
        if t not in stats.index:
            stats.loc[t] = {
                "num_buys": 0, "num_sells": 0,
                "avg_after_buy": 0.0, "avg_after_sell": 0.0,
                "buy_rate": 0.0, "sell_rate": 0.0,
                "total_hit_rate": 0.0,
                "Realized_PnL": 0.0, "Unrealized_PnL": 0.0, "Total_PnL": 0.0,
                "Avg_Realized_PnL_per_Trade": 0.0, "Avg_Realized_Return": 0.0,
                "Return_Volatility": np.inf, "Return_SE": np.inf
            }
    return stats.sort_index()

# ---------------------------
# Train observable-features model
# ---------------------------
def train_feature_model(df_with_future: pd.DataFrame) -> Tuple[LinearRegression, pd.DataFrame]:
    """
    Builds features from observable market data (no trader ids) and fits a linear regression
    to predict FutureReturn. Returns trained model and the dataframe with features.
    """
    d = df_with_future.copy().sort_values("Time").reset_index(drop=True)
    d["Minutes"] = d["Time"].dt.hour * 60 + d["Time"].dt.minute
    # features: Minutes, Price_vs_DailyMid, Price_vs_Prev
    daily_mid = d.groupby("Date")["Spot"].transform("mean")
    d["Price_vs_DailyMid"] = d["Spot"] - daily_mid
    d["PrevPrice"] = d["Spot"].shift(1).fillna(d["Spot"])
    d["Price_vs_Prev"] = d["Spot"] - d["PrevPrice"]
    # drop rows without FutureReturn
    d = d.dropna(subset=["FutureReturn"]).reset_index(drop=True)
    features = ["Minutes", "Price_vs_DailyMid", "Price_vs_Prev"]
    X = d[features].values
    y = d["FutureReturn"].values
    model = LinearRegression()
    model.fit(X, y)
    d["ExpectedReturn"] = model.predict(X)
    return d

# ---------------------------
# Hybrid adaptive trading simulator
# ---------------------------
def hybrid_adaptive_strategy(
    df: pd.DataFrame,
    H_minutes: int = 20,
    daily_buy_limit: int = 5,
    daily_sell_limit: int = 5,
    N_min: int = 10,
    transaction_cost: float = 0.0,
    reserve_slots: int = 1,
    follow_up_max: int = 4,
    expected_return_threshold: float = 0.0
) -> pd.DataFrame:
    
    df = df.reset_index(drop=True)
    df_fut = time_aware_future_return(df, H_minutes=H_minutes)
    trader_stats = load_trader_stats("trader_futures/full/future_" + str(H_minutes))
    df_features = train_feature_model(df_fut)

    expected_map = df_features.set_index("Time")["ExpectedReturn"].to_dict()
    df_fut["ExpectedReturn"] = df_fut["Time"].map(expected_map).fillna(0.0)
    MARKET_CLOSE = 16 * 60
    LAST_ALLOWED_MIN = MARKET_CLOSE - 30
    LIQUID_START = 10 * 60

    trades = []

    dynamic_stats = trader_stats.copy()
    all_traders = list(range(7))
    for t in all_traders:
        if t not in dynamic_stats.index:
            dynamic_stats.loc[t] = {
                "avg_after_sell": 0.0, "count_after_sell": 0, "std_after_sell": 0.0,
                "avg_after_buy": 0.0, "count_after_buy": 0, "std_after_buy": 0.0,
                "sufficient_sell": False, "sufficient_buy": False
            }

    def incremental_mean(old_mean, old_count, new_val):
        new_count = int(old_count) + 1
        new_mean = (old_mean * old_count + new_val) / new_count if new_count > 0 else new_val
        new_sem = np.inf if new_count == 0 else 1.0 / np.sqrt(new_count)  # conservative placeholder; not actual sem units
        return new_mean, new_count, new_sem

    # iterate day by day to respect daily limits
    for date, day_df in df_fut.groupby("Date"):
        buy_slots = daily_buy_limit
        sell_slots = daily_sell_limit
        buy_slots = max(0, buy_slots - reserve_slots)
        sell_slots = max(0, sell_slots - reserve_slots)
        net_pos = 0

        day_df = day_df[(day_df["Minutes"] >= LIQUID_START) & (day_df["Minutes"] < LAST_ALLOWED_MIN)].sort_values("Time")

        for idx, row in day_df.iterrows():
            if buy_slots == 0 and sell_slots == 0:
                break

            exp_ret = float(row["ExpectedReturn"])
            if abs(exp_ret) < expected_return_threshold:
                continue

            side = "Buy" if exp_ret > 0 else "Sell"
            if side == "Buy" and buy_slots <= 0:
                continue
            if side == "Sell" and sell_slots <= 0:
                continue

            spot = row["Spot"]
            trades.append({
                "Date": date, "Time": row["Time"], "Side": side,
                "Counterparty": None,  
                "Price": spot, "H_minutes": H_minutes, "ExpectedReturn": exp_ret
            })

            opp = int(row["SellTrader"]) if side == "Buy" and pd.notna(row["SellTrader"]) else \
                  int(row["BuyTrader"]) if side == "Sell" and pd.notna(row["BuyTrader"]) else None
            trades[-1]["Counterparty"] = opp

            if side == "Buy":
                buy_slots -= 1
                net_pos += 1
            else:
                sell_slots -= 1
                net_pos -= 1

            # compute realized return for this executed trade (approx) using the precomputed FutureReturn for this row
            realized = float(row["FutureReturn"]) if pd.notna(row["FutureReturn"]) else 0.0

            # Update dynamic trader stats for the observed counterparty (we observed opp)
            if opp is not None:
                if side == "Buy":
                    # we bought from opp -> opp was seller -> update opp's avg_after_sell with realized (future move after opp sold)
                    old_mean = dynamic_stats.at[opp, "avg_after_sell"]
                    old_count = dynamic_stats.at[opp, "count_after_sell"]
                    new_mean, new_count, new_sem = incremental_mean(old_mean, old_count, realized)
                    dynamic_stats.at[opp, "avg_after_sell"] = new_mean
                    dynamic_stats.at[opp, "count_after_sell"] = new_count
                    dynamic_stats.at[opp, "sufficient_sell"] = new_count >= N_min
                else:
                    # we sold to opp -> opp was buyer -> update opp's avg_after_buy
                    old_mean = dynamic_stats.at[opp, "avg_after_buy"]
                    old_count = dynamic_stats.at[opp, "count_after_buy"]
                    new_mean, new_count, new_sem = incremental_mean(old_mean, old_count, realized)
                    dynamic_stats.at[opp, "avg_after_buy"] = new_mean
                    dynamic_stats.at[opp, "count_after_buy"] = new_count
                    dynamic_stats.at[opp, "sufficient_buy"] = new_count >= N_min

            # ADAPTIVE FOLLOW-UP:
            # If the revealed counterparty historically provides extra edge, take up to follow_up_max *additional* trades immediately
            if opp is not None and follow_up_max > 0:
                if side == "Buy":
                    # check whether opp as seller has strong positive avg (avg_after_sell - z*sem > transaction_cost)
                    avg = dynamic_stats.at[opp, "avg_after_sell"]
                    if (avg) > transaction_cost:
                        n_more = min(follow_up_max, buy_slots)
                        for _ in range(n_more):
                            if buy_slots <= 0:
                                break
                            buy_slots -= 1
                            net_pos += 1
                            trades.append({
                                "Date": date, "Time": row["Time"], "Side": "Buy", "Counterparty": opp,
                                "Price": spot, "H_minutes": H_minutes, "ExpectedReturn": exp_ret
                            })
                            # update stats using same realized future return (approx)
                            old_mean = dynamic_stats.at[opp, "avg_after_sell"]
                            old_count = dynamic_stats.at[opp, "count_after_sell"]
                            new_mean, new_count, new_sem = incremental_mean(old_mean, old_count, realized)
                            dynamic_stats.at[opp, "avg_after_sell"] = new_mean
                            dynamic_stats.at[opp, "count_after_sell"] = new_count
                            dynamic_stats.at[opp, "sufficient_sell"] = new_count >= N_min
                else:
                    # side == Sell: check opp as buyer (avg_after_buy negative enough)
                    avg = dynamic_stats.at[opp, "avg_after_buy"]
                    if (avg) < -transaction_cost:
                        n_more = min(follow_up_max, sell_slots)
                        for _ in range(n_more):
                            if sell_slots <= 0:
                                break
                            sell_slots -= 1
                            net_pos -= 1
                            trades.append({
                                "Date": date, "Time": row["Time"], "Side": "Sell", "Counterparty": opp,
                                "Price": spot, "H_minutes": H_minutes, "ExpectedReturn": exp_ret
                            })
                            old_mean = dynamic_stats.at[opp, "avg_after_buy"]
                            old_count = dynamic_stats.at[opp, "count_after_buy"]
                            new_mean, new_count, new_sem = incremental_mean(old_mean, old_count, realized)
                            dynamic_stats.at[opp, "avg_after_buy"] = new_mean
                            dynamic_stats.at[opp, "count_after_buy"] = new_count
                            dynamic_stats.at[opp, "sufficient_buy"] = new_count >= N_min

        if net_pos != 0:
            rest_of_day = df_fut[(df_fut["Date"] == date) & (df_fut["Minutes"] >= LAST_ALLOWED_MIN)].sort_values("Time")
            for idx, row in rest_of_day.iterrows():
                if net_pos == 0:
                    break
                spot = row["Spot"]
                # if long, sell on first buyer opportunity
                if net_pos > 0 and pd.notna(row["BuyTrader"]):
                    trades.append({
                        "Date": date, "Time": row["Time"], "Side": "Sell", "Counterparty": int(row["BuyTrader"]),
                        "Price": spot, "H_minutes": H_minutes, "ExpectedReturn": 0.0
                    })
                    net_pos -= 1
                # if short, buy on first seller opportunity
                elif net_pos < 0 and pd.notna(row["SellTrader"]):
                    trades.append({
                        "Date": date, "Time": row["Time"], "Side": "Buy", "Counterparty": int(row["SellTrader"]),
                        "Price": spot, "H_minutes": H_minutes, "ExpectedReturn": 0.0
                    })
                    net_pos += 1

        # end day

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        trades_df = pd.DataFrame(columns=["Date", "Time", "Side", "Counterparty", "Price", "H_minutes", "ExpectedReturn"])
    return trades_df
