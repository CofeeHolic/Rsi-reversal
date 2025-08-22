import yfinance as yf
import pandas as pd
import pandas_ta as ta
import matplotlib.pyplot as plt
import numpy as np

# -- 1. SCRIPT CONFIGURATION --
# Asset list for the backtest
TICKERS = [
    "CANBK.NS", "IRFC.NS", "PNB.NS", "SJVN.NS",
    "GMRINFRA.NS", "ASHOKLEY.NS", "ABFRL.NS", "NTPC.NS"
]
# Backtesting period and interval
START_DATE = "2025-08-01"
END_DATE = "2025-08-22" # Corrected to 22 as per instructions
INTERVAL = "15m"
# Strategy Parameters
RSI_PERIOD = 14
VOLUME_SMA_PERIOD = 20
ADX_PERIOD = 14
# Risk Management
RISK_REWARD_RATIO = 2.0

# -- 2. DATA FETCHING --
def fetch_data(tickers, start, end, interval):
    """
    Downloads historical market data for a list of tickers.

    Args:
        tickers (list): List of asset tickers.
        start (str): Start date for the data (YYYY-MM-DD).
        end (str): End date for the data (YYYY-MM-DD).
        interval (str): Data interval (e.g., '15m', '1h', '1d').

    Returns:
        dict: A dictionary where keys are tickers and values are pandas
              DataFrames with the historical data. Returns None if data
              download fails for all tickers.
    """
    data = yf.download(tickers, start=start, end=end, interval=interval, group_by='ticker')
    if data.empty:
        print("Error: No data downloaded. Check ticker symbols, dates, and internet connection.")
        return None

    # Yfinance returns a multi-index DataFrame if multiple tickers are downloaded.
    # We need to split it into a dictionary of DataFrames for each ticker.
    ticker_data = {}
    if len(tickers) > 1:
        for ticker in tickers:
            # Select the data for the specific ticker, dropping levels for clean columns
            df = data[ticker].copy()
            df.dropna(inplace=True) # Drop rows with NaN values which can occur at the start
            if not df.empty:
                ticker_data[ticker] = df
    else:
        # If only one ticker is downloaded, the structure is different
        data.dropna(inplace=True)
        if not data.empty:
            ticker_data[tickers[0]] = data

    return ticker_data

from scipy.signal import argrelextrema

# -- 3. INDICATOR & DIVERGENCE CALCULATION --

def find_divergence(price, indicator, order=5):
    """
    Detects regular bullish and bearish divergence using a simplified and more robust method.
    It compares the indicator's value at the time of price's swing points.

    Args:
        price (pd.Series): Series of closing prices.
        indicator (pd.Series): Series of indicator values (e.g., RSI).
        order (int): How many candles on each side to use for detecting a swing point.

    Returns:
        tuple: (bullish_divergence_series, bearish_divergence_series)
    """
    bullish_divergence = pd.Series(False, index=price.index)
    bearish_divergence = pd.Series(False, index=price.index)

    # Find price swing points
    price_low_indices = argrelextrema(price.values, np.less_equal, order=order)[0]
    price_high_indices = argrelextrema(price.values, np.greater_equal, order=order)[0]

    # Bullish Divergence: Lower low in price, but higher low in indicator
    # Compare the most recent swing low to the previous one
    if len(price_low_indices) >= 2:
        for i in range(1, len(price_low_indices)):
            prev_low_idx = price_low_indices[i-1]
            curr_low_idx = price_low_indices[i]

            # Check for lower low in price
            if price.iloc[curr_low_idx] < price.iloc[prev_low_idx]:
                # Check for higher low in indicator
                if indicator.iloc[curr_low_idx] > indicator.iloc[prev_low_idx]:
                    bullish_divergence.iloc[curr_low_idx] = True

    # Bearish Divergence: Higher high in price, but lower high in indicator
    # Compare the most recent swing high to the previous one
    if len(price_high_indices) >= 2:
        for i in range(1, len(price_high_indices)):
            prev_high_idx = price_high_indices[i-1]
            curr_high_idx = price_high_indices[i]

            # Check for higher high in price
            if price.iloc[curr_high_idx] > price.iloc[prev_high_idx]:
                # Check for lower high in indicator
                if indicator.iloc[curr_high_idx] < indicator.iloc[prev_high_idx]:
                    bearish_divergence.iloc[curr_high_idx] = True

    return bullish_divergence, bearish_divergence

def calculate_indicators(df, rsi_period, vol_sma_period, adx_period):
    """
    Calculates all necessary technical indicators for the strategy.

    Args:
        df (pd.DataFrame): DataFrame with market data (OHLCV).
        rsi_period (int): The period for RSI calculation.
        vol_sma_period (int): The period for Volume SMA calculation.
        adx_period (int): The period for ADX/DMI calculation.

    Returns:
        pd.DataFrame: The original DataFrame with indicator columns appended.
    """
    # Calculate base indicators
    df['RSI'] = ta.rsi(df['Close'], length=rsi_period)
    df['Volume_SMA'] = ta.sma(df['Volume'], length=vol_sma_period)
    adx_df = ta.adx(df['High'], df['Low'], df['Close'], length=adx_period)
    df['ADX'] = adx_df[f'ADX_{adx_period}']
    df['DMP'] = adx_df[f'DMP_{adx_period}'] # +DI
    df['DMN'] = adx_df[f'DMN_{adx_period}'] # -DI

    # Drop NaNs created by indicators before finding divergence
    df.dropna(inplace=True)

    # Manually detect RSI Divergence
    bull_div, bear_div = find_divergence(df['Close'], df['RSI'])
    df['bullish_divergence'] = bull_div
    df['bearish_divergence'] = bear_div

    # Capture the swing low/high for stop-loss calculation
    df['divergence_low'] = np.where(df['bullish_divergence'], df['Low'], np.nan)
    df['divergence_high'] = np.where(df['bearish_divergence'], df['High'], np.nan)

    # Forward-fill the swing points to use them in the backtest loop
    df['divergence_low'] = df['divergence_low'].ffill()
    df['divergence_high'] = df['divergence_high'].ffill()

    df.dropna(inplace=True, subset=['ADX', 'Volume_SMA', 'divergence_low', 'divergence_high'])
    return df

# -- 4. BACKTESTING ENGINE --
def run_backtest(ticker_data, strategy_params, risk_params):
    """
    Executes the backtesting process for the reversal strategy.

    Args:
        ticker_data (dict): Dictionary of DataFrames with indicator data.
        strategy_params (dict): Parameters for the strategy logic.
        risk_params (dict): Parameters for risk management (RR ratio).

    Returns:
        tuple: A tuple containing:
            - pd.DataFrame: A log of all trades taken.
            - dict: A summary of the backtest performance.
    """
    trades = []
    open_positions = {ticker: None for ticker in ticker_data.keys()}

    # Unpack parameters for easier access
    adx_threshold = 20
    rr_ratio = risk_params['rr_ratio']

    # Iterate through the timeline of the data, candle by candle
    # We use the first ticker's index as the master timeline.
    master_timeline = list(ticker_data.values())[0].index

    for timestamp in master_timeline:
        for ticker, df in ticker_data.items():
            if timestamp not in df.index:
                continue # Skip if this ticker has no data for this timestamp

            current_candle_index = df.index.get_loc(timestamp)
            if current_candle_index == 0:
                continue # Cannot look back on the first candle

            # Use .iloc for safe positional access
            prev_candle = df.iloc[current_candle_index - 1]
            current_candle = df.iloc[current_candle_index]

            # --- TRADE EXIT LOGIC ---
            # Check for exits before checking for new entries
            if open_positions[ticker]:
                trade = open_positions[ticker]
                exit_reason = None
                exit_price = None

                if trade['type'] == 'long':
                    if current_candle['Low'] <= trade['stop_loss']:
                        exit_reason = 'Stop-Loss'
                        exit_price = trade['stop_loss']
                    elif current_candle['High'] >= trade['take_profit']:
                        exit_reason = 'Take-Profit'
                        exit_price = trade['take_profit']

                elif trade['type'] == 'short':
                    if current_candle['High'] >= trade['stop_loss']:
                        exit_reason = 'Stop-Loss'
                        exit_price = trade['stop_loss']
                    elif current_candle['Low'] <= trade['take_profit']:
                        exit_reason = 'Take-Profit'
                        exit_price = trade['take_profit']

                if exit_reason:
                    trade['exit_time'] = timestamp
                    trade['exit_price'] = exit_price
                    trade['pnl'] = (trade['exit_price'] - trade['entry_price']) * (1 if trade['type'] == 'long' else -1)
                    trades.append(trade)
                    open_positions[ticker] = None # Close the position

            # --- TRADE ENTRY LOGIC ---
            # Ensure no open position for this ticker before entering a new one
            if open_positions[ticker] is None:
                # Bullish Entry Conditions
                is_bullish_divergence = prev_candle['bullish_divergence']
                is_bullish_volume = prev_candle['Volume'] > prev_candle['Volume_SMA']
                is_bullish_adx = prev_candle['ADX'] > adx_threshold
                is_bullish_di_cross = (prev_candle['DMP'] > prev_candle['DMN'])

                if is_bullish_divergence and is_bullish_volume and is_bullish_adx and is_bullish_di_cross:
                    entry_price = current_candle['Open']
                    stop_loss = prev_candle['divergence_low']
                    risk = entry_price - stop_loss
                    if risk > 0: # Ensure stop loss is below entry
                        take_profit = entry_price + (risk * rr_ratio)
                        open_positions[ticker] = {
                            'ticker': ticker, 'type': 'long', 'entry_time': timestamp,
                            'entry_price': entry_price, 'stop_loss': stop_loss,
                            'take_profit': take_profit, 'trigger_candle': prev_candle
                        }

                # Bearish Entry Conditions
                is_bearish_divergence = prev_candle['bearish_divergence']
                is_bearish_volume = prev_candle['Volume'] > prev_candle['Volume_SMA']
                is_bearish_adx = prev_candle['ADX'] > adx_threshold
                is_bearish_di_cross = (prev_candle['DMN'] > prev_candle['DMP'])

                if is_bearish_divergence and is_bearish_volume and is_bearish_adx and is_bearish_di_cross:
                    entry_price = current_candle['Open']
                    stop_loss = prev_candle['divergence_high']
                    risk = stop_loss - entry_price
                    if risk > 0: # Ensure stop loss is above entry
                        take_profit = entry_price - (risk * rr_ratio)
                        open_positions[ticker] = {
                            'ticker': ticker, 'type': 'short', 'entry_time': timestamp,
                            'entry_price': entry_price, 'stop_loss': stop_loss,
                            'take_profit': take_profit, 'trigger_candle': prev_candle
                        }

    # Convert trade log to DataFrame
    trade_log = pd.DataFrame(trades)
    if not trade_log.empty:
        trade_log = trade_log[['ticker', 'entry_time', 'entry_price', 'exit_time', 'exit_price', 'stop_loss', 'take_profit', 'pnl', 'trigger_candle']]

    # Performance Calculation
    total_trades = len(trade_log)
    if total_trades > 0:
        wins = trade_log[trade_log['pnl'] > 0]
        win_rate = (len(wins) / total_trades) * 100
        total_pnl = trade_log['pnl'].sum()
    else:
        win_rate = 0
        total_pnl = 0

    performance_summary = {
        "Total Trades": total_trades,
        "Win Rate (%)": f"{win_rate:.2f}%",
        "Total Profit/Loss": f"{total_pnl:.2f}"
    }

    return trade_log, performance_summary

# -- Main execution block --
if __name__ == "__main__":
    print("1. Fetching historical data...")
    all_ticker_data = fetch_data(TICKERS, START_DATE, END_DATE, INTERVAL)

    if all_ticker_data:
        print("\n2. Calculating indicators for each ticker...")
        processed_data = {}
        # Iterate over the successfully downloaded tickers
        for ticker, df in all_ticker_data.items():
            print(f"- Calculating indicators for {ticker}...")
            try:
                # Add indicators to the dataframe
                processed_df = calculate_indicators(
                    df, RSI_PERIOD, VOLUME_SMA_PERIOD, ADX_PERIOD
                )
                if not processed_df.empty:
                    processed_data[ticker] = processed_df
                else:
                    print(f"  - Warning: No data left for {ticker} after indicator calculation. Skipping.")
            except Exception as e:
                print(f"  - Error calculating indicators for {ticker}: {e}. Skipping.")

        print("\n3. Running backtest on processed data...")
        strategy_params = {'adx_threshold': 20}
        risk_params = {'rr_ratio': RISK_REWARD_RATIO}

        trade_log, performance = run_backtest(processed_data, strategy_params, risk_params)

        print("\n-- Backtest Results --")

        print("\n4. Trade Log:")
        if not trade_log.empty:
            # We don't need to see the whole trigger candle data in the final log
            display_log = trade_log.drop(columns=['trigger_candle'])
            print(display_log.to_string())
        else:
            print("No trades were executed.")

        print("\n5. Performance Summary:")
        for key, value in performance.items():
            print(f"- {key}: {value}")

        print("\n6. Generating trade visualizations...")
        if not trade_log.empty:
            # Create a directory to save charts
            import os
            if not os.path.exists('trade_charts'):
                os.makedirs('trade_charts')

            for index, trade in trade_log.iterrows():
                plot_trade(
                    trade,
                    processed_data[trade['ticker']],
                    f"trade_charts/trade_{index+1}_{trade['ticker']}.png"
                )
            print(f"\nCharts for all {len(trade_log)} trades have been saved in the 'trade_charts' directory.")
        else:
            print("No trades to visualize.")

# -- 5. VISUALIZATION --
def plot_trade(trade, df, filename):
    """
    Generates and saves a chart for a single trade, visualizing the price,
    entry/exit points, SL/TP levels, and the RSI divergence.

    Args:
        trade (pd.Series): A row from the trade log DataFrame.
        df (pd.DataFrame): The historical data for the traded ticker.
        filename (str): Path to save the generated chart image.
    """
    entry_time = trade['entry_time']
    exit_time = trade['exit_time']
    trigger_candle = trade['trigger_candle']
    trigger_time = trigger_candle.name

    # Define the time window for the plot, centered around the trade
    trade_period = df.loc[trigger_time:exit_time]
    window_start_index = max(0, df.index.get_loc(trade_period.index[0]) - 20)
    window_end_index = min(len(df) - 1, df.index.get_loc(trade_period.index[-1]) + 20)
    plot_df = df.iloc[window_start_index:window_end_index]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})

    fig.suptitle(f"Trade on {trade['ticker']} ({trade['type'].upper()})", fontsize=16)

    # -- Plot 1: Price, Entry, Exit, SL/TP --
    ax1.plot(plot_df.index, plot_df['Close'], label='Close Price', color='skyblue')
    ax1.set_ylabel('Price')
    ax1.grid(True, linestyle='--', alpha=0.6)

    # Entry Marker
    ax1.plot(entry_time, trade['entry_price'], '^', color='green', markersize=12, label='Entry')
    # Exit Marker
    ax1.plot(exit_time, trade['exit_price'], 'v', color='red', markersize=12, label='Exit')

    # SL/TP Lines
    ax1.axhline(y=trade['take_profit'], color='green', linestyle='--', label=f"Take-Profit ({trade['take_profit']:.2f})")
    ax1.axhline(y=trade['stop_loss'], color='red', linestyle='--', label=f"Stop-Loss ({trade['stop_loss']:.2f})")

    # -- Plot 2: RSI and Divergence Line --
    ax2.plot(plot_df.index, plot_df['RSI'], label='RSI', color='purple')
    ax2.axhline(70, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(30, color='green', linestyle='--', alpha=0.5)
    ax2.set_ylabel('RSI')
    ax2.set_xlabel('Date')
    ax2.grid(True, linestyle='--', alpha=0.6)

    # -- Drawing the Divergence Lines --
    # Find the start of the divergence
    # For a bullish divergence, price made a lower low, rsi made a higher low.
    # We need to find the previous low point before the trigger candle.
    if trade['type'] == 'long':
        # Find the two lows for the price and RSI
        trigger_low_price = trigger_candle['Low']
        trigger_low_rsi = trigger_candle['RSI']

        # Search backwards from the trigger candle for the previous swing low
        search_period = df.loc[:trigger_time].iloc[-30:-1] # Look in the last 30 candles before trigger
        prev_swing_low_candle = search_period.loc[search_period['Low'] == search_period['Low'].min()]
        if not prev_swing_low_candle.empty:
            prev_low_candle = prev_swing_low_candle.iloc[0]
            # Price Divergence Line
            ax1.plot([prev_low_candle.name, trigger_time], [prev_low_candle['Low'], trigger_low_price], 'r--')
            # RSI Divergence Line
            ax2.plot([prev_low_candle.name, trigger_time], [prev_low_candle['RSI'], trigger_low_rsi], 'g--')

    # For a bearish divergence, price made a higher high, rsi made a lower high.
    elif trade['type'] == 'short':
        trigger_high_price = trigger_candle['High']
        trigger_high_rsi = trigger_candle['RSI']

        search_period = df.loc[:trigger_time].iloc[-30:-1]
        prev_swing_high_candle = search_period.loc[search_period['High'] == search_period['High'].max()]
        if not prev_swing_high_candle.empty:
            prev_high_candle = prev_swing_high_candle.iloc[0]
            # Price Divergence Line
            ax1.plot([prev_high_candle.name, trigger_time], [prev_high_candle['High'], trigger_high_price], 'g--')
            # RSI Divergence Line
            ax2.plot([prev_high_candle.name, trigger_time], [prev_high_candle['RSI'], trigger_high_rsi], 'r--')

    ax1.legend()
    ax2.legend()
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig(filename)
    plt.close(fig) # Close the figure to free up memory
