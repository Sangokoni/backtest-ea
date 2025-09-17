import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# === Indicateurs techniques ===
def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def rsi(series, period):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def atr(df, period):
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    return true_range.rolling(window=period).mean()

def macd(series, fast=12, slow=26, signal=9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line

def stoch(df, k_period=14, d_period=3):
    low_min = df['Low'].rolling(window=k_period).min()
    high_max = df['High'].rolling(window=k_period).max()
    k = 100 * (df['Close'] - low_min) / (high_max - low_min)
    d = k.rolling(window=d_period).mean()
    return k, d

def bollinger(series, period=20, dev=2):
    sma = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = sma + dev * std
    lower = sma - dev * std
    return upper, lower

def adx(df, period=14):
    up = df['High'].diff()
    down = -df['Low'].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0)
    minus_dm = np.where((down > up) & (down > 0), down, 0)
    tr = atr(df, period)
    plus_di = 100 * pd.Series(plus_dm).rolling(window=period).sum() / tr
    minus_di = 100 * pd.Series(minus_dm).rolling(window=period).sum() / tr
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    return pd.Series(dx).rolling(window=period).mean()

# === Lecture des données ===
df = pd.read_csv('xau_data_filtered.csv', sep=';')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# === Calcul des indicateurs ===
df['EMA21'] = ema(df['Close'], 21)
df['EMA50'] = ema(df['Close'], 50)
df['RSI14'] = rsi(df['Close'], 14)
df['ATR14'] = atr(df, 14)
df['ADX14'] = adx(df, 14)
df['MACD'], df['MACDSignal'] = macd(df['Close'])
df['StochK'], df['StochD'] = stoch(df)
df['BBUpper'], df['BBLower'] = bollinger(df['Close'])

# === Préparation du tableau de résultats ===
results = []
open_trade = None
trade_type = None
trade_open_time = None
trade_open_price = None
sl = None
tp = None
atr_mult_sl = 3.5
atr_mult_tp = 5.25
min_interval = timedelta(minutes=10)
last_trade_time = None

for i in range(60, len(df)):
    row = df.iloc[i]
    dt = row.name
    weekday = dt.weekday()  # 0=Monday
    minute_bin = (dt.hour * 60 + dt.minute) // 30
    # Filtres principaux
    h1_ema9 = ema(df['Close'].iloc[i-60:i], 9).iloc[-1]
    h1_ema21 = ema(df['Close'].iloc[i-60:i], 21).iloc[-1]
    h1_bias = 1 if h1_ema9 > h1_ema21 else -1 if h1_ema9 < h1_ema21 else 0
    m15_rsi = rsi(df['Close'].iloc[i-15:i], 14).iloc[-1]
    m15_consolidation = 40 <= m15_rsi <= 60
    if h1_bias == 0 or m15_consolidation:
        continue
    # Volatilité excessive
    atr_m5 = atr(df.iloc[i-5:i], 14).iloc[-1]
    price_m5 = df['Close'].iloc[i-1]
    if atr_m5 / price_m5 >= 0.003:
        continue
    # Votes
    trending = row['ADX14'] > 25
    buy_votes = 0
    sell_votes = 0
    # RSI
    if row['RSI14'] < (35 if trending else 40): buy_votes += 1
    if row['RSI14'] > (65 if trending else 60): sell_votes += 1
    # Stochastique
    if row['StochK'] < 20 and row['StochD'] < 20 and row['StochK'] > row['StochD']: buy_votes += 1
    if row['StochK'] > 80 and row['StochD'] > 80 and row['StochK'] < row['StochD']: sell_votes += 1
    # MACD
    if row['MACD'] > row['MACDSignal']: buy_votes += 1
    if row['MACD'] < row['MACDSignal']: sell_votes += 1
    # EMA
    if row['EMA21'] > row['EMA50']: buy_votes += 1
    if row['EMA21'] < row['EMA50']: sell_votes += 1
    # Bollinger
    if trending:
        if row['Close'] < row['EMA21'] and row['Close'] < row['BBLower']: buy_votes += 1
        if row['Close'] > row['EMA21'] and row['Close'] > row['BBUpper']: sell_votes += 1
    else:
        if row['Close'] < row['BBLower']: buy_votes += 1
        if row['Close'] > row['BBUpper']: sell_votes += 1
    # ADX direction
    if trending and row['EMA21'] > row['EMA50']: buy_votes += 1
    if trending and row['EMA21'] < row['EMA50']: sell_votes += 1
    min_votes = 4 if trending else 5
    # Exécution trade
    if last_trade_time and dt - last_trade_time < min_interval:
        continue
    if buy_votes >= min_votes and buy_votes > sell_votes and h1_bias == 1:
        open_trade = 'buy'
        trade_open_time = dt
        trade_open_price = row['Close']
        sl = trade_open_price - row['ATR14'] * atr_mult_sl
        tp = trade_open_price + row['ATR14'] * atr_mult_tp
        last_trade_time = dt
    elif sell_votes >= min_votes and sell_votes > buy_votes and h1_bias == -1:
        open_trade = 'sell'
        trade_open_time = dt
        trade_open_price = row['Close']
        sl = trade_open_price + row['ATR14'] * atr_mult_sl
        tp = trade_open_price - row['ATR14'] * atr_mult_tp
        last_trade_time = dt
    # Suivi du trade
    if open_trade:
        for j in range(i+1, min(i+120, len(df))):
            next_row = df.iloc[j]
            if open_trade == 'buy':
                if next_row['Low'] <= sl:
                    results.append({'weekday': weekday, 'bin': minute_bin, 'win': 0})
                    open_trade = None
                    break
                if next_row['High'] >= tp:
                    results.append({'weekday': weekday, 'bin': minute_bin, 'win': 1})
                    open_trade = None
                    break
            elif open_trade == 'sell':
                if next_row['High'] >= sl:
                    results.append({'weekday': weekday, 'bin': minute_bin, 'win': 0})
                    open_trade = None
                    break
                if next_row['Low'] <= tp:
                    results.append({'weekday': weekday, 'bin': minute_bin, 'win': 1})
                    open_trade = None
                    break
        open_trade = None

# === Tableau winrate/volume par tranche 30min et jour ===
summary = pd.DataFrame(results)
grouped = summary.groupby(['weekday', 'bin']).agg({'win': ['mean', 'count']})
if results:
    # Charger le volume pour chaque trade
    results_df = pd.DataFrame(results)
    # Pour chaque trade, retrouver le volume de la bougie d'ouverture
    results_df['volume'] = [df.iloc[60 + idx]['Volume'] for idx in range(len(results_df))]
    grouped = results_df.groupby(['weekday', 'bin']).agg({'win': 'mean', 'volume': 'mean'})
    grouped.columns = ['winrate', 'avg_trade_volume']
    grouped = grouped.reset_index()
    grouped['weekday'] = grouped['weekday'].map({0:'Lundi',1:'Mardi',2:'Mercredi',3:'Jeudi',4:'Vendredi',5:'Samedi',6:'Dimanche'})
    grouped['bin'] = grouped['bin'].apply(lambda x: f"{x*30:02d}-{(x+1)*30:02d}")
    grouped.to_csv('backtest_winrate_by_time.csv', index=False)
    print(grouped)
else:
    print("Aucun trade détecté.")
