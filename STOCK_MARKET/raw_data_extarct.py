import os
import pandas as pd
import yfinance as yf
import pandas_ta as ta

# FOLDERS
raw_folder = "raw_data"
processed_folder = "processed_data"

os.makedirs(raw_folder, exist_ok=True)
os.makedirs(processed_folder, exist_ok=True)

# NIFTY 200 STOCK LIST
nifty_200 = [
    "AARTIDRUGS.NS","ABB.NS","ABBOTINDIA.NS","ABCAPITAL.NS","ABFRL.NS","ACC.NS",
    "ADANIENT.NS","ADANIGREEN.NS","ADANIPORTS.NS","ADANIPOWER.NS","ALKEM.NS",
    "AMBUJACEM.NS","APOLLOHOSP.NS","APOLLOTYRE.NS","ASHOKLEY.NS","ASIANPAINT.NS",
    "ASTRAL.NS","ATUL.NS","AUBANK.NS","AUROPHARMA.NS","AXISBANK.NS","BAJAJ-AUTO.NS",
    "BAJAJFINSV.NS","BAJFINANCE.NS","BALKRISIND.NS","BALRAMCHIN.NS","BANDHANBNK.NS",
    "BANKBARODA.NS","BANKINDIA.NS","BATAINDIA.NS","BEL.NS","BERGEPAINT.NS",
    "BHARATFORG.NS","BHARTIARTL.NS","BIOCON.NS","BOSCHLTD.NS","BPCL.NS","BRITANNIA.NS",
    "BSOFT.NS","CANBK.NS","CANFINHOME.NS","CHOLAFIN.NS","CIPLA.NS","COALINDIA.NS",
    "COFORGE.NS","COLPAL.NS","CONCOR.NS","COROMANDEL.NS","CROMPTON.NS","CUMMINSIND.NS",
    "DALBHARAT.NS","DEEPAKNTR.NS","DIVISLAB.NS","DIXON.NS","DLF.NS","DRREDDY.NS",
    "EICHERMOT.NS","ESCORTS.NS","EXIDEIND.NS","FEDERALBNK.NS","GAIL.NS","GLAND.NS",
    "GMRINFRA.NS","GNFC.NS","GODREJCP.NS","GODREJPROP.NS","GRASIM.NS","GUJGASLTD.NS",
    "HAVELLS.NS","HCLTECH.NS","HDFCAMC.NS","HDFCBANK.NS","HDFCLIFE.NS","HEROMOTOCO.NS",
    "HINDALCO.NS","HINDCOPPER.NS","HINDPETRO.NS","HINDUNILVR.NS","HAL.NS",
    "ICICIBANK.NS","ICICIGI.NS","ICICIPRULI.NS","IDEA.NS","IDFCFIRSTB.NS",
    "IEX.NS","IGL.NS","INDIGO.NS","INDUSINDBK.NS","INDUSTOWER.NS","INFY.NS",
    "INTELLECT.NS","IRCTC.NS","ITC.NS","JINDALSTEL.NS","JKCEMENT.NS","JSWSTEEL.NS",
    "JUBLFOOD.NS","KOTAKBANK.NS","LALPATHLAB.NS","LICI.NS","LT.NS","LTF.NS",
    "LTI.NS","LTTS.NS","LUPIN.NS","M&M.NS","MARICO.NS","MARUTI.NS",
    "MOTHERSON.NS","MPHASIS.NS","MRF.NS","MUTHOOTFIN.NS","NATIONALUM.NS","NAUKRI.NS",
    "NAVINFLUOR.NS","NESTLEIND.NS","NMDC.NS","NTPC.NS","OBEROIRLTY.NS","OFSS.NS",
    "ONGC.NS","PAGEIND.NS","PEL.NS","PERSISTENT.NS","PETRONET.NS","PFC.NS",
    "PIDILITIND.NS","PIIND.NS","PNB.NS","POLYCAB.NS","POWERGRID.NS","PVR.NS",
    "RAINBOW.NS","RAMCOCEM.NS","RBLBANK.NS","RECLTD.NS","RELIANCE.NS","SAIL.NS",
    "SBICARD.NS","SBILIFE.NS","SBIN.NS","SHREECEM.NS","SIEMENS.NS","SRF.NS",
    "SUNPHARMA.NS","SUNTV.NS","SUZLON.NS","SYMPHONY.NS","TATACHEM.NS","TATACOMM.NS",
    "TATACONSUM.NS","TATAMOTORS.NS","TATAPOWER.NS","TATASTEEL.NS","TCS.NS",
    "TECHM.NS","TITAN.NS","TORNTPHARM.NS","TORNTPOWER.NS","TRENT.NS","TVSMOTOR.NS",
    "UBL.NS","ULTRACEMCO.NS","UNIONBANK.NS","UPL.NS","VEDL.NS","VGUARD.NS",
    "VOLTAS.NS","WIPRO.NS","ZEEL.NS"
]


# DOWNLOAD RAW CSV
def download_stocks():
    for ticker in nifty_200:
        print(f"Downloading {ticker}...")
        try:
            df = yf.download(ticker, period="60d")
            if df.empty:
                print(f"Skipping {ticker}, no data")
                continue

            df.to_csv(f"{raw_folder}/{ticker}.csv")
        except Exception as e:
            print(f"Error downloading {ticker}: {e}")


# PROCESS FILE
def process_file(file_path, ticker):
    df = pd.read_csv(file_path)

    if df.empty or len(df) < 20:
        return None

    # Clean numeric data
    numeric_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.dropna(subset=numeric_cols, inplace=True)

    # Moving averages
    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()

    # RSI
    df["RSI"] = ta.rsi(df["Close"], length=14)

    # MACD
    macd = ta.macd(df["Close"])
    df["MACD"] = macd["MACD_12_26_9"]
    df["MACD_signal"] = macd["MACDs_12_26_9"]

    # Bollinger Bands
    bb = ta.bbands(df["Close"], length=20, std=2)
    df["BB_upper"] = bb.iloc[:, 0]
    df["BB_lower"] = bb.iloc[:, 2]

    # Price change %
    df["Price_pct"] = df["Close"].pct_change() * 100

    # Volume change %
    df["Vol_pct"] = df["Volume"].pct_change() * 100

    # Previous day direction
    df["Prev_dir"] = (df["Close"].diff() > 0).astype(int)

    df.dropna(inplace=True)

    # Add stock name
    df["Stock"] = ticker

    return df


# PROCESS ALL
def process_all():
    for ticker in nifty_200:
        file_path = f"{raw_folder}/{ticker}.csv"

        if not os.path.exists(file_path):
            continue

        print(f"Processing {ticker}...")
        df = process_file(file_path, ticker)

        if df is not None:
            df.to_csv(f"{processed_folder}/{ticker}_processed.csv", index=False)
        else:
            print(f"Skipping {ticker}, insufficient data")


# RUN
download_stocks()
process_all()

print("All done!")
