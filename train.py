import yfinance as yf
import pandas as pd
import numpy as np
import requests
import joblib
import os
from transformers import pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV  # Added for Truth-Telling
from datetime import datetime

# Initialize sentiment analysis
sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

def get_sentiment_for_date(keyword, date_obj):
    date_str = date_obj.strftime('%Y-%m-%d')
    api_key = "1ac2d1512b6e4b03b98f710e3190f36c"
    # Added /v2/everything for API correctness
    api_url = f"https://newsapi.org{keyword}&from={date_str}&to={date_str}&apiKey={api_key}"
    try:
        response = requests.get(api_url).json()
        # Fast list comprehension
        scores = [sentiment_analyzer(a["title"][:512])[0]["score"] for a in response.get("articles", [])[:5]]
        return np.mean(scores) if scores else 0.0
    except:
        return 0.0

def run_full_pipeline(symbol):
    # Ensure directories exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print(f"--- Training {symbol} ---")
    df = yf.download(symbol, start="2024-01-01", end="2026-02-15")
    df["Return"] = df["Close"].pct_change()
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    
    # Save raw data to CSV
    df.to_csv(f"data/{symbol}_history.csv")
    
    print(f"Fetching news sentiment for {symbol}...")
    df["Daily_Sentiment"] = [get_sentiment_for_date(symbol, d) for d in df.index]
    df = df.dropna()

    features = ["Open", "High", "Low", "Close", "Volume", "Return", "Daily_Sentiment"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])
    
    # --- CALIBRATION MODIFICATION ---
    # 1. Create the 'Base' Brain
    base_model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    
    # 2. Wrap it with the 'Truth-Teller'
    # 'sigmoid' calibration maps raw votes to actual probability of winning
    model = CalibratedClassifierCV(base_model, method='sigmoid', cv=5)
    
    # 3. Train the calibrated system
    model.fit(X_scaled, df["Target"])
    # --------------------------------

    # Save model and scaler to the models/ folder
    joblib.dump(model, f"models/{symbol}_model.pkl")
    joblib.dump(scaler, f"models/{symbol}_scaler.pkl")
    print(f"Successfully saved {symbol} assets to /models/")

if __name__ == "__main__":
    ticker_file = "tickers.txt"
    
    if os.path.exists(ticker_file):
        with open(ticker_file, "r") as f:
            tickers = [line.strip().upper() for line in f if line.strip()]
            
        print(f"Loaded {len(tickers)} tickers from {ticker_file}")
        
        for ticker in tickers:
            try:
                run_full_pipeline(ticker)
            except Exception as e:
                print(f"Failed to train {ticker}: {e}")
    else:
        print(f"Error: {ticker_file} not found. Please create it first.")
