import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import requests
import os
import glob
from datetime import datetime, timedelta
from transformers import pipeline

# 1. Page Config & Setup
st.set_page_config(page_title="AI Multi-Stock Predictor", layout="centered")
st.title("📈 AI Stock Predictor (Multi-Ticker)")

# Cache the sentiment pipeline (heavy asset)
@st.cache_resource
def load_sentiment_pipeline():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

sentiment_analyzer = load_sentiment_pipeline()

# 2. Sidebar Inputs (MODIFIED: Looking inside /models folder)
st.sidebar.header("Settings")

# Find all files ending in _model.pkl inside the 'models' directory
model_dir = "models"
trained_files = glob.glob(os.path.join(model_dir, "*_model.pkl"))
# Extract just the ticker name (e.g., 'AAPL' from 'models/AAPL_model.pkl')
available_tickers = sorted([os.path.basename(f).split("_")[0] for f in trained_files])

if not available_tickers:
    st.sidebar.warning("No trained models found in /models/ folder.")
    symbol = st.sidebar.text_input("Stock Symbol (Manual)", value="AAPL").upper()
else:
    symbol = st.sidebar.selectbox("Select Trained Ticker", options=available_tickers)

api_key = st.sidebar.text_input("NewsAPI Key", type="password")

# 3. Helper Functions
def get_live_sentiment(keyword):
    """Fetches news for the past 24 hours."""
    past_24h = (datetime.utcnow() - timedelta(hours=24)).strftime('%Y-%m-%dT%H:%M:%S')
    # Corrected NewsAPI URL (Added /v2/everything?q=)
    url = f"https://newsapi.org{keyword}&from={past_24h}&sortBy=publishedAt&language=en&apiKey={api_key}"
    try:
        response = requests.get(url).json()
        articles = response.get("articles", [])
        scores = []
        for art in articles[:5]: 
            text = (art['title'] or "") + ". " + (art.get('description') or "")
            if text.strip():
                res = sentiment_analyzer(text[:512])[0]
                score = res['score']
                polarity = score if res['label'] == 'POSITIVE' else -score
                scores.append(polarity)
        return np.mean(scores) if scores else 0.0
    except:
        return 0.0

# 4. Main App Logic
if st.button("Generate Prediction"):
    # Updated paths to look inside the /models directory
    model_path = os.path.join(model_dir, f"{symbol}_model.pkl")
    scaler_path = os.path.join(model_dir, f"{symbol}_scaler.pkl")

    if not api_key:
        st.error("Please enter your NewsAPI key in the sidebar.")
    elif not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error(f"Missing files for {symbol} in /models/ folder.")
    else:
        with st.spinner(f"Analyzing {symbol} using pre-trained model..."):
            try:
                # Load the specific ticker's frozen scaler and model from /models
                model = joblib.load(model_path)
                scaler = joblib.load(scaler_path)

                # A. Fetch Latest Market Data (Using 5d to handle the weekend gap)
                ticker = yf.Ticker(symbol)
                hist = ticker.history(period="5d") 
                
                if len(hist) < 2:
                    st.error("Could not fetch enough market data for this ticker.")
                else:
                    hist = hist.tail(2)
                    latest_data = hist.iloc[-1]
                    prev_close = hist.iloc[-2]['Close']
                    current_return = (latest_data['Close'] - prev_close) / prev_close
                    
                    # B. Fetch live sentiment
                    sentiment_score = get_live_sentiment(symbol)
                    
                    # C. Feature Vector (Must match order in train.py)
                    feature_values = np.array([[
                        latest_data['Open'], 
                        latest_data['High'], 
                        latest_data['Low'], 
                        latest_data['Close'], 
                        latest_data['Volume'],
                        current_return,
                        sentiment_score
                    ]])
                    
                    # D. NORMALIZE (Using the ticker's specific training math)
                    feature_scaled = scaler.transform(feature_values)
                    
                    # E. PREDICT
                    prediction = model.predict(feature_scaled)[0]
                    prob = model.predict_proba(feature_scaled)[0]

                    # 5. Display Results
                    st.divider()
                    st.subheader(f"Strategy Results: {symbol}")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Latest Close", f"${latest_data['Close']:.2f}")
                        st.write(f"**Live Sentiment:** {sentiment_score:.2f}")
                    
                    with col2:
                        if prediction == 1:
                            st.success(f"**PREDICTION: UP** (Confidence: {prob[1]:.2%})")
                        else:
                            st.error(f"**PREDICTION: DOWN** (Confidence: {prob[0]:.2%})")
                    
                    st.info(f"Loaded assets from: `{model_path}`")

            except Exception as e:
                st.error(f"System Error: {e}")

# Run via terminal: streamlit run app.py
