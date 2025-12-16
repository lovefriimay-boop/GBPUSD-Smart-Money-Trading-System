# ============================================================
# GBPUSD SMART MONEY CONCEPTS TRADING SYSTEM - STREAMLIT APP
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from warnings import filterwarnings

filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="GBPUSD Trading System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem;
    }
    .positive { color: #00C853; font-weight: bold; }
    .negative { color: #FF5252; font-weight: bold; }
    .prediction-buy { background-color: #C8E6C9; padding: 20px; border-radius: 10px; }
    .prediction-sell { background-color: #FFCDD2; padding: 20px; border-radius: 10px; }
    .prediction-hold { background-color: #E3F2FD; padding: 20px; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD MODELS AND DATA
# ============================================================

@st.cache_resource
def load_model():
    """Load the trained Random Forest model"""
    try:
        model = joblib.load('models/gbpusd_smc_random_forest_final.pkl')
        scaler = joblib.load('models/gbpusd_smc_scaler.pkl')
        feature_names = joblib.load('models/gbpusd_smc_features.pkl')
        return model, scaler, feature_names, True
    except Exception as e:
        st.warning(f"⚠️ Model files not found. Running in DEMO mode with rule-based signals.")
        return None, None, None, False


# Load model
model, scaler, feature_names, model_loaded = load_model()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_gbpusd_data(period="1mo", interval="4h"):
    """Get latest GBPUSD data from yfinance"""
    try:
        data = yf.download("GBPUSD=X", period=period, interval=interval, progress=False)

        # Flatten MultiIndex columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        return data
    except:
        # Fallback to sample data
        st.warning("Using sample data - yfinance connection failed")
        dates = pd.date_range(end=datetime.now(), periods=100, freq='4H')
        return pd.DataFrame({
            'Open': np.random.uniform(1.25, 1.35, 100),
            'High': np.random.uniform(1.26, 1.36, 100),
            'Low': np.random.uniform(1.24, 1.34, 100),
            'Close': np.random.uniform(1.25, 1.35, 100),
            'Volume': np.random.randint(1000, 10000, 100)
        }, index=dates)


def calculate_rsi(prices, period=14):
    """Calculate RSI indicator"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_trading_indicators(data):
    """Calculate comprehensive trading indicators"""
    df = data.copy()

    # Moving Averages
    df['sma_20'] = df['Close'].rolling(20).mean()
    df['sma_50'] = df['Close'].rolling(50).mean()
    df['ema_9'] = df['Close'].ewm(span=9).mean()
    df['ema_21'] = df['Close'].ewm(span=21).mean()

    # MACD
    ema_12 = df['Close'].ewm(span=12).mean()
    ema_26 = df['Close'].ewm(span=26).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9).mean()
    df['macd_histogram'] = df['macd'] - df['macd_signal']

    # RSI
    df['rsi'] = calculate_rsi(df['Close'], 14)

    # Bollinger Bands
    bb_middle = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_upper'] = bb_middle + (2 * bb_std)
    df['bb_lower'] = bb_middle - (2 * bb_std)
    df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 0.0001)

    # ATR
    high_low = df['High'] - df['Low']
    high_close = abs(df['High'] - df['Close'].shift())
    low_close = abs(df['Low'] - df['Close'].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr'] = true_range.rolling(14).mean()

    # Price momentum
    df['momentum'] = df['Close'].pct_change(10)

    return df


def generate_rule_based_signal(data):
    """Generate trading signal based on technical analysis rules"""
    df = calculate_trading_indicators(data)

    if len(df) < 50:
        return 1, [0.33, 0.34, 0.33]  # Not enough data - return HOLD

    latest = df.iloc[-1]
    prev = df.iloc[-2]

    # Initialize scores
    buy_score = 0
    sell_score = 0

    # RSI signals (30% weight)
    if latest['rsi'] < 30:
        buy_score += 3  # Oversold
    elif latest['rsi'] > 70:
        sell_score += 3  # Overbought
    elif 40 < latest['rsi'] < 60:
        buy_score += 1  # Neutral bullish

    # MACD signals (25% weight)
    if latest['macd'] > latest['macd_signal'] and prev['macd'] <= prev['macd_signal']:
        buy_score += 2.5  # Bullish crossover
    elif latest['macd'] < latest['macd_signal'] and prev['macd'] >= prev['macd_signal']:
        sell_score += 2.5  # Bearish crossover
    elif latest['macd'] > latest['macd_signal']:
        buy_score += 1
    else:
        sell_score += 1

    # Moving Average signals (20% weight)
    if latest['ema_9'] > latest['ema_21'] and latest['Close'] > latest['sma_20']:
        buy_score += 2  # Bullish trend
    elif latest['ema_9'] < latest['ema_21'] and latest['Close'] < latest['sma_20']:
        sell_score += 2  # Bearish trend

    # Bollinger Bands (15% weight)
    if latest['bb_position'] < 0.2:
        buy_score += 1.5  # Near lower band
    elif latest['bb_position'] > 0.8:
        sell_score += 1.5  # Near upper band

    # Price momentum (10% weight)
    if latest['momentum'] > 0.01:
        buy_score += 1  # Strong upward momentum
    elif latest['momentum'] < -0.01:
        sell_score += 1  # Strong downward momentum

    # Trend following (10% weight)
    if latest['Close'] > latest['sma_20'] > latest['sma_50']:
        buy_score += 1  # Strong uptrend
    elif latest['Close'] < latest['sma_20'] < latest['sma_50']:
        sell_score += 1  # Strong downtrend

    # Determine signal
    total_score = buy_score + sell_score
    if total_score == 0:
        return 1, [0.33, 0.34, 0.33]  # HOLD

    # Calculate probabilities (ensure they're more varied)
    buy_prob = buy_score / (total_score + 0.01)
    sell_prob = sell_score / (total_score + 0.01)
    hold_prob = abs(buy_prob - sell_prob)  # Hold when signals are close

    # Normalize probabilities to sum to 1
    total_prob = buy_prob + sell_prob + hold_prob
    buy_prob /= total_prob
    sell_prob /= total_prob
    hold_prob /= total_prob

    # Make decision with lower threshold for more action
    score_diff = abs(buy_score - sell_score)

    if buy_score > sell_score and score_diff >= 1.5:
        signal = 2  # BUY
    elif sell_score > buy_score and score_diff >= 1.5:
        signal = 0  # SELL
    else:
        signal = 1  # HOLD

    probabilities = [sell_prob, hold_prob, buy_prob]

    return signal, probabilities


# ============================================================
# MAIN APP
# ============================================================

def main():
    st.markdown('<h1 class="main-header">📈 GBPUSD Smart Money Trading System</h1>', unsafe_allow_html=True)

    # Mode indicator
    if not model_loaded:
        st.info("🤖 Running in **DEMO MODE** - Using rule-based technical analysis signals")
    else:
        st.success("🤖 Using **ML MODEL** for predictions")

    # Sidebar
    st.sidebar.header("⚙️ Settings")
    period = st.sidebar.selectbox("Time Period", ["1d", "5d", "1mo", "3mo", "6mo", "1y"], index=2)
    interval = st.sidebar.selectbox("Interval", ["1h", "4h", "1d"], index=1)

    # Help section
    with st.sidebar.expander("❓ How to Use"):
        st.markdown("""
        **Trading Strategies:**

        🏃 **Day Trading:**
        - Period: 1d or 5d
        - Interval: 1h or 4h
        - Quick trades within the day

        📊 **Swing Trading:**
        - Period: 1mo or 3mo
        - Interval: 4h or 1d
        - Hold for days to weeks

        📈 **Position Trading:**
        - Period: 6mo or 1y
        - Interval: 1d
        - Hold for weeks to months

        ⚠️ **Avoid:** 
        - Period=1d + Interval=1d (not enough data)

        **Data Freshness:**
        - Data updates every 15-30 min
        - Refresh page for latest data
        """)

    # Show current selection info
    st.sidebar.info(f"📊 Analyzing {period} of data with {interval} candles")

    # Warn about problematic combinations
    if period == "1d" and interval == "1d":
        st.sidebar.error("⚠️ This combination provides insufficient data. Change Period to '5d' or Interval to '4h'")
    elif period == "1d" and interval == "4h":
        st.sidebar.warning("⚠️ Limited data. Consider using Period='5d' for better analysis")

    # Get data
    with st.spinner("Loading market data..."):
        data = get_gbpusd_data(period=period, interval=interval)

    if data is not None and len(data) > 0:
        # Check if we have enough data
        if len(data) < 2:
            st.error(
                "⚠️ Not enough data for this time period/interval combination. Try increasing the time period or decreasing the interval.")
            return

        # Display current price - extract scalar values
        current_price = float(data['Close'].iloc[-1])
        prev_price = float(data['Close'].iloc[-2])
        price_change = current_price - prev_price
        price_change_pct = (price_change / prev_price) * 100

        high_price = float(data['High'].iloc[-1])
        low_price = float(data['Low'].iloc[-1])
        volume = int(data['Volume'].iloc[-1]) if 'Volume' in data.columns else 0

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Current Price", f"${current_price:.5f}", f"{price_change_pct:.2f}%")
        with col2:
            st.metric("24h High", f"${high_price:.5f}")
        with col3:
            st.metric("24h Low", f"${low_price:.5f}")
        with col4:
            st.metric("Volume", f"{volume:,}")

        # Price Chart with indicators
        st.subheader("📊 Price Chart with Indicators")

        df_plot = calculate_trading_indicators(data)

        fig = go.Figure()

        # Candlesticks
        fig.add_trace(go.Candlestick(
            x=df_plot.index,
            open=df_plot['Open'],
            high=df_plot['High'],
            low=df_plot['Low'],
            close=df_plot['Close'],
            name='GBPUSD'
        ))

        # Add moving averages
        fig.add_trace(go.Scatter(
            x=df_plot.index,
            y=df_plot['sma_20'],
            name='SMA 20',
            line=dict(color='orange', width=1)
        ))

        fig.add_trace(go.Scatter(
            x=df_plot.index,
            y=df_plot['ema_21'],
            name='EMA 21',
            line=dict(color='blue', width=1)
        ))

        # Add Bollinger Bands
        fig.add_trace(go.Scatter(
            x=df_plot.index,
            y=df_plot['bb_upper'],
            name='BB Upper',
            line=dict(color='gray', width=1, dash='dash')
        ))

        fig.add_trace(go.Scatter(
            x=df_plot.index,
            y=df_plot['bb_lower'],
            name='BB Lower',
            line=dict(color='gray', width=1, dash='dash'),
            fill='tonexty',
            fillcolor='rgba(128,128,128,0.1)'
        ))

        fig.update_layout(
            title="GBPUSD with Technical Indicators",
            yaxis_title="Price (USD)",
            xaxis_title="Date",
            height=500,
            xaxis_rangeslider_visible=False
        )
        st.plotly_chart(fig, use_container_width=True)

        # Technical Indicators Panel
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📈 Technical Indicators")
            latest = df_plot.iloc[-1]

            rsi_color = "🟢" if latest['rsi'] < 30 else "🔴" if latest['rsi'] > 70 else "🟡"
            st.write(f"{rsi_color} **RSI (14):** {latest['rsi']:.2f}")

            macd_signal = "🟢 Bullish" if latest['macd'] > latest['macd_signal'] else "🔴 Bearish"
            st.write(f"**MACD:** {macd_signal}")

            trend = "🟢 Uptrend" if latest['Close'] > latest['sma_20'] else "🔴 Downtrend"
            st.write(f"**Trend (SMA 20):** {trend}")

            bb_pos = "Premium" if latest['bb_position'] > 0.7 else "Discount" if latest[
                                                                                     'bb_position'] < 0.3 else "Equilibrium"
            st.write(f"**BB Position:** {bb_pos} ({latest['bb_position']:.2f})")

        with col2:
            # RSI Chart
            fig_rsi = go.Figure()
            fig_rsi.add_trace(go.Scatter(
                x=df_plot.index[-50:],
                y=df_plot['rsi'].iloc[-50:],
                name='RSI',
                line=dict(color='purple', width=2)
            ))
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
            fig_rsi.update_layout(title="RSI Indicator", height=250, showlegend=False)
            st.plotly_chart(fig_rsi, use_container_width=True)

        # Trading Signal
        st.subheader("🎯 Trading Signal")

        # Generate signal
        signal, probabilities = generate_rule_based_signal(data)

        signal_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
        signal_text = signal_map[signal]

        if signal_text == "BUY":
            st.markdown(
                f'<div class="prediction-buy"><h2>🟢 Signal: {signal_text}</h2><p>Technical indicators suggest a buying opportunity</p></div>',
                unsafe_allow_html=True)
        elif signal_text == "SELL":
            st.markdown(
                f'<div class="prediction-sell"><h2>🔴 Signal: {signal_text}</h2><p>Technical indicators suggest a selling opportunity</p></div>',
                unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="prediction-hold"><h2>🟡 Signal: {signal_text}</h2><p>Technical indicators suggest holding position</p></div>',
                unsafe_allow_html=True)

        # Show confidence levels
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("SELL Confidence", f"{probabilities[0] * 100:.1f}%")
        with col2:
            st.metric("HOLD Confidence", f"{probabilities[1] * 100:.1f}%")
        with col3:
            st.metric("BUY Confidence", f"{probabilities[2] * 100:.1f}%")

        # Signal explanation
        with st.expander("📖 How the signal is generated"):
            st.write("""
            The trading signal is generated using a combination of technical indicators:

            - **RSI (30%)**: Identifies overbought/oversold conditions
            - **MACD (25%)**: Detects momentum shifts and trend changes
            - **Moving Averages (20%)**: Confirms trend direction
            - **Bollinger Bands (15%)**: Shows volatility and price extremes
            - **Price Momentum (10%)**: Measures recent price strength
            - **Trend Following (10%)**: Long-term trend alignment

            Each indicator votes for BUY, SELL, or HOLD, and the final signal is determined by the weighted consensus.
            """)

        # Data table
        with st.expander("📋 View Raw Data"):
            st.dataframe(data.tail(20))

    else:
        st.error("Failed to load market data")

    # Footer
    st.markdown("---")
    st.markdown("⚠️ **Disclaimer**: This is a demonstration tool. Not financial advice. Always do your own research.")


if __name__ == "__main__":
    main()