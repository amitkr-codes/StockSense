import os

import pandas as pd
import requests
import streamlit as st

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"  # gemini-2.0-flash shut down 2026-06-01; override with GEMINI_MODEL
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
REQUEST_TIMEOUT_SECONDS = 30
WINDOW_DAYS = 30
MIN_ROWS = 5

SYSTEM_INSTRUCTION = (
    "You describe stock market data that the user supplies. Summarise only the numbers given. "
    "Do not give buy, sell or hold recommendations, price targets or predictions, and do not "
    "guess about the future. Mention what the figures do not show. Use short plain-text sections."
)


def _get_setting(name, default=None):
    """Read a setting from the environment first, then Streamlit secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:  # no secrets file, or the key is missing
        return default


def get_api_key():
    return _get_setting("GEMINI_API_KEY")


def get_model():
    return _get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def summarise_history(data, window_days=WINDOW_DAYS):
    """Return recent price/volume statistics, or None if there is not enough data.

    Uses date-based filtering: DataFrame.last() was removed in pandas 3.
    """
    if data is None or len(data) == 0 or not {"Close", "Volume"}.issubset(data.columns):
        return None
    end = data.index.max()
    recent = data[data.index > end - pd.Timedelta(days=window_days)]
    if len(recent) < MIN_ROWS:
        return None
    prior = data[
        (data.index > end - pd.Timedelta(days=2 * window_days))
        & (data.index <= end - pd.Timedelta(days=window_days))
    ]
    volume_change_pct = None
    if len(prior) >= MIN_ROWS and prior["Volume"].mean() > 0:
        volume_change_pct = (recent["Volume"].mean() / prior["Volume"].mean() - 1) * 100
    return {
        "days": len(recent),
        "avg_close": float(recent["Close"].mean()),
        "high": float(recent["Close"].max()),
        "low": float(recent["Close"].min()),
        "volume_change_pct": volume_change_pct,
    }


def describe_volume(change_pct):
    if change_pct is None:
        return "not enough history to compare"
    if change_pct > 10:
        return f"average volume is {change_pct:.0f}% higher than in the previous 30 days"
    if change_pct < -10:
        return f"average volume is {abs(change_pct):.0f}% lower than in the previous 30 days"
    return "average volume is similar to the previous 30 days"


def _fmt(value, prefix="", suffix="", digits=2):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{prefix}{value:,.{digits}f}{suffix}"
    return str(value)


def build_prompt(symbol, current_price, stats, info):
    market_cap = info.get("marketCap")
    return f"""Describe this market data for {symbol}. Use only these figures. "N/A" means the data was not available.
- Current price: {_fmt(current_price, '$')}
- Last {stats['days']} trading days average close: {_fmt(stats['avg_close'], '$')}
- Last {stats['days']} trading days high / low close: {_fmt(stats['high'], '$')} / {_fmt(stats['low'], '$')}
- Volume: {describe_volume(stats['volume_change_pct'])}
- P/E ratio: {_fmt(info.get('trailingPE'))}
- Market cap: {_fmt(market_cap / 1e9 if market_cap else None, '$', 'B')}
- 52 week high / low: {_fmt(info.get('fiftyTwoWeekHigh'), '$')} / {_fmt(info.get('fiftyTwoWeekLow'), '$')}

Write: 1) what the recent price range shows, 2) how the current price compares with the 52 week range,
3) what these figures cannot tell us. Keep it short."""


def analyze_stock_data(data, symbol, info, current_price=None):
    """Return (text, error). Exactly one of them is None."""
    stats = summarise_history(data)
    if stats is None:
        return None, "Not enough recent price data to generate a summary."

    api_key = get_api_key()
    if not api_key:
        return None, "AI summary is disabled: GEMINI_API_KEY is not configured (see README)."

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"parts": [{"text": build_prompt(symbol, current_price, stats, info)}]}],
    }
    try:
        # The key goes in a header, not in the URL, so it does not end up in logs.
        r = requests.post(
            GEMINI_URL.format(model=get_model()),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        return None, "Could not reach the Gemini API. Please try again later."

    if r.status_code != 200:
        return None, f"The Gemini API returned an error (HTTP {r.status_code})."
    try:
        return r.json()["candidates"][0]["content"]["parts"][0]["text"], None
    except (KeyError, IndexError, TypeError, ValueError):
        return None, "The Gemini API returned a response this app could not read."


def format_recommendation(analysis, error=None):
    """Show the AI summary, or the reason it is unavailable."""
    st.markdown("---")
    st.subheader("🤖 AI-Generated Data Summary")
    if error:
        st.warning(error)
    elif analysis:
        st.markdown(analysis)
        st.info(
            "⚠️ AI-generated description of the figures above. It is not financial advice and "
            "does not predict future prices. It can be wrong, so check the data yourself."
        )
    st.markdown("---")
