# 📊 StockSense

A small Streamlit app that shows market data for a stock symbol and an AI-generated plain-language summary of those figures. Built with **Streamlit**, **yfinance**, **Plotly** and the **Gemini API**.

> **Not financial advice.** The AI text only describes the numbers on screen. It does not predict prices or recommend buying or selling, and it can be wrong. Yahoo Finance data comes through the unofficial `yfinance` library and may be delayed or incomplete.

## What it does
- Looks up a symbol and period (1 month to 5 years) on Yahoo Finance.
- Shows current price, volume, market cap and a candlestick chart.
- Shows key metrics (P/E, EPS, 52-week range, dividend yield) and the price history table, with CSV downloads. Missing values are shown as `N/A`.
- Sends a compact set of figures (30-day average/high/low close, volume vs the previous 30 days, P/E, market cap, 52-week range) to Gemini and shows its description. If the key is missing, the API fails, or there is not enough history, the app says so and still shows the data.

## What it does not do
No technical indicators (RSI, Bollinger Bands), no news or sentiment analysis, no forecasts or buy/sell signals.

## Setup
Tested on Python 3.14. Other versions, including Streamlit Community Cloud's Python 3.12, have not been tested with the pinned versions.

```sh
git clone https://github.com/amitkr-codes/StockSense.git
cd StockSense
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### Gemini API key (optional but needed for the AI summary)
Create a key at <https://ai.google.dev/>, then use **one** of:
- an environment variable: `GEMINI_API_KEY`
- `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`; this file is git-ignored)
- on Streamlit Community Cloud: paste the same lines into the app's *Secrets* settings

| Setting | Required | Default |
|---|---|---|
| `GEMINI_API_KEY` | for the AI summary | none (summary disabled) |
| `GEMINI_MODEL` | no | `gemini-3.6-flash` (the replacement Google recommends for the retired `gemini-2.0-flash`; check that your key can use the model you choose) |

Never commit a real key.

### Run
```sh
streamlit run main.py
```

## Tests
```sh
pip install -r requirements-dev.txt
pytest
```
The tests run offline: Yahoo Finance and Gemini are mocked. They cover the 30-day window (the old `DataFrame.last()` call no longer exists in pandas 3), unknown and blank symbols, missing data, API errors and timeouts, and the full app workflow. A live Gemini call is not part of the test suite.

## Known limitations
- `yfinance` can be rate-limited or change without notice.
- The AI summary is only as good as the figures sent to it; it is intentionally short.
- Free Streamlit Community Cloud apps go to sleep when idle.

## Project layout
`main.py` (UI) · `utils.py` (Yahoo data, metrics, chart) · `ai_recommendations.py` (summary statistics and Gemini call) · `styles.py` · `tests/`
