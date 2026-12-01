"""Tests run offline: yfinance and Gemini are mocked."""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ai_recommendations as ai  # noqa: E402
import utils  # noqa: E402


def make_history(days=90, volume_step=0):
    idx = pd.bdate_range(end="2026-11-27", periods=days, tz="America/New_York", name="Date")  # yfinance names its index "Date"
    close = np.linspace(100, 120, days)
    volume = 1_000_000 + volume_step * np.arange(days)
    return pd.DataFrame(
        {"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": volume}, index=idx
    )


INFO = {"currentPrice": 120.0, "previousClose": 119.0, "marketCap": 2e12, "trailingPE": 30.5,
        "fiftyTwoWeekHigh": 125.0, "fiftyTwoWeekLow": 90.0, "volume": 1_000_000}


# --- summarise_history -------------------------------------------------------
def test_summary_uses_30_calendar_day_window_without_DataFrame_last():
    assert not hasattr(pd.DataFrame, "last"), "this test documents the pandas 3 removal"
    stats = ai.summarise_history(make_history())
    assert stats is not None
    assert 18 <= stats["days"] <= 23
    assert stats["low"] < stats["avg_close"] < stats["high"]


@pytest.mark.parametrize("data", [None, pd.DataFrame(), make_history(3)])
def test_summary_returns_none_when_data_missing_or_too_short(data):
    assert ai.summarise_history(data) is None


def test_summary_requires_expected_columns():
    assert ai.summarise_history(make_history().drop(columns=["Volume"])) is None


def test_volume_change_detects_rising_and_falling_volume():
    rising = ai.summarise_history(make_history(volume_step=20_000))
    falling = ai.summarise_history(make_history(volume_step=-5_000))
    assert rising["volume_change_pct"] > 10 and "higher" in ai.describe_volume(rising["volume_change_pct"])
    assert falling["volume_change_pct"] < -10 and "lower" in ai.describe_volume(falling["volume_change_pct"])


def test_volume_change_is_none_without_enough_history():
    stats = ai.summarise_history(make_history(days=25))
    assert stats is not None and stats["volume_change_pct"] is None
    assert "not enough" in ai.describe_volume(None)


# --- prompt ------------------------------------------------------------------
def test_prompt_marks_missing_values_as_na_and_never_zero():
    stats = ai.summarise_history(make_history())
    prompt = ai.build_prompt("TEST", None, stats, {})
    assert "N/A" in prompt and "$0.00" not in prompt


def test_prompt_and_system_instruction_do_not_ask_for_recommendations():
    stats = ai.summarise_history(make_history())
    text = (ai.build_prompt("TEST", 120.0, stats, INFO) + ai.SYSTEM_INSTRUCTION).lower()
    assert "do not give buy, sell or hold" in text
    assert "6-12 months" not in text and "5-10 years" not in text


# --- Gemini call (mocked) ----------------------------------------------------
def ok_response(text="Summary text"):
    r = MagicMock(status_code=200)
    r.json.return_value = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return r


def test_missing_key_gives_clear_message_and_no_request(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ai, "get_api_key", lambda: None)
    post = MagicMock()
    monkeypatch.setattr(ai.requests, "post", post)
    text, err = ai.analyze_stock_data(make_history(), "TEST", INFO, 120.0)
    assert text is None and "GEMINI_API_KEY" in err
    post.assert_not_called()


def test_successful_call_sends_key_in_header_with_timeout(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "some-model")
    post = MagicMock(return_value=ok_response())
    monkeypatch.setattr(ai.requests, "post", post)
    text, err = ai.analyze_stock_data(make_history(), "TEST", INFO, 120.0)
    assert (text, err) == ("Summary text", None)
    args, kwargs = post.call_args
    assert "fake-test-key" not in args[0]  # not in the URL
    assert "some-model:generateContent" in args[0]
    assert kwargs["headers"]["x-goog-api-key"] == "fake-test-key"
    assert kwargs["timeout"] == ai.REQUEST_TIMEOUT_SECONDS


def test_default_model_is_gemini_3_6_flash(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(ai, "_get_setting", lambda name, default=None: default)
    assert ai.DEFAULT_GEMINI_MODEL == "gemini-3.6-flash"
    assert ai.get_model() == "gemini-3.6-flash"


def test_gemini_model_env_override_is_used(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "custom-model")
    assert ai.get_model() == "custom-model"


def test_default_request_url_uses_default_model_and_keeps_key_in_header(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(ai, "_get_setting", lambda name, default=None: "fake-test-key" if name == "GEMINI_API_KEY" else default)
    post = MagicMock(return_value=ok_response())
    monkeypatch.setattr(ai.requests, "post", post)
    ai.analyze_stock_data(make_history(), "TEST", INFO, 120.0)
    args, kwargs = post.call_args
    assert args[0] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent"
    assert "fake-test-key" not in args[0] and "key=" not in args[0]
    assert kwargs["headers"]["x-goog-api-key"] == "fake-test-key"
    assert kwargs["timeout"] == 30


@pytest.mark.parametrize("status", [400, 403, 429, 500])
def test_http_errors_do_not_leak_response_body(monkeypatch, status):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    resp = MagicMock(status_code=status, text="SECRET-DETAIL fake-test-key")
    monkeypatch.setattr(ai.requests, "post", MagicMock(return_value=resp))
    text, err = ai.analyze_stock_data(make_history(), "TEST", INFO, 120.0)
    assert text is None and str(status) in err
    assert "SECRET-DETAIL" not in err and "fake-test-key" not in err


@pytest.mark.parametrize("exc", [requests.Timeout(), requests.ConnectionError()])
def test_network_errors_are_handled(monkeypatch, exc):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr(ai.requests, "post", MagicMock(side_effect=exc))
    text, err = ai.analyze_stock_data(make_history(), "TEST", INFO, 120.0)
    assert text is None and "Gemini" in err


@pytest.mark.parametrize("body", [{}, {"candidates": []}, {"candidates": [{"content": {}}]}])
def test_malformed_response_is_handled(monkeypatch, body):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    r = MagicMock(status_code=200)
    r.json.return_value = body
    monkeypatch.setattr(ai.requests, "post", MagicMock(return_value=r))
    text, err = ai.analyze_stock_data(make_history(), "TEST", INFO, 120.0)
    assert text is None and "could not read" in err


def test_not_enough_data_skips_the_api_call(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    post = MagicMock()
    monkeypatch.setattr(ai.requests, "post", post)
    text, err = ai.analyze_stock_data(make_history(3), "TEST", INFO, 120.0)
    assert text is None and "Not enough" in err
    post.assert_not_called()


# --- get_stock_data ----------------------------------------------------------
def test_unknown_symbol_returns_none(monkeypatch):
    ticker = MagicMock()
    ticker.history.return_value = pd.DataFrame()
    ticker.info = {"trailingPegRatio": None}  # what yfinance returns for unknown symbols
    monkeypatch.setattr(utils.yf, "Ticker", MagicMock(return_value=ticker))
    assert utils.get_stock_data("ZZZZZQQ") == (None, None)


@pytest.mark.parametrize("symbol", ["", "   ", None])
def test_blank_symbol_returns_none_without_network(monkeypatch, symbol):
    ticker_cls = MagicMock()
    monkeypatch.setattr(utils.yf, "Ticker", ticker_cls)
    assert utils.get_stock_data(symbol) == (None, None)
    ticker_cls.assert_not_called()


def test_valid_symbol_returns_history_and_info(monkeypatch):
    ticker = MagicMock()
    ticker.history.return_value = make_history()
    ticker.info = INFO
    monkeypatch.setattr(utils.yf, "Ticker", MagicMock(return_value=ticker))
    hist, info = utils.get_stock_data(" aapl ")
    assert len(hist) == 90 and info["currentPrice"] == 120.0


def test_key_metrics_use_na_for_missing_and_dividend_is_not_scaled_twice():
    metrics = utils.get_key_metrics({"dividendYield": 0.31}).set_index("Metric")["Value"]
    assert metrics["Dividend Yield"] == "0.31%"
    assert metrics["Market Cap"] == "N/A" and metrics["PE Ratio"] == "N/A"
    empty = utils.get_key_metrics({}).set_index("Metric")["Value"]
    assert empty["Dividend Yield"] == "N/A"


# --- complete workflow through the Streamlit app (mocked data + Gemini) -------
def run_app(monkeypatch, symbol="AAPL", gemini=None, key="fake-test-key", hist=None, info=None):
    from streamlit.testing.v1 import AppTest

    ticker = MagicMock()
    ticker.history.return_value = make_history() if hist is None else hist
    ticker.info = INFO if info is None else info
    monkeypatch.setattr(utils.yf, "Ticker", MagicMock(return_value=ticker))
    if key:
        monkeypatch.setenv("GEMINI_API_KEY", key)
    else:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setattr(ai, "get_api_key", lambda: None)
    monkeypatch.setattr(ai.requests, "post", gemini or MagicMock(return_value=ok_response("AI says: range 100-120.")))
    at = AppTest.from_file(str(ROOT / "main.py"), default_timeout=30)
    at.run()
    if symbol != "AAPL":
        at.text_input[0].set_value(symbol).run()
    return at


def test_app_full_workflow_shows_summary_and_disclaimer(monkeypatch):
    at = run_app(monkeypatch)
    assert not at.exception
    assert any("AI says" in m.value for m in at.markdown)
    assert any("not financial advice" in i.value.lower() for i in at.info)
    assert [m.label for m in at.metric] == ["Current Price", "Trading Volume", "Market Cap"]


def test_app_unknown_symbol_shows_error_not_crash(monkeypatch):
    at = run_app(monkeypatch, hist=pd.DataFrame(), info={"trailingPegRatio": None})
    assert not at.exception
    assert any("Unable to fetch" in e.value for e in at.error)


def test_app_without_api_key_still_shows_data_and_a_warning(monkeypatch):
    at = run_app(monkeypatch, key=None)
    assert not at.exception
    assert any("GEMINI_API_KEY" in w.value for w in at.warning)
    assert len(at.metric) == 3


def test_app_missing_info_fields_show_na_not_zero(monkeypatch):
    at = run_app(monkeypatch, info={})
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Trading Volume"] == "N/A" and values["Market Cap"] == "N/A"
    assert values["Current Price"].startswith("$120")  # falls back to last close
