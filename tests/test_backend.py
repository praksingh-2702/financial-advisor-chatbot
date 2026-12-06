"""Run with:  pytest -q"""

from langchain_core.messages import AIMessage

import financial_advisor_backend as backend
from conftest import scripted_model


def test_price_and_trend_formats_currency_and_changes():
    out = backend.check_stock_price_and_trend.invoke({"ticker": " aapl "})
    assert out.startswith("AAPL: last close")
    assert "USD" in out and "5-day trend:" in out and "%" in out


def test_unknown_ticker_gives_helpful_message():
    out = backend.check_stock_price_and_trend.invoke({"ticker": "NOPE"})
    assert "No data found" in out and ".NS" in out


def test_valuation_formats_market_cap():
    out = backend.get_company_valuation_metrics.invoke({"ticker": "AAPL"})
    assert "4.62T" in out and "38.07" in out and "Apple Inc." in out


def test_indian_ticker_uses_inr():
    out = backend.check_stock_price_and_trend.invoke({"ticker": "RELIANCE.NS"})
    assert "INR" in out


def test_price_history_summary():
    out = backend.get_price_history.invoke({"ticker": "AAPL", "period": "6mo"})
    assert "return" in out and "max drawdown" in out


def test_invalid_period_falls_back():
    out = backend.get_price_history.invoke({"ticker": "AAPL", "period": "banana"})
    assert "over 6mo" in out


def test_technicals_include_rsi_and_smas():
    out = backend.get_technical_indicators.invoke({"ticker": "AAPL"})
    assert "RSI(14)" in out and "SMA50" in out and "SMA200" in out and "MACD" in out


def test_compare_builds_markdown_table():
    out = backend.compare_stocks.invoke({"tickers": ["AAPL", "NOPE"]})
    assert out.splitlines()[0].startswith("| Ticker")
    assert "| NOPE | no data" in out


def test_tool_errors_do_not_crash(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("rate limited")

    monkeypatch.setattr(backend, "fetch_history", boom)
    out = backend.check_stock_price_and_trend.invoke({"ticker": "AAPL"})
    assert "Could not fetch data" in out


def test_formatters():
    assert backend.fmt_big(1_500_000_000) == "1.50B"
    assert backend.fmt_big(None) == "N/A"
    assert backend.fmt_pct(0.153) == "15.30%"


def test_agent_calls_tool_and_remembers_thread(tmp_path):
    model = scripted_model(
        AIMessage(content="", tool_calls=[{"name": "check_stock_price_and_trend", "args": {"ticker": "AAPL"}, "id": "c1"}]),
        AIMessage(content="AAPL is trending up."),
    )
    agent, _ = backend.build_agent(model=model, db_path=str(tmp_path / "mem.db"))
    config = {"configurable": {"thread_id": "t1"}}
    result = agent.invoke({"messages": [("user", "How is AAPL doing?")]}, config=config)

    assert result["messages"][-1].content == "AAPL is trending up."
    tool_msg = next(m for m in result["messages"] if m.type == "tool")
    assert "AAPL: last close" in tool_msg.content
    # state is persisted in SQLite under the thread id
    assert len(agent.get_state(config).values["messages"]) == 4
