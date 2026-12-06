"""LangGraph ReAct agent and market-data tools for the Financial Advisor Chatbot.

The agent (Groq Llama 3.3) decides which tool to call; every tool pulls data
from Yahoo Finance through yfinance and returns a short, LLM-friendly string.
Conversation state is checkpointed to SQLite so chats survive restarts.
"""

from __future__ import annotations

import os
import sqlite3
import time
from functools import wraps

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ModelRequest, wrap_model_call
from langchain_core.messages import trim_messages
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

DB_PATH = os.getenv("FINANCE_DB_PATH", "finance_agent_memory.db")
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_HISTORY_MESSAGES = 30  # keeps long chats under Groq's context and rate limits
CACHE_TTL_SECONDS = 300  # avoids hammering Yahoo Finance (it rate-limits quickly)
VALID_PERIODS = ("1mo", "3mo", "6mo", "1y", "2y", "5y", "ytd", "max")

# Tools whose `ticker`/`tickers` argument the UI can turn into a price chart.
CHARTABLE_TOOLS = {
    "check_stock_price_and_trend",
    "get_price_history",
    "get_technical_indicators",
    "compare_stocks",
}

SYSTEM_PROMPT = """You are a financial research assistant inside a stock-analysis chat app.

How to work:
- Always use the tools for numbers (prices, ratios, returns). Never invent or guess figures.
- If the user gives a company name instead of a ticker, call search_ticker first.
- Indian stocks need an exchange suffix: .NS (NSE) or .BO (BSE), e.g. RELIANCE.NS.
- For "analyze X" questions, combine price trend, valuation, financial health and technicals.
- For "is X overvalued?", compare its P/E with its forward P/E, its growth, and peers if useful.
- Quote figures with their currency and say when data is unavailable.
- Dates: use only the "as of" dates the tools return. Never make up a date.

How to answer:
- Lead with the answer in one or two sentences, then the supporting numbers (a short
  markdown table works well for comparisons), then risks or caveats.
- Be concise. No filler.
- You give general information, not personalised investment advice. When the user asks
  whether to buy or sell, lay out the bull and bear case from the data and remind them
  to consider their own goals and risk tolerance; do not tell them what to do.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ttl_cache(seconds: int = CACHE_TTL_SECONDS):
    """Tiny time-based cache so repeated questions don't re-hit Yahoo Finance."""

    def decorator(func):
        store: dict = {}

        @wraps(func)
        def wrapper(*args):
            now = time.time()
            hit = store.get(args)
            if hit and now - hit[0] < seconds:
                return hit[1]
            value = func(*args)
            store[args] = (now, value)
            return value

        wrapper.cache_clear = store.clear  # type: ignore[attr-defined]
        return wrapper

    return decorator


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper().lstrip("$")


@ttl_cache()
def fetch_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    return yf.Ticker(ticker).history(period=period, auto_adjust=True)


@ttl_cache()
def fetch_info(ticker: str) -> dict:
    try:
        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}


def fmt_big(value) -> str:
    """4624460808192 -> '4.62T'."""
    if not isinstance(value, (int, float)) or pd.isna(value):
        return "N/A"
    for limit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= limit:
            return f"{value / limit:.2f}{suffix}"
    return f"{value:.2f}"


def fmt_num(value, digits: int = 2, suffix: str = "") -> str:
    if not isinstance(value, (int, float)) or pd.isna(value):
        return "N/A"
    return f"{value:.{digits}f}{suffix}"


def fmt_pct(value) -> str:
    """yfinance returns ratios such as 0.153 for 15.3%."""
    if not isinstance(value, (int, float)) or pd.isna(value):
        return "N/A"
    return f"{value * 100:.2f}%"


def currency_of(ticker: str, info: dict | None = None) -> str:
    info = info if info is not None else fetch_info(ticker)
    if info.get("currency"):
        return info["currency"]
    if ticker.endswith((".NS", ".BO")):
        return "INR"
    return "USD"


def no_data(ticker: str) -> str:
    return (
        f"No data found for '{ticker}'. Check the symbol (Indian stocks need .NS or .BO, "
        f"e.g. RELIANCE.NS) or use search_ticker to look it up."
    )


def safe_tool(func):
    """Turn network/parsing errors into a message the LLM can relay, instead of a crash."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # yfinance raises many different error types
            return f"Could not fetch data right now ({type(exc).__name__}: {exc}). Try again shortly."

    return wrapper


def rsi(close: pd.Series, window: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    value = (100 - 100 / (1 + rs)).iloc[-1]
    return 100.0 if pd.isna(value) else float(value)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
@safe_tool
def search_ticker(query: str) -> str:
    """Finds stock ticker symbols for a company name, e.g. 'Tata Motors' or 'Nvidia'."""
    quotes = yf.Search(query, max_results=6).quotes
    rows = [
        f"{q.get('symbol')} - {q.get('shortname') or q.get('longname', '')} ({q.get('exchDisp', q.get('exchange', ''))}, {q.get('quoteType', '')})"
        for q in quotes
        if q.get("symbol")
    ]
    return "Matches:\n" + "\n".join(rows) if rows else f"No tickers found for '{query}'."


@tool
@safe_tool
def check_stock_price_and_trend(ticker: str) -> str:
    """Gets the latest price, the change on the last trading day and the 5-day trend for a ticker."""
    ticker = normalize_ticker(ticker)
    hist = fetch_history(ticker, "1mo")
    if hist.empty:
        return no_data(ticker)

    close = hist["Close"]
    latest = close.iloc[-1]
    day_change = (latest / close.iloc[-2] - 1) * 100 if len(close) > 1 else 0.0
    week_base = close.iloc[-6] if len(close) >= 6 else close.iloc[0]  # 5 trading days back
    week_change = (latest / week_base - 1) * 100
    as_of = close.index[-1].strftime("%Y-%m-%d")
    cur = currency_of(ticker)
    return (
        f"{ticker}: last close {latest:.2f} {cur} (as of {as_of}). "
        f"1-day change: {day_change:+.2f}%. 5-day trend: {week_change:+.2f}%."
    )


@tool
@safe_tool
def get_company_valuation_metrics(ticker: str) -> str:
    """Gets valuation metrics (P/E, forward P/E, PEG, P/B, market cap, EPS, dividend yield,
    52-week range, analyst target) to judge whether a stock looks expensive or cheap."""
    ticker = normalize_ticker(ticker)
    info = fetch_info(ticker)
    if not info or not (info.get("marketCap") or info.get("trailingPE") or info.get("currentPrice")):
        return no_data(ticker)
    cur = currency_of(ticker, info)
    return "\n".join(
        [
            f"{ticker} ({info.get('longName', 'N/A')}), sector: {info.get('sector', 'N/A')}, currency: {cur}",
            f"Price: {fmt_num(info.get('currentPrice'))}",
            f"Market cap: {fmt_big(info.get('marketCap'))}",
            f"Trailing P/E: {fmt_num(info.get('trailingPE'))}, Forward P/E: {fmt_num(info.get('forwardPE'))}",
            f"PEG ratio: {fmt_num(info.get('trailingPegRatio') or info.get('pegRatio'))}, Price/Book: {fmt_num(info.get('priceToBook'))}",
            f"EPS (TTM): {fmt_num(info.get('trailingEps'))}, Dividend yield: {fmt_num(info.get('dividendYield'), suffix='%')}",
            f"52-week range: {fmt_num(info.get('fiftyTwoWeekLow'))} - {fmt_num(info.get('fiftyTwoWeekHigh'))}",
            f"Analyst mean target: {fmt_num(info.get('targetMeanPrice'))} ({info.get('recommendationKey', 'n/a')})",
        ]
    )


@tool
@safe_tool
def get_price_history(ticker: str, period: str = "6mo") -> str:
    """Summarises performance over a period: return, high/low, volatility and max drawdown.
    period is one of 1mo, 3mo, 6mo, 1y, 2y, 5y, ytd, max."""
    ticker = normalize_ticker(ticker)
    period = period if period in VALID_PERIODS else "6mo"
    hist = fetch_history(ticker, period)
    if hist.empty:
        return no_data(ticker)

    close = hist["Close"]
    total = (close.iloc[-1] / close.iloc[0] - 1) * 100
    vol = close.pct_change().std() * (252**0.5) * 100
    drawdown = ((close / close.cummax()) - 1).min() * 100
    cur = currency_of(ticker)
    return (
        f"{ticker} over {period} ({close.index[0]:%Y-%m-%d} to {close.index[-1]:%Y-%m-%d}), {cur}: "
        f"start {close.iloc[0]:.2f}, end {close.iloc[-1]:.2f}, return {total:+.2f}%. "
        f"High {close.max():.2f} on {close.idxmax():%Y-%m-%d}, low {close.min():.2f} on {close.idxmin():%Y-%m-%d}. "
        f"Annualised volatility {vol:.1f}%, max drawdown {drawdown:.1f}%."
    )


@tool
@safe_tool
def get_technical_indicators(ticker: str) -> str:
    """Computes technical indicators: 20/50/200-day moving averages, RSI(14) and MACD."""
    ticker = normalize_ticker(ticker)
    hist = fetch_history(ticker, "1y")
    if len(hist) < 30:
        return no_data(ticker)

    close = hist["Close"]
    price = close.iloc[-1]
    smas = {w: close.rolling(w).mean().iloc[-1] for w in (20, 50, 200) if len(close) >= w}
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd_line.ewm(span=9, adjust=False).mean()
    rsi_value = rsi(close)
    rsi_note = "overbought (>70)" if rsi_value > 70 else "oversold (<30)" if rsi_value < 30 else "neutral"

    lines = [f"{ticker} technicals (last close {price:.2f}):"]
    for w, v in smas.items():
        lines.append(f"SMA{w}: {v:.2f} (price is {'above' if price > v else 'below'})")
    lines.append(f"RSI(14): {rsi_value:.1f} - {rsi_note}")
    lines.append(
        f"MACD: {macd_line.iloc[-1]:.2f} vs signal {signal.iloc[-1]:.2f} "
        f"({'bullish' if macd_line.iloc[-1] > signal.iloc[-1] else 'bearish'} crossover state)"
    )
    return "\n".join(lines)


@tool
@safe_tool
def get_financial_health(ticker: str) -> str:
    """Gets fundamentals: revenue and earnings growth, margins, ROE, debt/equity,
    current ratio and free cash flow."""
    ticker = normalize_ticker(ticker)
    info = fetch_info(ticker)
    if not info or not info.get("totalRevenue"):
        return no_data(ticker)
    return "\n".join(
        [
            f"{ticker} fundamentals ({currency_of(ticker, info)}):",
            f"Revenue (TTM): {fmt_big(info.get('totalRevenue'))}, growth YoY: {fmt_pct(info.get('revenueGrowth'))}",
            f"Earnings growth YoY: {fmt_pct(info.get('earningsGrowth'))}",
            f"Gross margin: {fmt_pct(info.get('grossMargins'))}, Operating margin: {fmt_pct(info.get('operatingMargins'))}, Net margin: {fmt_pct(info.get('profitMargins'))}",
            f"Return on equity: {fmt_pct(info.get('returnOnEquity'))}",
            f"Debt/Equity: {fmt_num(info.get('debtToEquity'), suffix='%')}, Current ratio: {fmt_num(info.get('currentRatio'))}",
            f"Free cash flow: {fmt_big(info.get('freeCashflow'))}, Total cash: {fmt_big(info.get('totalCash'))}, Total debt: {fmt_big(info.get('totalDebt'))}",
        ]
    )


@tool
@safe_tool
def compare_stocks(tickers: list[str]) -> str:
    """Compares 2-5 tickers side by side: price, 1-year return, P/E, forward P/E and market cap."""
    tickers = [normalize_ticker(t) for t in tickers][:5]
    rows = ["| Ticker | Price | 1Y return | P/E | Fwd P/E | Market cap |", "|---|---|---|---|---|---|"]
    for t in tickers:
        hist = fetch_history(t, "1y")
        info = fetch_info(t)
        if hist.empty:
            rows.append(f"| {t} | no data | | | | |")
            continue
        close = hist["Close"]
        ret = (close.iloc[-1] / close.iloc[0] - 1) * 100
        rows.append(
            f"| {t} | {close.iloc[-1]:.2f} {currency_of(t, info)} | {ret:+.1f}% | "
            f"{fmt_num(info.get('trailingPE'))} | {fmt_num(info.get('forwardPE'))} | {fmt_big(info.get('marketCap'))} |"
        )
    return "\n".join(rows)


@tool
@safe_tool
def get_stock_news(ticker: str) -> str:
    """Gets the 5 most recent news headlines for a ticker."""
    ticker = normalize_ticker(ticker)
    items = yf.Ticker(ticker).news or []
    lines = []
    for item in items[:5]:
        content = item.get("content", item)  # newer yfinance nests fields under 'content'
        title = content.get("title")
        provider = content.get("provider", {})
        source = provider.get("displayName") if isinstance(provider, dict) else content.get("publisher")
        date = (content.get("pubDate") or "")[:10]
        if title:
            lines.append(f"- {title} ({source or 'unknown source'}{', ' + date if date else ''})")
    return f"Recent news for {ticker}:\n" + "\n".join(lines) if lines else f"No recent news found for {ticker}."


tools = [
    search_ticker,
    check_stock_price_and_trend,
    get_company_valuation_metrics,
    get_price_history,
    get_technical_indicators,
    get_financial_health,
    compare_stocks,
    get_stock_news,
]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
@wrap_model_call
def trim_history(request: ModelRequest, handler):
    """Send only the most recent messages to the LLM so long chats stay within Groq's
    context and rate limits. The full history is still saved in SQLite."""
    recent = trim_messages(
        request.messages,
        max_tokens=MAX_HISTORY_MESSAGES,
        token_counter=len,  # counts messages, not tokens
        strategy="last",
        start_on="human",
        allow_partial=False,
    )
    return handler(request.override(messages=recent))


def build_agent(model=None, db_path: str = DB_PATH):
    if model is None:
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set. Add it to .env or Streamlit secrets.")
        model = ChatGroq(model=MODEL_NAME, temperature=0.2, max_retries=2)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            trim_history,
            ModelCallLimitMiddleware(run_limit=8, exit_behavior="end"),  # stops runaway tool loops
        ],
        checkpointer=checkpointer,
    )
    return agent, checkpointer


finance_agent, checkpointer = build_agent() if os.getenv("GROQ_API_KEY") else (None, None)
