"""Shared fixtures: fake market data so tests never hit Yahoo Finance or Groq."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.pop("GROQ_API_KEY", None)  # make sure the real Groq model is never built in tests

import financial_advisor_backend as backend  # noqa: E402

FAKE_INFO = {
    "AAPL": {
        "longName": "Apple Inc.",
        "sector": "Technology",
        "currency": "USD",
        "currentPrice": 150.0,
        "marketCap": 4_624_460_808_192,
        "trailingPE": 38.07,
        "forwardPE": 32.77,
        "trailingEps": 7.9,
        "dividendYield": 0.4,
        "fiftyTwoWeekLow": 120.0,
        "fiftyTwoWeekHigh": 160.0,
        "totalRevenue": 400_000_000_000,
        "revenueGrowth": 0.08,
        "profitMargins": 0.25,
    },
    "RELIANCE.NS": {"currency": "INR", "marketCap": 19_000_000_000_000, "trailingPE": 25.0},
}


def make_history(n: int = 260, start: float = 100.0, step: float = 0.2) -> pd.DataFrame:
    idx = pd.bdate_range(end="2026-12-04", periods=n, tz="America/New_York")
    close = start + step * np.arange(n) + np.sin(np.arange(n) / 5)  # gentle uptrend with wiggles
    return pd.DataFrame({"Close": close}, index=idx)


@pytest.fixture(autouse=True)
def fake_market(monkeypatch):
    def fake_history(ticker, period="1y"):
        if ticker == "NOPE":
            return pd.DataFrame()
        sizes = {"1mo": 21, "6mo": 126, "1y": 252}
        return make_history(sizes.get(period, 252))

    monkeypatch.setattr(backend, "fetch_history", fake_history)
    monkeypatch.setattr(backend, "fetch_info", lambda t: FAKE_INFO.get(t, {}))


class ScriptedChatModel(BaseChatModel):
    """Replays a fixed list of AIMessages, one per model call (for agent tests)."""

    responses: list
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def scripted_model(*responses: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(responses=list(responses))
