# 💬 AI Financial Advisor Chatbot

An AI stock-analysis assistant built with **LangGraph / LangChain**, **Groq GPT-OSS 120B** and **Streamlit**.
A tool-calling agent decides which market-data tools to run, pulls live data from Yahoo Finance,
and explains the results in plain language. Chats are saved in SQLite, so they survive restarts.

> For information and education only — not financial advice.

---

## Features

- **8 market-data tools** the agent can call:
  | Tool | What it returns |
  |---|---|
  | `search_ticker` | Ticker symbols for a company name ("Tata Motors" → `TATAMOTORS.NS`) |
  | `check_stock_price_and_trend` | Last close, 1-day change, 5-day trend |
  | `get_company_valuation_metrics` | P/E, forward P/E, PEG, P/B, market cap, EPS, dividend yield, 52-week range, analyst target |
  | `get_price_history` | Return, high/low, volatility and max drawdown over 1mo–5y |
  | `get_technical_indicators` | SMA 20/50/200, RSI(14), MACD |
  | `get_financial_health` | Revenue/earnings growth, margins, ROE, debt/equity, free cash flow |
  | `compare_stocks` | Side-by-side table for 2–5 tickers |
  | `get_stock_news` | Latest headlines |
- **US and Indian stocks** (`.NS` / `.BO`), with the right currency
- **Price charts** under each answer for the tickers the agent looked up
- **Streaming answers** with a live "fetching data…" status
- **Persistent multi-chat memory** (LangGraph + SQLite): titled chats, new chat, delete chat
- **Private per-visitor history** on a public deployment (each visitor gets an id in the URL)
- **Guardrails**: system prompt (no made-up numbers, no personal buy/sell calls), history trimming,
  a cap on tool-call loops, caching of Yahoo Finance calls, friendly error messages
- **Tests** with mocked market data and a scripted LLM (no API key or network needed)

---

## Tech stack

| Category | Technologies |
|---|---|
| Language | Python 3.10+ |
| Agent framework | LangChain `create_agent` (LangGraph runtime), middleware |
| LLM | Groq — GPT-OSS 120B |
| Frontend | Streamlit |
| Market data | yfinance (Yahoo Finance), pandas |
| Memory | SQLite via `langgraph-checkpoint-sqlite` |
| Tests | pytest |

---

## Architecture

```text
              User (browser)
                    │
                    ▼
            Streamlit UI (app.py) ──── price charts (yfinance)
                    │
                    ▼
   LangChain agent (financial_advisor_backend.py)
   system prompt · history trimming · call limit
          │                         │
          ▼                         ▼
   8 market-data tools        SQLite checkpointer
          │                  (finance_agent_memory.db)
          ▼
   Yahoo Finance (yfinance, cached 5 min)
```

---

## Project structure

```text
financial-advisor-chatbot/
├── app.py                          # Streamlit frontend
├── financial_advisor_backend.py    # Agent, tools, memory
├── requirements.txt
├── .env.example                    # copy to .env and add your Groq key
├── .streamlit/secrets.toml.example # what to paste into Streamlit Cloud secrets
└── tests/
    ├── conftest.py                 # fake market data + scripted LLM
    └── test_backend.py
```

---

## Run locally

```bash
git clone https://github.com/<your-username>/financial-advisor-chatbot.git
cd financial-advisor-chatbot

python -m venv venv
# Windows:      venv\Scripts\activate
# Linux/macOS:  source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env          # Windows: copy .env.example .env
# then edit .env and set GROQ_API_KEY (free key: https://console.groq.com/keys)

streamlit run app.py
```

Run the tests:

```bash
pip install pytest
pytest -q
```

---

## Deploy (free) on Streamlit Community Cloud

1. Push this folder to a GitHub repository (do **not** commit `.env`; it's in `.gitignore`).
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **Create app** → **Deploy a public app from GitHub**.
3. Pick the repo and branch, set **Main file path** to `app.py`, and choose a custom URL if you like.
4. Open **Advanced settings**, pick Python 3.12, and paste into **Secrets**:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```
5. Click **Deploy**. Your app will be live at `https://<your-subdomain>.streamlit.app`.

Notes: the SQLite file on Streamlit Cloud is reset when the app restarts or redeploys, and free apps
go to sleep after a while without visitors (the first visitor wakes them up).

---

## Example questions

- Analyze AAPL
- Compare MSFT, GOOGL and META
- Is TSLA overvalued?
- How has RELIANCE.NS done over the last year?
- What's the RSI and 50-day average for NVDA?
- Any recent news on INFY.NS?

---

## Screenshots

### Home screen
<img width="959" alt="Home" src="https://github.com/user-attachments/assets/a25e7e0d-010f-4d46-941b-23574d06c5bb" />

### Company valuation
<img width="953" alt="Valuation" src="https://github.com/user-attachments/assets/594580a5-256e-49c4-b49f-2b0246f03f1b" />

### Stock trend analysis
<img width="956" alt="Trend Analysis" src="https://github.com/user-attachments/assets/2171c7aa-d47d-4df1-9953-f73c44594794" />

### Persistent conversation memory
<img width="959" alt="Memory" src="https://github.com/user-attachments/assets/28bbadde-d457-4ae9-b6ef-9e695d7711f8" />

---

## Roadmap

- Portfolio tracker (holdings, P&L, allocation, risk)
- Watchlists with price alerts
- News sentiment scoring
- PDF report export
- Model fallback when Groq rate-limits (e.g. a smaller Llama model)
- User accounts instead of URL-based session ids

---

## Acknowledgements

LangChain · LangGraph · Groq · Streamlit · yfinance
