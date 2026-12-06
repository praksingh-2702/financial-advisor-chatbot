"""Streamlit front end for the Financial Advisor Chatbot."""

import os
import sqlite3
import uuid

import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Financial AI Chat", page_icon="💬", layout="centered")

# Streamlit Community Cloud keeps keys in st.secrets; locally they come from .env.
if not os.getenv("GROQ_API_KEY"):
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass

import financial_advisor_backend as backend  # noqa: E402  (needs the key set first)

if backend.finance_agent is None:
    st.error(
        "GROQ_API_KEY is missing. Put it in a `.env` file locally, or in the app's "
        "Secrets on Streamlit Community Cloud, then reload."
    )
    st.stop()

agent = backend.finance_agent
WELCOME = "Hi! Ask me about any stock — price trends, valuation, fundamentals, technicals, news, or a comparison."
STARTERS = [
    "Analyze AAPL",
    "Compare MSFT, GOOGL and META",
    "Is TSLA overvalued?",
    "How has RELIANCE.NS done over 6 months?",
]


# =========================================================================
# Per-visitor identity
# =========================================================================
# Every visitor gets an id in the URL (?u=...). Chats are stored under that id, so on a
# public deployment people only see their own history. Bookmark the URL to come back to it.
if "u" not in st.query_params:
    st.query_params["u"] = uuid.uuid4().hex[:12]
USER_ID = st.query_params["u"]


def new_thread_id() -> str:
    return f"{USER_ID}-{uuid.uuid4().hex[:8]}"


# =========================================================================
# Database / history helpers
# =========================================================================
def get_saved_threads() -> list[str]:
    """This visitor's thread ids, oldest first."""
    try:
        with sqlite3.connect(backend.DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT thread_id FROM checkpoints
                WHERE thread_id LIKE ?
                GROUP BY thread_id
                ORDER BY MIN(checkpoint_id) ASC
                """,
                (f"{USER_ID}-%",),
            ).fetchall()
        return [r[0] for r in rows if r[0]]
    except sqlite3.Error:
        return []  # table doesn't exist until the first message is sent


def tickers_from_tool_calls(ai_messages) -> list[str]:
    """Tickers the agent looked up in a turn, so we can chart them."""
    found: list[str] = []
    for msg in ai_messages:
        for call in getattr(msg, "tool_calls", None) or []:
            if call["name"] not in backend.CHARTABLE_TOOLS:
                continue
            args = call.get("args", {})
            for t in args.get("tickers") or [args.get("ticker")]:
                if t:
                    t = backend.normalize_ticker(t)
                    if t not in found:
                        found.append(t)
    return found[:5]


def load_history(thread_id: str) -> list[dict]:
    """Rebuild the UI message list from LangGraph's saved state."""
    state = agent.get_state({"configurable": {"thread_id": thread_id}})
    history, turn_ai = [], []
    for msg in state.values.get("messages", []):
        if msg.type == "human":
            history.append({"role": "user", "content": msg.content})
            turn_ai = []
        elif msg.type == "ai":
            turn_ai.append(msg)
            if msg.content and not msg.tool_calls:
                history.append(
                    {"role": "assistant", "content": msg.content, "tickers": tickers_from_tool_calls(turn_ai)}
                )
    return history


def title_for(thread_id: str) -> str:
    chat = st.session_state.all_chats.get(thread_id) or []
    first = next((m["content"] for m in chat if m["role"] == "user"), None)
    if first is None:
        return "New chat"
    return first if len(first) <= 32 else first[:30] + "…"


@st.cache_data(ttl=600, show_spinner=False)
def price_frame(tickers: tuple[str, ...], period: str = "6mo") -> pd.DataFrame:
    data = {}
    for t in tickers:
        try:
            close = yf.Ticker(t).history(period=period)["Close"]
        except Exception:
            continue
        if not close.empty:
            close.index = close.index.tz_localize(None)
            data[t] = close
    frame = pd.DataFrame(data)
    if len(frame.columns) > 1:  # different price levels: rebase to 100 so lines are comparable
        frame = frame / frame.bfill().iloc[0] * 100
    return frame


def render_chart(tickers: list[str]) -> None:
    if not tickers:
        return
    frame = price_frame(tuple(tickers))
    if frame.empty:
        return
    label = "6-month price" if len(frame.columns) == 1 else "6-month performance (rebased to 100)"
    st.caption(label)
    st.line_chart(frame, height=220)


# =========================================================================
# Session state
# =========================================================================
if "all_chats" not in st.session_state:
    st.session_state.all_chats = {}
    st.session_state.chat_sessions = get_saved_threads()
    for tid in st.session_state.chat_sessions:
        try:
            st.session_state.all_chats[tid] = load_history(tid)
        except Exception:
            st.session_state.all_chats[tid] = []

if "thread_id" not in st.session_state:
    if st.session_state.chat_sessions:
        st.session_state.thread_id = st.session_state.chat_sessions[-1]
    else:
        tid = new_thread_id()
        st.session_state.chat_sessions.append(tid)
        st.session_state.all_chats[tid] = []
        st.session_state.thread_id = tid


def start_new_chat() -> None:
    current = st.session_state.all_chats.get(st.session_state.thread_id)
    if not current:  # already on an empty chat; don't create another
        return
    tid = new_thread_id()
    st.session_state.chat_sessions.append(tid)
    st.session_state.all_chats[tid] = []
    st.session_state.thread_id = tid


def delete_chat(tid: str) -> None:
    try:
        backend.checkpointer.delete_thread(tid)
    except Exception:
        pass
    st.session_state.chat_sessions.remove(tid)
    st.session_state.all_chats.pop(tid, None)
    if st.session_state.thread_id == tid:
        if st.session_state.chat_sessions:
            st.session_state.thread_id = st.session_state.chat_sessions[-1]
        else:
            st.session_state.pop("thread_id")


# =========================================================================
# Sidebar: chat switcher (latest first)
# =========================================================================
with st.sidebar:
    st.header("Conversations")
    st.button("➕ New chat", use_container_width=True, on_click=start_new_chat)
    st.divider()

    for tid in reversed(st.session_state.chat_sessions):
        active = tid == st.session_state.get("thread_id")
        col_open, col_del = st.columns([5, 1])
        if col_open.button(
            title_for(tid), key=f"open_{tid}", use_container_width=True, type="primary" if active else "secondary"
        ):
            st.session_state.thread_id = tid
            st.rerun()
        col_del.button("🗑", key=f"del_{tid}", help="Delete chat", on_click=delete_chat, args=(tid,))

    st.divider()
    st.caption("Bookmark this page's URL to come back to your chats.")

if "thread_id" not in st.session_state:
    st.rerun()

# =========================================================================
# Chat window
# =========================================================================
st.title("💬 Financial Advisor Chatbot")
st.caption("Live market data from Yahoo Finance · US and Indian (.NS / .BO) stocks")

thread_id = st.session_state.thread_id
history = st.session_state.all_chats.setdefault(thread_id, [])

with st.chat_message("assistant"):
    st.markdown(WELCOME)

for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_chart(msg.get("tickers", []))

prompt = st.chat_input("Ask about a stock, e.g. 'Analyze NVDA'")
if not history:
    cols = st.columns(2)
    for i, starter in enumerate(STARTERS):
        if cols[i % 2].button(starter, key=f"starter_{i}", use_container_width=True):
            prompt = starter

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    history.append({"role": "user", "content": prompt})
    config = {"configurable": {"thread_id": thread_id}}

    with st.chat_message("assistant"):
        used_tools: list[str] = []
        status = st.status("Thinking…", expanded=False)

        def token_stream():
            for chunk, meta in agent.stream({"messages": [("user", prompt)]}, config=config, stream_mode="messages"):
                node = meta.get("langgraph_node")
                if node == "tools" and getattr(chunk, "name", None) and chunk.name not in used_tools:
                    used_tools.append(chunk.name)
                    status.update(label=f"Fetched data: {', '.join(used_tools)}")
                elif node == "model" and isinstance(chunk.content, str) and chunk.content:
                    yield chunk.content

        try:
            answer = st.write_stream(token_stream())
            status.update(
                label=f"Data used: {', '.join(used_tools)}" if used_tools else "Answered without tools",
                state="complete",
            )
            # Find the tickers looked up in this turn (messages after the last human message).
            messages = agent.get_state(config).values.get("messages", [])
            last_human = max(i for i, m in enumerate(messages) if m.type == "human")
            tickers = tickers_from_tool_calls(m for m in messages[last_human:] if m.type == "ai")
            render_chart(tickers)
            history.append({"role": "assistant", "content": answer or "_(no answer)_", "tickers": tickers})
            st.rerun()  # refresh the sidebar so the new chat gets its title
        except Exception as exc:
            status.update(label="Failed", state="error")
            st.error(f"Sorry, something went wrong: {exc}")

st.caption("For information and education only — not financial advice.")
