"""
Thin Streamlit UI client for AgentFlow-LangGraph (Editorial 3-Pane Workspace).
All AI/ML logic (LangGraph, FAISS+BM25+FlashRank, JWT auth, SQLite memory)
lives strictly inside the decoupled FastAPI backend (`app/api.py`).
"""

import html
import os
import re
import uuid

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

STARTERS = [
    ("RAG • Attendance", "What is the minimum attendance requirement for undergraduate students?"),
    ("RAG • DASA Fees", "Show the B.Tech fee structure for DASA and ICCR students."),
    ("Web Search • Live", "What is the latest Nifty 50 price today?"),
    ("Memory • Direct", "Hi, my name is Rohit and I am preparing for AI/ML Engineer interviews."),
]

st.set_page_config(
    page_title="AgentFlow — Hybrid RAG Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --rail-bg: #151413; --rail-surface: #1f1e1c; --rail-border: #2c2a27;
  --rail-text: #f3f1ec; --rail-muted: #9e998f;
  --canvas-bg: #f5f2eb; --panel-bg: #eeeae0; --card-bg: #ffffff;
  --border-warm: #e2dcd0; --border-strong: #cfc7b8;
  --ink: #1b1a18; --ink-sec: #5c5851; --ink-muted: #8a847a;
  --accent: #d9481f; --accent-hover: #bf3b16; --accent-soft: #fdf0eb; --accent-border: #f3c4b5;
}

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
  background-color: var(--canvas-bg) !important;
  color: var(--ink) !important;
}

/* Top Streamlit header bar: match warm canvas & ensure icons stay dark and visible */
[data-testid="stHeader"] {
  background: rgba(245, 242, 235, 0.92) !important;
  backdrop-filter: blur(8px);
  border-bottom: 1px solid rgba(226, 220, 208, 0.65);
}
[data-testid="stHeader"] button,
[data-testid="stHeader"] a,
[data-testid="stToolbar"] button,
[data-testid="stToolbar"] a,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {
  color: var(--ink) !important;
}
[data-testid="stHeader"] svg,
[data-testid="stToolbar"] svg {
  fill: var(--ink) !important;
  color: var(--ink) !important;
}
[data-testid="stDecoration"] { background: var(--accent) !important; height: 2px !important; }

/* Generous top & bottom padding so nothing clips under top header or bottom chat input */
.block-container {
  padding-top: 4.1rem !important;
  padding-bottom: 7rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
  max-width: 1360px !important;
}

[data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label,
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
[data-testid="stMain"] h4, [data-testid="stMain"] span { color: var(--ink); }
[data-testid="stMain"] code {
  font-family: 'IBM Plex Mono', ui-monospace, monospace !important; font-size: 0.82em !important;
  background: #f0ece3 !important; color: #9a3412 !important;
  border: 1px solid var(--border-warm); border-radius: 5px; padding: 1px 5px;
}
[data-testid="stMain"] a { color: var(--accent) !important; }

/* Left Dark Rail */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
  background-color: var(--rail-bg) !important; border-right: 1px solid var(--rail-border) !important;
}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] span,
[data-testid="stSidebar"] li { color: var(--rail-text) !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] small { color: var(--rail-muted) !important; }
[data-testid="stSidebar"] code {
  font-family: 'IBM Plex Mono', monospace !important; background: #252320 !important;
  color: #f6b29a !important; border: 1px solid #35322d; border-radius: 5px; padding: 1px 5px;
}
[data-testid="stSidebar"] hr { border-color: var(--rail-border) !important; margin: 0.75rem 0 !important; }

.af-rail-brand { display: flex; align-items: center; gap: 10px; padding: 0.1rem 0 0.65rem 0; }
.af-rail-mark {
  width: 32px; height: 32px; border-radius: 8px; background: var(--accent); color: #fff !important;
  display: flex; align-items: center; justify-content: center; font-size: 1rem; font-weight: 800; flex-shrink: 0;
}
.af-rail-title { font-size: 1.05rem; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase; color: #fff !important; line-height: 1.1; }
.af-rail-sub { font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; color: var(--rail-muted) !important; letter-spacing: 0.04em; margin-top: 2px; }
.af-rail-label {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.67rem; font-weight: 600;
  letter-spacing: 0.08em; text-transform: uppercase; color: var(--rail-muted) !important; margin: 0.7rem 0 0.35rem 0;
}
.af-rail-card { background: var(--rail-surface); border: 1px solid var(--rail-border); border-radius: 10px; padding: 0.65rem 0.8rem; margin-bottom: 0.55rem; }
.af-rail-status-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 0.77rem; font-weight: 600; }
.af-status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
.af-dot-live { background: #22c55e; box-shadow: 0 0 8px rgba(34, 197, 94, 0.7); }
.af-dot-down { background: #ef4444; box-shadow: 0 0 8px rgba(239, 68, 68, 0.7); }
.af-meter-track { width: 100%; height: 4px; background: #2c2a27; border-radius: 999px; margin-top: 7px; overflow: hidden; }
.af-meter-fill { height: 100%; background: var(--accent); border-radius: 999px; }

[data-testid="stSidebar"] [data-testid="stForm"] { background: var(--rail-surface) !important; border: 1px solid var(--rail-border) !important; border-radius: 10px !important; padding: 0.85rem !important; }
[data-testid="stSidebar"] .stTextInput input { background: #100f0e !important; color: var(--rail-text) !important; border: 1px solid #33302c !important; border-radius: 8px !important; }
[data-testid="stSidebar"] .stTextInput input::placeholder { color: #6b665e !important; }
[data-testid="stSidebar"] .stTextInput input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: var(--rail-surface) !important; color: var(--rail-text) !important; border: 1px solid var(--rail-border) !important; border-radius: 8px !important; }
[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: var(--rail-muted) !important; }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button,
[data-testid="stSidebar"] button[kind="primary"] {
  background: var(--accent) !important; color: #fff !important; border: 1px solid var(--accent) !important;
  border-radius: 9px !important; font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover,
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:hover,
[data-testid="stSidebar"] button[kind="primary"]:hover { background: var(--accent-hover) !important; border-color: var(--accent-hover) !important; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]) {
  background: var(--rail-surface) !important; color: var(--rail-text) !important;
  border: 1px solid var(--rail-border) !important; border-radius: 9px !important; font-weight: 500 !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]):hover { border-color: #4b4640 !important; background: #272522 !important; }

div[data-baseweb="popover"], div[data-baseweb="popover"] ul, div[data-baseweb="menu"] { background: #fff !important; border: 1px solid var(--border-warm) !important; }
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li span { color: var(--ink) !important; }
div[data-baseweb="popover"] li:hover { background: var(--accent-soft) !important; }

/* Center Workspace */
.af-topbar {
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  background: var(--card-bg); border: 1px solid var(--border-warm); border-radius: 12px;
  padding: 0.72rem 1.05rem; margin-bottom: 0.95rem;
}
.af-topbar-left { display: flex; align-items: center; gap: 10px; }
.af-topbar-icon {
  width: 28px; height: 28px; border-radius: 7px; background: var(--accent-soft);
  border: 1px solid var(--accent-border); color: var(--accent) !important;
  display: flex; align-items: center; justify-content: center; font-size: 0.85rem; font-weight: 700;
}
.af-topbar-title { font-size: 1.02rem; font-weight: 700; color: var(--ink) !important; }
.af-topbar-pills { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.af-chip {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.71rem; font-weight: 500;
  color: var(--ink-sec) !important; background: var(--canvas-bg);
  border: 1px solid var(--border-warm); padding: 3px 9px; border-radius: 999px;
}
.af-chip-accent { color: var(--accent) !important; background: var(--accent-soft); border-color: var(--accent-border); font-weight: 600; }

.af-welcome { background: var(--card-bg); border: 1px solid var(--border-warm); border-radius: 14px; padding: 1.2rem 1.35rem; margin-bottom: 0.85rem; }
.af-welcome-kicker { font-family: 'IBM Plex Mono', monospace; font-size: 0.71rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent) !important; margin-bottom: 0.3rem; }
.af-welcome-heading { font-size: 1.28rem; font-weight: 750; color: var(--ink) !important; letter-spacing: -0.02em; margin-bottom: 0.3rem; }
.af-welcome-copy { font-size: 0.87rem; color: var(--ink-sec) !important; line-height: 1.5; }

/* Starter Cards: uniform height, true left alignment, full text wrap (no ellipsis truncation) */
div[class*="st-key-starter_"] .stButton button {
  display: flex !important;
  align-items: flex-start !important;
  justify-content: flex-start !important;
  text-align: left !important;
  background: var(--card-bg) !important;
  color: var(--ink) !important;
  border: 1px solid var(--border-warm) !important;
  border-radius: 12px !important;
  padding: 0.85rem 1rem !important;
  min-height: 86px !important;
  height: auto !important;
  margin-bottom: 0.35rem;
  white-space: normal !important;
  transition: all 0.16s ease !important;
}
div[class*="st-key-starter_"] .stButton button > div,
div[class*="st-key-starter_"] .stButton button [data-testid="stMarkdownContainer"] {
  width: 100% !important;
  text-align: left !important;
}
div[class*="st-key-starter_"] .stButton button:hover {
  border-color: var(--accent) !important; background: #fffdfb !important;
  box-shadow: 0 6px 16px rgba(217, 72, 31, 0.09); transform: translateY(-1px);
}
div[class*="st-key-starter_"] .stButton button p {
  text-align: left !important;
  color: var(--ink) !important;
  font-size: 0.84rem !important;
  line-height: 1.42 !important;
  white-space: normal !important;
  overflow: visible !important;
  text-overflow: clip !important;
  margin: 0 !important;
}
div[class*="st-key-starter_"] .stButton button strong {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.71rem !important;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--accent) !important;
  display: inline-block;
  margin-bottom: 4px;
}

.af-user-row { display: flex; justify-content: flex-end; margin: 0.55rem 0 0.85rem 0; }
.af-user-bubble {
  max-width: 80%; background: var(--accent); color: #fff !important;
  padding: 0.78rem 1.05rem; border-radius: 14px 14px 4px 14px;
  font-size: 0.91rem; line-height: 1.5; font-weight: 500;
  box-shadow: 0 4px 14px rgba(217, 72, 31, 0.18); word-wrap: break-word;
}

[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--card-bg) !important; border: 1px solid var(--border-warm) !important;
  border-radius: 14px !important; padding: 0.25rem 0.35rem !important;
  margin-bottom: 0.85rem !important; box-shadow: 0 2px 8px rgba(27, 26, 24, 0.035);
}

.af-trace-bar { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; padding-bottom: 0.6rem; margin-bottom: 0.65rem; border-bottom: 1px solid #efebe2; }
.af-pill { font-family: 'IBM Plex Mono', monospace; font-size: 0.69rem; font-weight: 600; letter-spacing: 0.03em; padding: 2px 8px; border-radius: 6px; }
.af-pill-rag { background: #eaf7ee; color: #15803d !important; border: 1px solid #bbf0cc; }
.af-pill-web { background: #eef4ff; color: #1d4ed8 !important; border: 1px solid #c7d9ff; }
.af-pill-direct { background: #f2f0ea; color: var(--ink-sec) !important; border: 1px solid var(--border-warm); }
.af-pill-fallback { background: #fef7e6; color: #b45309 !important; border: 1px solid #f6dc9c; }
.af-pill-pii { background: var(--accent-soft); color: var(--accent) !important; border: 1px solid var(--accent-border); }
.af-metric { font-family: 'IBM Plex Mono', monospace; font-size: 0.71rem; color: var(--ink-muted) !important; margin-left: auto; }

[data-testid="stMain"] table { width: 100%; border-collapse: collapse; font-size: 0.87rem; margin: 0.65rem 0; }
[data-testid="stMain"] th { background: var(--canvas-bg) !important; color: var(--ink) !important; font-weight: 700; text-align: left; }
[data-testid="stMain"] th, [data-testid="stMain"] td { border: 1px solid var(--border-warm); padding: 7px 10px; color: var(--ink) !important; }
[data-testid="stMain"] [data-testid="stExpander"] { background: #faf8f3 !important; border: 1px solid var(--border-warm) !important; border-radius: 9px !important; margin-top: 0.6rem; }
[data-testid="stMain"] [data-testid="stExpander"] summary { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; font-weight: 600; color: var(--ink-sec) !important; }

/* Right Inspector (compact so it fits comfortably on laptop screens) */
.af-inspector { background: var(--panel-bg); border: 1px solid var(--border-warm); border-radius: 14px; padding: 0.9rem 1rem; margin-bottom: 0.75rem; }
.af-insp-header { display: flex; align-items: center; justify-content: space-between; padding-bottom: 0.55rem; margin-bottom: 0.65rem; border-bottom: 1px solid var(--border-warm); }
.af-insp-title { font-size: 0.88rem; font-weight: 700; color: var(--ink) !important; }
.af-insp-badge { font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; font-weight: 600; color: var(--ink-sec) !important; background: var(--card-bg); border: 1px solid var(--border-warm); padding: 2px 7px; border-radius: 5px; }
.af-kv { margin-bottom: 0.55rem; }
.af-kv-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted) !important; margin-bottom: 1px; }
.af-kv-val { font-size: 0.82rem; font-weight: 600; color: var(--ink) !important; line-height: 1.35; }
.af-kv-mono { font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem; }
.af-insp-divider { border-top: 1px solid var(--border-warm); margin: 0.65rem 0; }
.af-doc-row {
  display: flex; align-items: center; gap: 7px; background: var(--card-bg);
  border: 1px solid var(--border-warm); border-radius: 8px; padding: 5px 8px; margin-bottom: 5px;
  font-size: 0.77rem; font-weight: 500; color: var(--ink) !important; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.af-skill-row { display: flex; align-items: center; gap: 7px; font-size: 0.78rem; color: var(--ink-sec) !important; padding: 2px 0; }
.af-skill-star { color: var(--accent) !important; font-size: 0.8rem; }

[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] { background: var(--card-bg) !important; border: 1px dashed var(--border-strong) !important; border-radius: 10px !important; }
[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] button { background: var(--canvas-bg) !important; color: var(--ink) !important; border: 1px solid var(--border-strong) !important; }
[data-testid="stMain"] [data-testid="stBaseButton-primary"], [data-testid="stMain"] button[kind="primary"] {
  background: var(--accent) !important; color: #fff !important; border: 1px solid var(--accent) !important; border-radius: 9px !important; font-weight: 600 !important;
}
[data-testid="stAlert"] { background: var(--card-bg) !important; border: 1px solid var(--border-warm) !important; border-left: 3px solid var(--accent) !important; border-radius: 10px !important; color: var(--ink) !important; }

/* Bottom Composer: force crisp white input even when Streamlit OS theme is Dark */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
  background: linear-gradient(180deg, rgba(245, 242, 235, 0) 0%, rgba(245, 242, 235, 0.96) 30%, #f5f2eb 100%) !important;
}
[data-testid="stChatInput"] {
  background: var(--card-bg) !important;
  border: 1.5px solid var(--border-strong) !important;
  border-radius: 14px !important;
  box-shadow: 0 8px 24px rgba(27, 26, 24, 0.08) !important;
}
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
  background-color: var(--card-bg) !important;
  background: var(--card-bg) !important;
  border-color: transparent !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 2px rgba(217, 72, 31, 0.14), 0 8px 24px rgba(27, 26, 24, 0.08) !important;
}
[data-testid="stChatInput"] textarea {
  background-color: var(--card-bg) !important;
  color: var(--ink) !important;
  caret-color: var(--accent) !important;
  -webkit-text-fill-color: var(--ink) !important;
}
[data-testid="stChatInput"] textarea::placeholder {
  color: var(--ink-muted) !important;
  -webkit-text-fill-color: var(--ink-muted) !important;
  opacity: 1 !important;
}
[data-testid="stChatInput"] button {
  background: var(--accent) !important;
  color: #fff !important;
  border-radius: 9px !important;
}
[data-testid="stChatInput"] button svg {
  fill: #fff !important;
  color: #fff !important;
}
[data-testid="stChatInput"] button:hover { background: var(--accent-hover) !important; }
</style>
"""


def _new_thread_id() -> str:
    return f"session-{uuid.uuid4().hex[:6]}"


def _headers() -> dict[str, str]:
    token = st.session_state.get("jwt_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _safe_markdown(text: str) -> str:
    """Escape bare '$' signs so currency figures like 'US$ 8,000' don't trigger LaTeX math."""
    return re.sub(r"(?<!\\)\$", lambda _: r"\$", text or "")


def _error_detail(res: requests.Response, fallback: str = "Request failed.") -> str:
    try:
        detail = res.json().get("detail", res.text or fallback)
        return str(detail)
    except ValueError:
        return res.text[:240] or fallback


def _init_state() -> None:
    defaults = {
        "jwt_token": None,
        "username": None,
        "role": None,
        "thread_id": _new_thread_id(),
        "messages": [],
        "pending_prompt": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _logout() -> None:
    st.session_state.jwt_token = None
    st.session_state.username = None
    st.session_state.role = None
    st.session_state.thread_id = _new_thread_id()
    st.session_state.messages = []


def _load_thread_history(tid: str) -> None:
    st.session_state.thread_id = tid
    try:
        res = requests.get(f"{API_BASE}/history/{tid}", headers=_headers(), timeout=15)
        if res.status_code == 401:
            _logout()
            return
        st.session_state.messages = res.json().get("messages", []) if res.ok else []
    except requests.RequestException:
        st.session_state.messages = []


def _fetch_health() -> dict | None:
    try:
        res = requests.get(f"{API_BASE}/health", timeout=8)
        return res.json() if res.ok else None
    except requests.RequestException:
        return None


def _fetch_documents() -> list[str]:
    try:
        res = requests.get(f"{API_BASE}/documents", timeout=8)
        return res.json().get("documents", []) if res.ok else []
    except requests.RequestException:
        return []


def _render_user_bubble(content: str) -> None:
    safe_text = html.escape(content or "").replace("\n", "<br>")
    st.markdown(
        f'<div class="af-user-row"><div class="af-user-bubble">{safe_text}</div></div>',
        unsafe_allow_html=True,
    )


def _render_assistant_card(content: str, meta: dict | None = None) -> None:
    with st.container(border=True):
        if meta:
            route_raw = (meta.get("route_taken") or "direct").lower()
            route_label = html.escape(route_raw.replace("_", " ").upper())
            pill_cls = "af-pill-rag" if route_raw == "rag" else ("af-pill-web" if route_raw == "web_search" else "af-pill-direct")
            badges = [f'<span class="af-pill {pill_cls}">ROUTE: {route_label}</span>']

            if meta.get("fallback_used"):
                badges.append('<span class="af-pill af-pill-fallback">RAG → WEB FALLBACK</span>')
            if meta.get("pii_redacted"):
                pii_list = html.escape(", ".join(meta["pii_redacted"]))
                badges.append(f'<span class="af-pill af-pill-pii">PII MASKED: {pii_list}</span>')

            metrics = []
            if meta.get("retrieval_ms") is not None:
                metrics.append(f"Retrieval {meta['retrieval_ms']} ms")
            if meta.get("latency_ms") is not None:
                metrics.append(f"Total {meta['latency_ms'] / 1000:.2f} s")
            if metrics:
                badges.append(f'<span class="af-metric">{" · ".join(metrics)}</span>')

            st.markdown(f'<div class="af-trace-bar">{"".join(badges)}</div>', unsafe_allow_html=True)

        st.markdown(_safe_markdown(content))

        if meta:
            citations = meta.get("citations") or []
            reason = meta.get("route_reason") or ""
            if citations or reason:
                with st.expander(f"Agent Trace & Citations ({len(citations)})"):
                    if reason:
                        st.markdown(f"**Router decision:** {_safe_markdown(reason)}")
                    if meta.get("provider_used"):
                        st.markdown(f"**LLM Provider:** `{meta['provider_used']}`")
                    if citations:
                        st.markdown("**Retrieved Sources:**")
                        for c in citations:
                            snippet = _safe_markdown(c.get("snippet", ""))
                            st.markdown(f"- **`{c.get('source', 'source')}`** — {snippet}")


def _send_query(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    _render_user_bubble(prompt)

    with st.spinner("Routing query & retrieving grounded context..."):
        try:
            res = requests.post(
                f"{API_BASE}/query",
                headers=_headers(),
                json={"query": prompt, "thread_id": st.session_state.thread_id},
                timeout=90,
            )
        except requests.RequestException as exc:
            err_msg = f"Connection error calling FastAPI (`{API_BASE}`): {exc}"
            st.error(err_msg)
            st.session_state.messages.append({"role": "assistant", "content": err_msg})
            return

    if res.status_code == 401:
        _logout()
        st.warning("Session expired. Please sign in again.")
        st.rerun()

    if not res.ok:
        err_msg = f"Error ({res.status_code}): {_error_detail(res)}"
        st.error(err_msg)
        st.session_state.messages.append({"role": "assistant", "content": err_msg})
        return

    data = res.json()
    st.session_state.messages.append({"role": "assistant", "content": data["answer"], "meta": data})
    st.rerun()


def _latest_meta() -> dict | None:
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "assistant" and msg.get("meta"):
            return msg["meta"]
    return None


def _render_inspector(health: dict | None, docs: list[str]) -> None:
    meta = _latest_meta()
    chunks = health.get("chunks", 0) if health else 0
    status_html = (
        '<span class="af-status-dot af-dot-live"></span>Online'
        if health is not None
        else '<span class="af-status-dot af-dot-down"></span>Waking Up'
    )
    last_route = (meta.get("route_taken") or "—").replace("_", " ").upper() if meta else "Awaiting query"
    last_latency = f"{meta['latency_ms'] / 1000:.2f} s" if meta and meta.get("latency_ms") is not None else "—"
    last_retrieval = f"{meta['retrieval_ms']} ms" if meta and meta.get("retrieval_ms") is not None else "—"
    pii_status = ", ".join(meta["pii_redacted"]) if meta and meta.get("pii_redacted") else "No PII detected"
    turns_count = sum(1 for m in st.session_state.messages if m["role"] == "user")
    safe_tid = html.escape(st.session_state.thread_id)

    doc_rows = (
        "".join(f'<div class="af-doc-row" title="{html.escape(d)}">📄 {html.escape(d)}</div>' for d in docs)
        if docs
        else '<div class="af-kv-val" style="color:var(--ink-muted);">No documents indexed yet.</div>'
    )

    st.markdown(
        f'<div class="af-inspector">'
        f'  <div class="af-insp-header"><span class="af-insp-title">Workspace Details</span><span class="af-insp-badge">{chunks} chunks</span></div>'
        f'  <div class="af-kv"><div class="af-kv-label">Active Thread</div><div class="af-kv-val af-kv-mono">{safe_tid}</div></div>'
        f'  <div class="af-kv"><div class="af-kv-label">Backend Status</div><div class="af-kv-val">{status_html} · {turns_count} turn(s)</div></div>'
        f'  <div class="af-kv"><div class="af-kv-label">Last Route &amp; Timing</div><div class="af-kv-val af-kv-mono">{html.escape(last_route)} · {last_latency}</div>'
        f'    <div class="af-kv-label" style="margin-top:2px;">Retrieval: {last_retrieval}</div></div>'
        f'  <div class="af-kv"><div class="af-kv-label">Guardrails</div><div class="af-kv-val">{html.escape(pii_status)}</div></div>'
        f'  <div class="af-insp-divider"></div>'
        f'  <div class="af-kv-label" style="margin-bottom:5px;">Knowledge Base ({len(docs)})</div>{doc_rows}'
        f'  <div class="af-insp-divider"></div>'
        f'  <div class="af-kv-label" style="margin-bottom:4px;">Pipeline Capabilities</div>'
        f'  <div class="af-skill-row"><span class="af-skill-star">✦</span> FAISS + BM25 (RRF Fusion)</div>'
        f'  <div class="af-skill-row"><span class="af-skill-star">✦</span> Two-Stage FlashRank Re-Rank</div>'
        f'  <div class="af-skill-row"><span class="af-skill-star">✦</span> Live Web Search Fallback</div>'
        f'  <div class="af-skill-row"><span class="af-skill-star">✦</span> Groq → Gemini Failover</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.jwt_token:
        with st.expander("+ Upload PDF to Knowledge Base"):
            uploaded = st.file_uploader("Add a PDF document", type=["pdf"], label_visibility="collapsed")
            if uploaded is not None and st.button("Index Uploaded PDF", type="primary", use_container_width=True):
                with st.spinner("Uploading & updating FAISS + BM25..."):
                    try:
                        u_res = requests.post(
                            f"{API_BASE}/upload",
                            headers=_headers(),
                            files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                            timeout=120,
                        )
                        if u_res.ok:
                            info = u_res.json()
                            st.success(f"Indexed {info['filename']} ({info['total_chunks']} chunks)")
                            st.rerun()
                        else:
                            st.error(_error_detail(u_res, "Upload failed."))
                    except requests.RequestException as exc:
                        st.error(f"Upload failed: {exc}")


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_state()
    health = _fetch_health()
    docs = _fetch_documents()

    with st.sidebar:
        st.markdown(
            '<div class="af-rail-brand">'
            '  <div class="af-rail-mark">✦</div>'
            '  <div><div class="af-rail-title">AgentFlow</div><div class="af-rail-sub">LANGGRAPH · FASTAPI · JWT</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        if not st.session_state.jwt_token:
            st.markdown('<div class="af-rail-label">Authentication</div>', unsafe_allow_html=True)
            mode = st.radio("Action", ["Sign In", "Create Account"], horizontal=True, label_visibility="collapsed")
            with st.form("auth_form"):
                username = st.text_input("Username", value="demo" if mode == "Sign In" else "")
                password = st.text_input("Password", value="agentflow123" if mode == "Sign In" else "", type="password")
                submitted = st.form_submit_button(mode, type="primary", use_container_width=True)
            st.caption("Demo login: `demo` / `agentflow123`")

            if submitted:
                endpoint = "/auth/login" if mode == "Sign In" else "/auth/register"
                try:
                    res = requests.post(
                        f"{API_BASE}{endpoint}",
                        json={"username": username.strip(), "password": password},
                        timeout=15,
                    )
                    if res.ok:
                        data = res.json()
                        st.session_state.jwt_token = data["access_token"]
                        st.session_state.username = data["username"]
                        st.session_state.role = data["role"]
                        st.session_state.thread_id = _new_thread_id()
                        st.session_state.messages = []
                        st.rerun()
                    else:
                        st.error(_error_detail(res, "Authentication failed."))
                except requests.RequestException:
                    st.error("Cannot reach FastAPI backend.")
        else:
            if st.button("+ New Research Thread", type="primary", use_container_width=True):
                st.session_state.thread_id = _new_thread_id()
                st.session_state.messages = []
                st.rerun()

            st.markdown('<div class="af-rail-label">Memory Threads</div>', unsafe_allow_html=True)
            threads: list[str] = []
            try:
                t_res = requests.get(f"{API_BASE}/threads", headers=_headers(), timeout=8)
                if t_res.ok:
                    threads = t_res.json().get("threads", [])
            except requests.RequestException:
                pass

            if st.session_state.thread_id not in threads:
                threads = [st.session_state.thread_id] + threads

            selected = st.selectbox("Active Thread", options=threads, index=threads.index(st.session_state.thread_id), label_visibility="collapsed")
            if selected != st.session_state.thread_id:
                _load_thread_history(selected)
                st.rerun()

            if st.button("Delete Active Thread", use_container_width=True):
                try:
                    requests.delete(f"{API_BASE}/threads/{st.session_state.thread_id}", headers=_headers(), timeout=8)
                except requests.RequestException:
                    pass
                st.session_state.thread_id = _new_thread_id()
                st.session_state.messages = []
                st.rerun()

            st.divider()
            safe_user = html.escape(st.session_state.username or "user")
            safe_role = html.escape((st.session_state.role or "user").upper())
            st.markdown(
                f'<div class="af-rail-card">'
                f'  <div style="font-size:0.86rem;font-weight:700;color:#fff;">{safe_user}</div>'
                f'  <div style="font-family:\'IBM Plex Mono\',monospace;font-size:0.68rem;color:#9e998f;margin-top:2px;">JWT · {safe_role}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if st.button("Sign Out", use_container_width=True):
                _logout()
                st.rerun()

        st.divider()
        chunks = health.get("chunks", 0) if health else 0
        bar_pct = min(100, max(12, int((chunks / 500) * 100))) if health else 0
        if health:
            st.markdown(
                f'<div class="af-rail-card">'
                f'  <div class="af-rail-status-row"><span><span class="af-status-dot af-dot-live"></span>API Online</span>'
                f'    <span style="font-family:\'IBM Plex Mono\',monospace;color:#9e998f;">{chunks} chunks</span></div>'
                f'  <div class="af-meter-track"><div class="af-meter-fill" style="width:{bar_pct}%;"></div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="af-rail-card">'
                '  <div class="af-rail-status-row"><span><span class="af-status-dot af-dot-down"></span>API Waking Up</span></div>'
                '  <div style="font-size:0.74rem;color:#9e998f;margin-top:5px;">Render free tier cold-starts in ~30s.</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    col_chat, col_insp = st.columns([2.55, 1.0], gap="large")

    with col_chat:
        safe_tid = html.escape(st.session_state.thread_id)
        st.markdown(
            f'<div class="af-topbar">'
            f'  <div class="af-topbar-left"><div class="af-topbar-icon">⚡</div><div class="af-topbar-title">AgentFlow Research Workspace</div></div>'
            f'  <div class="af-topbar-pills"><span class="af-chip af-chip-accent">Hybrid RAG</span><span class="af-chip">{safe_tid}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not st.session_state.jwt_token:
            st.markdown(
                '<div class="af-welcome">'
                '  <div class="af-welcome-kicker">JWT-Isolated Session</div>'
                '  <div class="af-welcome-heading">Sign in to start researching your documents.</div>'
                '  <div class="af-welcome-copy">Use the left navigation rail to sign in (demo account: <code>demo</code> / <code>agentflow123</code>) or create an isolated workspace with persistent SQLite memory threads.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            if not st.session_state.messages:
                st.markdown(
                    '<div class="af-welcome">'
                    '  <div class="af-welcome-kicker">Ready · Two-Stage Retrieval + Live Web</div>'
                    '  <div class="af-welcome-heading">What would you like to investigate?</div>'
                    '  <div class="af-welcome-copy">Queries automatically route across your indexed PDFs (FAISS + BM25 + RRF + FlashRank), live web search, or conversational memory—with grounded citations and PII guardrails.</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                s_cols = st.columns(2)
                for idx, (label, q) in enumerate(STARTERS):
                    if s_cols[idx % 2].button(f"**{label}**  \n{q}", key=f"starter_{idx}", use_container_width=True):
                        st.session_state.pending_prompt = q
                        st.rerun()

            for msg in st.session_state.messages:
                if msg["role"] == "user":
                    _render_user_bubble(msg["content"])
                else:
                    _render_assistant_card(msg["content"], msg.get("meta"))

    with col_insp:
        _render_inspector(health, docs)

    if st.session_state.jwt_token:
        prompt = st.chat_input("Ask about UG regulations, fees, live web facts, or test multi-turn memory...")
        if not prompt and st.session_state.pending_prompt:
            prompt = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
        if prompt:
            with col_chat:
                _send_query(prompt)


if __name__ == "__main__":
    main()
