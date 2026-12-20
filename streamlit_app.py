"""
Thin Streamlit UI client for AgentFlow-LangGraph.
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
    page_title="AgentFlow — Hybrid RAG Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
  --bg-obsidian: #090c12;
  --bg-panel: #0f141e;
  --bg-card: #141b28;
  --bg-card-hover: #1b2436;
  --border-subtle: #253047;
  --crimson: #e23636;
  --crimson-deep: #9f1d1d;
  --gold: #eab308;
  --gold-soft: #facc15;
  --arc: #38bdf8;
  --text-main: #edf2f7;
  --text-muted: #94a3b8;
  --text-dim: #64748b;
}

/* Global obsidian backdrop with subtle crimson + arc-blue ambient glow */
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 420px at 84% -8%, rgba(226, 54, 54, 0.16), transparent 60%),
    radial-gradient(760px 380px at 12% 0%, rgba(56, 189, 248, 0.09), transparent 55%),
    var(--bg-obsidian) !important;
  color: var(--text-main) !important;
}

/* Top bar translucent + crimson-gold-arc hairline accent */
[data-testid="stHeader"] {
  background: rgba(9, 12, 18, 0.72) !important;
  backdrop-filter: blur(8px);
}
[data-testid="stHeader"] button,
[data-testid="stToolbar"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {
  color: var(--text-main) !important;
}
[data-testid="stDecoration"] {
  background: linear-gradient(90deg, #9f1d1d 0%, #e23636 45%, #eab308 75%, #38bdf8 100%) !important;
  height: 3px !important;
}

.block-container {
  padding-top: 2.1rem !important;
  padding-bottom: 3rem !important;
  max-width: 980px;
}

/* Consistent light typography even if Streamlit defaults to Light theme */
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stRadio"] label p,
[data-testid="stSpinner"] div,
[data-testid="stFileUploader"] label p {
  color: var(--text-main);
}
.stApp [data-testid="stCaptionContainer"] p,
.stApp small,
[data-testid="stFileUploaderDropzone"] small {
  color: var(--text-muted) !important;
}
.stApp code {
  background: rgba(56, 189, 248, 0.10) !important;
  color: #7dd3fc !important;
  border: 1px solid rgba(56, 189, 248, 0.24);
  border-radius: 5px;
  padding: 1px 5px;
}
.stApp a {
  color: #f87171 !important;
}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
  background: linear-gradient(180deg, #0d121c 0%, #090c12 100%) !important;
  border-right: 1px solid rgba(226, 54, 54, 0.25) !important;
}
[data-testid="stSidebar"] hr {
  border-color: var(--border-subtle) !important;
}

/* Sidebar Brand Emblem */
.af-brand-wrap {
  display: flex;
  align-items: center;
  gap: 11px;
  margin-bottom: 0.75rem;
}
.af-brand-badge {
  width: 40px;
  height: 40px;
  border-radius: 10px;
  background: linear-gradient(135deg, #e23636 0%, #991b1b 100%);
  border: 1px solid rgba(250, 204, 21, 0.6);
  box-shadow: 0 0 18px rgba(226, 54, 54, 0.36);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.2rem;
  flex-shrink: 0;
}
.af-brand {
  font-size: 1.32rem;
  font-weight: 800;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #ffffff;
  line-height: 1.05;
}
.af-brand-sub {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--gold-soft);
  margin-top: 2px;
}

/* Hero Header Card */
.af-header {
  position: relative;
  padding: 1.2rem 1.35rem 1.1rem 1.35rem;
  margin-bottom: 1.25rem;
  border-radius: 14px;
  background: linear-gradient(135deg, rgba(20, 27, 40, 0.95) 0%, rgba(15, 20, 30, 0.94) 68%, rgba(46, 16, 20, 0.72) 100%);
  border: 1px solid var(--border-subtle);
  border-left: 4px solid var(--crimson);
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.4);
  overflow: hidden;
}
.af-header::after {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  background: linear-gradient(90deg, var(--crimson) 0%, var(--gold) 55%, var(--arc) 100%);
  opacity: 0.92;
}
.af-title-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.af-title {
  font-size: 1.65rem;
  font-weight: 800;
  letter-spacing: -0.015em;
  color: #ffffff !important;
  margin: 0 !important;
  padding: 0 !important;
}
.af-session-pill {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.73rem;
  font-weight: 700;
  color: #7dd3fc;
  background: rgba(56, 189, 248, 0.11);
  border: 1px solid rgba(56, 189, 248, 0.36);
  padding: 3px 10px;
  border-radius: 999px;
}
.af-subtitle {
  margin-top: 0.45rem;
  font-size: 0.83rem;
  color: var(--text-muted);
  line-height: 1.45;
}
.af-subtitle-dot {
  color: var(--gold);
  margin: 0 5px;
}

/* API Status Pill */
.af-status {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 11px;
  border-radius: 9px;
  font-size: 0.8rem;
  font-weight: 700;
}
.af-status-ok {
  background: rgba(16, 185, 129, 0.12);
  color: #6ee7b7;
  border: 1px solid rgba(16, 185, 129, 0.38);
}
.af-status-err {
  background: rgba(226, 54, 54, 0.15);
  color: #fca5a5;
  border: 1px solid rgba(226, 54, 54, 0.45);
}
.af-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.af-dot-ok {
  background: #10b981;
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.9);
}
.af-dot-err {
  background: #ef4444;
  box-shadow: 0 0 8px rgba(239, 68, 68, 0.9);
}

/* Signed-in User Card */
.af-user-card {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--gold);
  border-radius: 9px;
  padding: 8px 10px;
  margin-bottom: 6px;
}
.af-user-name {
  font-weight: 700;
  font-size: 0.9rem;
  color: #ffffff;
}
.af-user-role {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.7rem;
  color: var(--gold-soft);
  margin-top: 2px;
}

/* Indexed PDF Rows */
.af-doc-item {
  font-size: 0.79rem;
  color: #e2e8f0;
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--crimson);
  border-radius: 7px;
  padding: 6px 9px;
  margin-bottom: 6px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Trace & Routing Badges */
.af-trace-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 0.6rem;
}
.af-pill {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  padding: 3px 9px;
  border-radius: 999px;
}
.af-pill-rag {
  background: rgba(16, 185, 129, 0.14);
  color: #6ee7b7;
  border: 1px solid rgba(16, 185, 129, 0.42);
}
.af-pill-web {
  background: rgba(56, 189, 248, 0.14);
  color: #7dd3fc;
  border: 1px solid rgba(56, 189, 248, 0.42);
}
.af-pill-direct {
  background: rgba(148, 163, 184, 0.14);
  color: #cbd5e1;
  border: 1px solid rgba(148, 163, 184, 0.35);
}
.af-pill-fallback {
  background: rgba(234, 179, 8, 0.14);
  color: #fde047;
  border: 1px solid rgba(234, 179, 8, 0.46);
}
.af-pill-pii {
  background: rgba(226, 54, 54, 0.16);
  color: #fca5a5;
  border: 1px solid rgba(226, 54, 54, 0.48);
}
.af-metric {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.73rem;
  color: var(--text-muted);
}

/* Primary Buttons (Crimson -> Deep Red with subtle gold edge) */
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stFormSubmitButton"] button,
button[kind="primary"],
button[kind="primaryFormSubmit"] {
  background: linear-gradient(135deg, #e23636 0%, #b91c1c 100%) !important;
  color: #ffffff !important;
  border: 1px solid rgba(250, 204, 21, 0.38) !important;
  border-radius: 9px !important;
  font-weight: 700 !important;
  letter-spacing: 0.015em;
  box-shadow: 0 4px 14px rgba(226, 54, 54, 0.28);
  transition: all 0.16s ease !important;
}
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover,
[data-testid="stFormSubmitButton"] button:hover,
button[kind="primary"]:hover,
button[kind="primaryFormSubmit"]:hover {
  background: linear-gradient(135deg, #ef4444 0%, #c81e1e 100%) !important;
  border-color: rgba(250, 204, 21, 0.72) !important;
  box-shadow: 0 6px 20px rgba(226, 54, 54, 0.45);
  transform: translateY(-1px);
}

/* Sidebar Secondary Buttons */
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]) {
  background: var(--bg-card) !important;
  color: var(--text-main) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 9px !important;
  transition: all 0.15s ease !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]):hover {
  border-color: var(--crimson) !important;
  color: #ffffff !important;
  background: rgba(226, 54, 54, 0.14) !important;
}

/* Starter Cards (keyed selector for Streamlit 1.39+ + fallback) */
div[class*="st-key-starter_"] .stButton button,
[data-testid="stMain"] .stButton > button {
  text-align: left !important;
  justify-content: flex-start !important;
  background: linear-gradient(145deg, #141b28 0%, #101622 100%) !important;
  color: var(--text-main) !important;
  border: 1px solid var(--border-subtle) !important;
  border-left: 3px solid rgba(226, 54, 54, 0.78) !important;
  border-radius: 11px !important;
  padding: 0.78rem 1rem !important;
  margin-bottom: 0.3rem;
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
  transition: all 0.16s ease !important;
}
div[class*="st-key-starter_"] .stButton button:hover,
[data-testid="stMain"] .stButton > button:hover {
  background: linear-gradient(145deg, #1b2436 0%, #1e1620 100%) !important;
  border-color: rgba(234, 179, 8, 0.58) !important;
  border-left-color: var(--gold) !important;
  box-shadow: 0 8px 24px rgba(226, 54, 54, 0.2);
  transform: translateY(-2px);
}
div[class*="st-key-starter_"] .stButton button p,
[data-testid="stMain"] .stButton > button p {
  text-align: left !important;
  color: var(--text-main) !important;
  margin: 0 !important;
}
div[class*="st-key-starter_"] .stButton button strong,
[data-testid="stMain"] .stButton > button strong {
  color: var(--gold-soft) !important;
  font-size: 0.78rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

/* Chat Messages */
[data-testid="stChatMessage"] {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--crimson);
  border-radius: 12px;
  padding: 0.9rem 1.05rem !important;
  margin-bottom: 0.75rem;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: #172133 !important;
  border-left-color: var(--arc);
}
[data-testid="stChatMessage"] table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.89rem;
  margin: 0.65rem 0;
  border-radius: 8px;
  overflow: hidden;
}
[data-testid="stChatMessage"] th {
  background: #1c2436 !important;
  color: var(--gold-soft) !important;
  font-weight: 700;
  text-align: left;
  border-bottom: 2px solid var(--crimson) !important;
}
[data-testid="stChatMessage"] th,
[data-testid="stChatMessage"] td {
  border: 1px solid var(--border-subtle);
  padding: 8px 11px;
  color: var(--text-main) !important;
}
[data-testid="stChatMessage"] tr:nth-child(even) td {
  background: rgba(255, 255, 255, 0.025);
}

/* Expanders */
[data-testid="stExpander"] {
  border: 1px solid var(--border-subtle) !important;
  border-radius: 9px !important;
  background: rgba(11, 15, 23, 0.78) !important;
  margin-top: 0.55rem;
}
[data-testid="stExpander"] summary {
  color: #cbd5e1 !important;
  font-weight: 600;
}
[data-testid="stExpander"] summary:hover {
  color: var(--gold-soft) !important;
}

/* Forms, Inputs, Selectboxes & Popovers */
[data-testid="stForm"] {
  background: rgba(20, 27, 40, 0.78) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 11px !important;
  padding: 0.9rem !important;
}
.stTextInput input, .stTextArea textarea {
  background: #0b0f18 !important;
  color: var(--text-main) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 8px !important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
  color: var(--text-dim) !important;
  opacity: 1 !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--crimson) !important;
  box-shadow: 0 0 0 1px var(--crimson) !important;
}
[data-baseweb="select"] > div {
  background: #0b0f18 !important;
  color: var(--text-main) !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 8px !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] svg {
  color: var(--text-main) !important;
  fill: var(--text-main) !important;
}
div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[data-baseweb="menu"] {
  background: #131926 !important;
  border-color: var(--border-subtle) !important;
}
div[data-baseweb="popover"] li {
  color: var(--text-main) !important;
}
div[data-baseweb="popover"] li:hover {
  background: rgba(226, 54, 54, 0.18) !important;
}

/* File Uploader */
[data-testid="stFileUploaderDropzone"] {
  background: rgba(15, 20, 30, 0.88) !important;
  border: 1px dashed rgba(226, 54, 54, 0.5) !important;
  border-radius: 10px !important;
}
[data-testid="stFileUploaderDropzone"] button {
  background: var(--bg-card) !important;
  color: var(--text-main) !important;
  border: 1px solid var(--border-subtle) !important;
}

/* Alerts */
[data-testid="stAlert"] {
  background: rgba(20, 27, 40, 0.92) !important;
  border: 1px solid var(--border-subtle) !important;
  border-left: 4px solid var(--arc) !important;
  border-radius: 10px !important;
  color: var(--text-main) !important;
}

/* Bottom Chat Input Bar */
[data-testid="stBottom"],
[data-testid="stBottom"] > div {
  background: linear-gradient(180deg, rgba(9, 12, 18, 0) 0%, rgba(9, 12, 18, 0.96) 28%) !important;
}
[data-testid="stChatInput"] {
  background: #111723 !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: 13px !important;
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.45);
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--crimson) !important;
  box-shadow: 0 0 0 1px rgba(226, 54, 54, 0.45), 0 6px 24px rgba(226, 54, 54, 0.16) !important;
}
[data-testid="stChatInput"] textarea {
  color: var(--text-main) !important;
  background: transparent !important;
}
[data-testid="stChatInput"] button {
  background: var(--crimson) !important;
  color: #ffffff !important;
  border-radius: 8px !important;
}
[data-testid="stChatInput"] button:hover {
  background: #ef4444 !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--bg-obsidian); }
::-webkit-scrollbar-thumb { background: #263147; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: var(--crimson); }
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
        if res.ok:
            st.session_state.messages = res.json().get("messages", [])
        else:
            st.session_state.messages = []
    except requests.RequestException:
        st.session_state.messages = []


def _fetch_health() -> dict | None:
    try:
        res = requests.get(f"{API_BASE}/health", timeout=8)
        return res.json() if res.ok else None
    except requests.RequestException:
        return None


def _render_trace(meta: dict) -> None:
    route_raw = (meta.get("route_taken") or "direct").lower()
    route_label = html.escape(route_raw.replace("_", " ").upper())

    if route_raw == "rag":
        pill_cls = "af-pill-rag"
    elif route_raw == "web_search":
        pill_cls = "af-pill-web"
    else:
        pill_cls = "af-pill-direct"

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
        badges.append(f'<span class="af-metric">{" • ".join(metrics)}</span>')

    st.markdown(f'<div class="af-trace-bar">{"".join(badges)}</div>', unsafe_allow_html=True)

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
    with st.chat_message("user"):
        st.markdown(_safe_markdown(prompt))

    with st.chat_message("assistant"):
        with st.spinner("Routing & retrieving context..."):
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
        _render_trace(data)
        st.markdown(_safe_markdown(data["answer"]))
        st.session_state.messages.append(
            {"role": "assistant", "content": data["answer"], "meta": data}
        )
    st.rerun()


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_state()
    health = _fetch_health()

    with st.sidebar:
        st.markdown(
            '<div class="af-brand-wrap">'
            '  <div class="af-brand-badge">⚡</div>'
            '  <div>'
            '    <div class="af-brand">AgentFlow</div>'
            '    <div class="af-brand-sub">LangGraph • FastAPI • JWT</div>'
            '  </div>'
            '</div>',
            unsafe_allow_html=True,
        )

        if health:
            chunks = health.get("chunks", 0)
            st.markdown(
                f'<div class="af-status af-status-ok">'
                f'<span class="af-dot af-dot-ok"></span>'
                f'API Online • {chunks} chunks indexed</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="af-status af-status-err">'
                '<span class="af-dot af-dot-err"></span>'
                'API Waking Up / Offline</div>',
                unsafe_allow_html=True,
            )
            st.caption("If hosted on Render free tier, wait ~30s and refresh.")

        st.divider()

        if not st.session_state.jwt_token:
            st.subheader("Sign In (JWT)")
            mode = st.radio(
                "Action",
                ["Sign In", "Create Account"],
                horizontal=True,
                label_visibility="collapsed",
            )
            with st.form("auth_form"):
                username = st.text_input("Username", value="demo" if mode == "Sign In" else "")
                password = st.text_input(
                    "Password",
                    value="agentflow123" if mode == "Sign In" else "",
                    type="password",
                )
                submitted = st.form_submit_button(mode, type="primary", use_container_width=True)

            st.caption("Seeded demo account: `demo` / `agentflow123`")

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
            safe_user = html.escape(st.session_state.username or "user")
            safe_role = html.escape(st.session_state.role or "user")
            col_u, col_out = st.columns([3, 2])
            col_u.markdown(
                f'<div class="af-user-card">'
                f'  <div class="af-user-name">{safe_user}</div>'
                f'  <div class="af-user-role">JWT • {safe_role.upper()}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if col_out.button("Logout", use_container_width=True):
                _logout()
                st.rerun()

            if st.button("+ New Session", type="primary", use_container_width=True):
                st.session_state.thread_id = _new_thread_id()
                st.session_state.messages = []
                st.rerun()

            st.subheader("Memory Threads")
            threads: list[str] = []
            try:
                t_res = requests.get(f"{API_BASE}/threads", headers=_headers(), timeout=8)
                if t_res.ok:
                    threads = t_res.json().get("threads", [])
            except requests.RequestException:
                pass

            if st.session_state.thread_id not in threads:
                threads = [st.session_state.thread_id] + threads

            selected = st.selectbox(
                "Active Thread",
                options=threads,
                index=threads.index(st.session_state.thread_id),
                label_visibility="collapsed",
            )
            if selected != st.session_state.thread_id:
                _load_thread_history(selected)
                st.rerun()

            if st.button("Delete Active Thread", use_container_width=True):
                try:
                    requests.delete(
                        f"{API_BASE}/threads/{st.session_state.thread_id}",
                        headers=_headers(),
                        timeout=8,
                    )
                except requests.RequestException:
                    pass
                st.session_state.thread_id = _new_thread_id()
                st.session_state.messages = []
                st.rerun()

            st.divider()

            st.subheader("Indexed PDFs")
            try:
                d_res = requests.get(f"{API_BASE}/documents", timeout=8)
                if d_res.ok:
                    for doc_name in d_res.json().get("documents", []):
                        safe_doc = html.escape(doc_name)
                        st.markdown(
                            f'<div class="af-doc-item" title="{safe_doc}">📄 {safe_doc}</div>',
                            unsafe_allow_html=True,
                        )
            except requests.RequestException:
                pass

            uploaded = st.file_uploader("Upload PDF & Re-index", type=["pdf"])
            if uploaded is not None and st.button("Index Uploaded PDF", use_container_width=True):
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

    safe_tid = html.escape(st.session_state.thread_id)
    st.markdown(
        f'<div class="af-header">'
        f'  <div class="af-title-row">'
        f'    <h1 class="af-title">AgentFlow Research Assistant</h1>'
        f'    <span class="af-session-pill">{safe_tid}</span>'
        f'  </div>'
        f'  <div class="af-subtitle">'
        f'    FAISS + BM25 (RRF) + Two-Stage Re-Ranking'
        f'    <span class="af-subtitle-dot">•</span> Live Web Search'
        f'    <span class="af-subtitle-dot">•</span> XML/PII Guardrails'
        f'    <span class="af-subtitle-dot">•</span> SQLite Per-User Memory'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.jwt_token:
        st.info(
            "Sign in from the left sidebar (seeded demo: `demo` / `agentflow123`) "
            "to launch a JWT-isolated AgentFlow session."
        )
        return

    if not st.session_state.messages:
        cols = st.columns(2)
        for idx, (label, q) in enumerate(STARTERS):
            if cols[idx % 2].button(f"**{label}**  \n{q}", key=f"starter_{idx}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_trace(msg["meta"])
            st.markdown(_safe_markdown(msg["content"]))

    prompt = st.chat_input("Ask about UG regulations, fees, live web facts, or test multi-turn memory...")
    if not prompt and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        _send_query(prompt)


if __name__ == "__main__":
    main()
