"""
Thin Streamlit UI client for AgentFlow-LangGraph.
All AI/ML logic (LangGraph, FAISS+BM25+Cross-Encoder, JWT auth, SQLite memory)
lives strictly inside the decoupled FastAPI backend (`app/api.py`).
"""

import os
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

st.set_page_config(page_title="AgentFlow — Hybrid RAG Assistant", layout="wide")


def _new_thread_id() -> str:
    return f"session-{uuid.uuid4().hex[:6]}"


def _headers() -> dict[str, str]:
    token = st.session_state.get("jwt_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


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
        res = requests.get(f"{API_BASE}/history/{tid}", headers=_headers(), timeout=10)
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
        res = requests.get(f"{API_BASE}/health", timeout=3)
        return res.json() if res.ok else None
    except requests.RequestException:
        return None


def _render_trace(meta: dict) -> None:
    route = (meta.get("route_taken") or "direct").replace("_", " ").upper()
    parts = [f"**Route:** `{route}`"]
    if meta.get("fallback_used"):
        parts.append("`RAG -> WEB FALLBACK`")
    if meta.get("pii_redacted"):
        parts.append(f"`PII MASKED: {', '.join(meta['pii_redacted'])}`")
    if meta.get("retrieval_ms") is not None:
        parts.append(f"**Retrieval:** `{meta['retrieval_ms']} ms`")
    if meta.get("latency_ms") is not None:
        parts.append(f"**Total:** `{meta['latency_ms'] / 1000:.2f} s`")

    st.caption("  •  ".join(parts))

    citations = meta.get("citations") or []
    reason = meta.get("route_reason") or ""
    if citations or reason:
        with st.expander(f"Agent Trace & Citations ({len(citations)})"):
            if reason:
                st.markdown(f"**Router decision:** {reason}")
            if meta.get("provider_used"):
                st.markdown(f"**LLM Provider:** `{meta['provider_used']}`")
            for c in citations:
                st.markdown(f"- **`{c['source']}`** — {c['snippet']}")


def _send_query(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing & retrieving context..."):
            try:
                res = requests.post(
                    f"{API_BASE}/query",
                    headers=_headers(),
                    json={"query": prompt, "thread_id": st.session_state.thread_id},
                    timeout=60,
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
            detail = res.json().get("detail", res.text)
            err_msg = f"Error ({res.status_code}): {detail}"
            st.error(err_msg)
            st.session_state.messages.append({"role": "assistant", "content": err_msg})
            return

        data = res.json()
        _render_trace(data)
        st.markdown(data["answer"])
        st.session_state.messages.append(
            {"role": "assistant", "content": data["answer"], "meta": data}
        )


def main() -> None:
    _init_state()
    health = _fetch_health()

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.title("AgentFlow")
        st.caption("LangGraph • FastAPI • JWT")

        if health:
            st.success(f"API Online • {health.get('chunks', 0)} chunks indexed")
        else:
            st.error("API Offline — start FastAPI first")
            st.code("uvicorn app.api:app --host 127.0.0.1 --port 8000", language="bash")

        st.divider()

        # Auth section
        if not st.session_state.jwt_token:
            st.subheader("Sign In (JWT)")
            mode = st.radio("Action", ["Sign In", "Create Account"], horizontal=True, label_visibility="collapsed")
            with st.form("auth_form"):
                username = st.text_input("Username", value="demo" if mode == "Sign In" else "")
                password = st.text_input(
                    "Password",
                    value="agentflow123" if mode == "Sign In" else "",
                    type="password",
                )
                submitted = st.form_submit_button(mode, use_container_width=True)

            st.caption("Seeded demo account: `demo` / `agentflow123`")

            if submitted:
                endpoint = "/auth/login" if mode == "Sign In" else "/auth/register"
                try:
                    res = requests.post(
                        f"{API_BASE}{endpoint}",
                        json={"username": username.strip(), "password": password},
                        timeout=10,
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
                        st.error(res.json().get("detail", "Authentication failed."))
                except requests.RequestException:
                    st.error("Cannot reach FastAPI backend.")
        else:
            col_u, col_out = st.columns([3, 2])
            col_u.markdown(f"**{st.session_state.username}**  \n`JWT • {st.session_state.role}`")
            if col_out.button("Logout", use_container_width=True):
                _logout()
                st.rerun()

            if st.button("+ New Session", type="primary", use_container_width=True):
                st.session_state.thread_id = _new_thread_id()
                st.session_state.messages = []
                st.rerun()

            # Per-user SQLite threads
            st.subheader("Your Memory Threads")
            threads: list[str] = []
            try:
                t_res = requests.get(f"{API_BASE}/threads", headers=_headers(), timeout=5)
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
                        timeout=5,
                    )
                except requests.RequestException:
                    pass
                st.session_state.thread_id = _new_thread_id()
                st.session_state.messages = []
                st.rerun()

            st.divider()

            # Indexed PDFs & Live Upload
            st.subheader("Indexed PDFs")
            try:
                d_res = requests.get(f"{API_BASE}/documents", timeout=5)
                if d_res.ok:
                    for doc_name in d_res.json().get("documents", []):
                        st.caption(f"📄 {doc_name}")
            except requests.RequestException:
                pass

            uploaded = st.file_uploader("Upload PDF & Re-index", type=["pdf"])
            if uploaded is not None and st.button("Index Uploaded PDF", use_container_width=True):
                with st.spinner("Uploading & rebuilding FAISS + BM25..."):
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
                            st.error(u_res.json().get("detail", "Upload failed."))
                    except requests.RequestException as exc:
                        st.error(f"Upload failed: {exc}")

    # ---------------- Main Chat Area ----------------
    st.markdown(f"### AgentFlow Research Assistant  `{st.session_state.thread_id}`")
    st.caption("FAISS + BM25 (RRF) + Cross-Encoder • XML/PII Guardrails • SQLite Per-User Memory • Groq → Gemini Failover")

    if not st.session_state.jwt_token:
        st.info("Sign in from the left sidebar (seeded demo: `demo` / `agentflow123`) to start chatting with per-user JWT session isolation.")
        return

    # Starter buttons when chat is empty
    if not st.session_state.messages:
        cols = st.columns(2)
        for idx, (label, q) in enumerate(STARTERS):
            if cols[idx % 2].button(f"**{label}**  \n{q}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()

    # Render message history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_trace(msg["meta"])
            st.markdown(msg["content"])

    # Handle starter click or chat input
    prompt = st.chat_input("Ask about UG regulations, fees, live web facts, or test multi-turn memory...")
    if not prompt and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        _send_query(prompt)


if __name__ == "__main__":
    main()
