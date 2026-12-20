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
  --rail-bg: #151413;
  --rail-surface: #1f1e1c;
  --rail-border: #2c2a27;
  --rail-text: #f3f1ec;
  --rail-muted: #9e998f;

  --canvas-bg: #f5f2eb;
  --panel-bg: #eeeae0;
  --card-bg: #ffffff;
  --border-warm: #e2dcd0;
  --border-strong: #cfc7b8;

  --ink: #1b1a18;
  --ink-secondary: #5c5851;
  --ink-muted: #8a847a;

  --accent: #d9481f;
  --accent-hover: #bf3b16;
  --accent-soft: #fdf0eb;
  --accent-border: #f3c4b5;

  --ok: #15803d;
  --ok-bg: #eaf7ee;
  --ok-border: #bbf0cc;
  --web: #1d4ed8;
  --web-bg: #eef4ff;
  --web-border: #c7d9ff;
  --warn: #b45309;
  --warn-bg: #fef7e6;
  --warn-border: #f6dc9c;
}

/* Base typography & warm editorial workspace backdrop */
html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
  background-color: var(--canvas-bg) !important;
  color: var(--ink) !important;
}

[data-testid="stHeader"] {
  background: rgba(245, 242, 235, 0.85) !important;
  backdrop-filter: blur(8px);
}
[data-testid="stHeader"] button,
[data-testid="stToolbar"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {
  color: var(--ink) !important;
}
[data-testid="stDecoration"] {
  background: var(--accent) !important;
  height: 2px !important;
}

.block-container {
  padding-top: 1.5rem !important;
  padding-bottom: 5.5rem !important;
  padding-left: 2rem !important;
  padding-right: 2rem !important;
  max-width: 1360px !important;
}

/* Force crisp dark-ink readability in Main Area (overrides OS dark mode) */
[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] span {
  color: var(--ink);
}
[data-testid="stMain"] code {
  font-family: 'IBM Plex Mono', ui-monospace, monospace !important;
  font-size: 0.82em !important;
  background: #f0ece3 !important;
  color: #9a3412 !important;
  border: 1px solid var(--border-warm);
  border-radius: 5px;
  padding: 1px 5px;
}
[data-testid="stMain"] a {
  color: var(--accent) !important;
}

/* ============================================================
   LEFT NAVIGATION RAIL (Dark Carbon Sidebar)
   ============================================================ */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
  background-color: var(--rail-bg) !important;
  border-right: 1px solid var(--rail-border) !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] li {
  color: var(--rail-text) !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] small {
  color: var(--rail-muted) !important;
}
[data-testid="stSidebar"] code {
  font-family: 'IBM Plex Mono', ui-monospace, monospace !important;
  background: #252320 !important;
  color: #f6b29a !important;
  border: 1px solid #35322d;
  border-radius: 5px;
  padding: 1px 5px;
}
[data-testid="stSidebar"] hr {
  border-color: var(--rail-border) !important;
  margin: 0.9rem 0 !important;
}

/* Brand Header inside Dark Rail */
.af-rail-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 0.15rem 0 0.75rem 0;
}
.af-rail-mark {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  background: var(--accent);
  color: #ffffff !important;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1rem;
  font-weight: 800;
  flex-shrink: 0;
}
.af-rail-title {
  font-size: 1.08rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #ffffff !important;
  line-height: 1.1;
}
.af-rail-sub {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.67rem;
  color: var(--rail-muted) !important;
  letter-spacing: 0.04em;
  margin-top: 2px;
}

/* Rail Section Labels */
.af-rail-label {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--rail-muted) !important;
  margin: 0.85rem 0 0.4rem 0;
}

/* Rail Profile / Status Card */
.af-rail-card {
  background: var(--rail-surface);
  border: 1px solid var(--rail-border);
  border-radius: 10px;
  padding: 0.7rem 0.85rem;
  margin-bottom: 0.65rem;
}
.af-rail-status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 0.78rem;
  font-weight: 600;
}
.af-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  margin-right: 6px;
}
.af-dot-live { background: #22c55e; box-shadow: 0 0 8px rgba(34, 197, 94, 0.7); }
.af-dot-down { background: #ef4444; box-shadow: 0 0 8px rgba(239, 68, 68, 0.7); }
.af-meter-track {
  width: 100%;
  height: 4px;
  background: #2c2a27;
  border-radius: 999px;
  margin-top: 8px;
  overflow: hidden;
}
.af-meter-fill {
  height: 100%;
  background: var(--accent);
  border-radius: 999px;
}

/* Sidebar Inputs, Forms & Buttons */
[data-testid="stSidebar"] [data-testid="stForm"] {
  background: var(--rail-surface) !important;
  border: 1px solid var(--rail-border) !important;
  border-radius: 10px !important;
  padding: 0.85rem !important;
}
[data-testid="stSidebar"] .stTextInput input {
  background: #100f0e !important;
  color: var(--rail-text) !important;
  border: 1px solid #33302c !important;
  border-radius: 8px !important;
}
[data-testid="stSidebar"] .stTextInput input::placeholder {
  color: #6b665e !important;
}
[data-testid="stSidebar"] .stTextInput input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 1px var(--accent) !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: var(--rail-surface) !important;
  color: var(--rail-text) !important;
  border: 1px solid var(--rail-border) !important;
  border-radius: 8px !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] svg {
  fill: var(--rail-muted) !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button,
[data-testid="stSidebar"] button[kind="primary"] {
  background: var(--accent) !important;
  color: #ffffff !important;
  border: 1px solid var(--accent) !important;
  border-radius: 9px !important;
  font-weight: 600 !important;
  transition: all 0.15s ease !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover,
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:hover,
[data-testid="stSidebar"] button[kind="primary"]:hover {
  background: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]) {
  background: var(--rail-surface) !important;
  color: var(--rail-text) !important;
  border: 1px solid var(--rail-border) !important;
  border-radius: 9px !important;
  font-weight: 500 !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] .stButton > button:not([kind="primary"]):hover {
  border-color: #4b4640 !important;
  background: #272522 !important;
}

/* Dropdown Popover Menu */
div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[data-baseweb="menu"] {
  background: #ffffff !important;
  border: 1px solid var(--border-warm) !important;
}
div[data-baseweb="popover"] li,
div[data-baseweb="popover"] li span {
  color: var(--ink) !important;
}
div[data-baseweb="popover"] li:hover {
  background: var(--accent-soft) !important;
}

/* ============================================================
   CENTER WORKSPACE (Top Bar, Starter Cards, Chat Stream)
   ============================================================ */
.af-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  background: var(--card-bg);
  border: 1px solid var(--border-warm);
  border-radius: 12px;
  padding: 0.78rem 1.05rem;
  margin-bottom: 1.05rem;
}
.af-topbar-left {
  display: flex;
  align-items: center;
  gap: 10px;
}
.af-topbar-icon {
  width: 28px;
  height: 28px;
  border-radius: 7px;
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  color: var(--accent) !important;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.85rem;
  font-weight: 700;
}
.af-topbar-title {
  font-size: 1.02rem;
  font-weight: 700;
  color: var(--ink) !important;
  letter-spacing: -0.01em;
}
.af-topbar-pills {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.af-chip {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.71rem;
  font-weight: 500;
  color: var(--ink-secondary) !important;
  background: var(--canvas-bg);
  border: 1px solid var(--border-warm);
  padding: 3px 9px;
  border-radius: 999px;
}
.af-chip-accent {
  color: var(--accent) !important;
  background: var(--accent-soft);
  border-color: var(--accent-border);
  font-weight: 600;
}

/* Empty-State Welcome Hero */
.af-welcome {
  background: var(--card-bg);
  border: 1px solid var(--border-warm);
  border-radius: 14px;
  padding: 1.35rem 1.45rem;
  margin-bottom: 0.9rem;
}
.af-welcome-kicker {
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--accent) !important;
  margin-bottom: 0.35rem;
}
.af-welcome-heading {
  font-size: 1.32
