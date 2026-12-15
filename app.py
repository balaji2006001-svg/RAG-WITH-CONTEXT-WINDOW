"""
Folio - High-speed, animated document & web Q&A (RAG) in a single Streamlit file.

Setup
    pip install -r requirements.txt

API key (server-side only, checked in order)
    1. .streamlit/secrets.toml  ->  GEMINI_API_KEY = "your-key"
    2. Environment variable      ->  export GEMINI_API_KEY="your-key"
    3. Local .env file           ->  GEMINI_API_KEY=your-key

Run
    streamlit run app.py
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import io
import ipaddress
import json
import logging
import os
from pathlib import Path
import random
import re
import socket
import time
from urllib.parse import urljoin, urlsplit, urlunsplit

import numpy as np
import streamlit as st

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None
try:
    import requests
except ImportError:
    requests = None
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None
try:
    import trafilatura
except ImportError:
    trafilatura = None
try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None
try:
    import docx  # python-docx
except ImportError:
    docx = None
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

logger = logging.getLogger("folio")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


# --------------------------------------------------------------------------
# Model & Quota Configuration (overridable via environment variables)
# --------------------------------------------------------------------------

DEFAULT_CHAT_MODEL = os.environ.get("FOLIO_CHAT_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
FALLBACK_CHAT_MODEL = os.environ.get("FOLIO_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"
_EXTRA_FALLBACKS = [
    m.strip() for m in os.environ.get("FOLIO_FALLBACK_MODELS", "").split(",") if m.strip()
]
DEFAULT_EMBED_MODEL = os.environ.get("FOLIO_EMBED_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"

ANSWER_MODELS = list(
    dict.fromkeys(
        [
            DEFAULT_CHAT_MODEL,
            FALLBACK_CHAT_MODEL,
            *_EXTRA_FALLBACKS,
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.8-flash",
        ]
    )
)

EMBED_MODELS = list(
    dict.fromkeys(
        [
            DEFAULT_EMBED_MODEL,
            "gemini-embedding-001",
            "gemini-embedding-2",
        ]
    )
)

# Per-session protection limits for shared owner API key
MAX_QUESTIONS_PER_SESSION = int(os.environ.get("FOLIO_MAX_QUESTIONS", "30"))
MAX_FILES_PER_SESSION = int(os.environ.get("FOLIO_MAX_FILES", "10"))
MAX_UPLOAD_MB = int(os.environ.get("FOLIO_MAX_UPLOAD_MB", "15"))
MAX_SESSION_UPLOAD_MB = int(os.environ.get("FOLIO_MAX_SESSION_MB", "40"))
MAX_LINKS_PER_SESSION = int(os.environ.get("FOLIO_MAX_LINKS", "5"))
MAX_LINK_BYTES = int(os.environ.get("FOLIO_MAX_LINK_MB", "5")) * 1024 * 1024
MAX_IMAGE_MB = int(os.environ.get("FOLIO_MAX_IMAGE_MB", "5"))
MAX_IMAGE_BYTES = MAX_IMAGE_MB * 1024 * 1024
MAX_IMAGES_PER_SESSION = int(os.environ.get("FOLIO_MAX_IMAGES", "10"))
MAX_LINK_TEXT_CHARS = int(os.environ.get("FOLIO_MAX_LINK_CHARS", "30000"))
MAX_LINK_REDIRECTS = 3
LINK_TIMEOUT_SEC = 15
MIN_LINK_TEXT_CHARS = 200
IMAGE_UPLOAD_EXTS = ("png", "jpg", "jpeg", "webp")
UPLOAD_FILE_TYPES = ["pdf", "docx", "txt", "md", "png", "jpg", "jpeg", "webp"]
SUPPORTED_IMAGE_MIMES = ("image/jpeg", "image/png", "image/webp", "image/gif")
LINK_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,text/plain,image/*;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

WEB_MODES = [
    "Documents first, web as fallback",
    "Documents + web",
    "Documents only",
]


# --------------------------------------------------------------------------
# Design System (High-Contrast Dark & Light Themes + GPU Animations)
# --------------------------------------------------------------------------

THEMES = {
    "Dark": {
        "bg": "#0B0E1A",
        "bg-grad": "radial-gradient(circle at 10% 8%, rgba(255, 82, 1, 0.16), transparent 36%), radial-gradient(circle at 48% 6%, rgba(31, 186, 220, 0.13), transparent 38%), radial-gradient(circle at 90% 14%, rgba(163, 22, 217, 0.18), transparent 40%), radial-gradient(circle at 75% 92%, rgba(125, 254, 125, 0.08), transparent 42%)",
        "surface": "#14192D",
        "surface-2": "#1D2440",
        "side": "#101425",
        "ink": "#F8FAFC",
        "ink-2": "#E2E8F0",
        "muted": "#CBD5E1",
        "subtle": "#94A3B8",
        "line": "#2B3459",
        "line-strong": "#435187",
        "accent": "#1FBADC",
        "accent-2": "#A316D9",
        "accent-hover": "#7DFE7D",
        "rainbow": "linear-gradient(90deg, #FF5201, #FEDE00, #7DFE7D, #1FBADC, #574EE6, #A316D9, #FF5201)",
        "rainbow-btn": "linear-gradient(135deg, #FF5201 0%, #A316D9 45%, #574EE6 78%, #1FBADC 100%)",
        "soft": "rgba(31, 186, 220, 0.16)",
        "soft-border": "rgba(31, 186, 220, 0.45)",
        "soft-warm": "rgba(163, 22, 217, 0.18)",
        "soft-warm-border": "rgba(255, 82, 1, 0.48)",
        "onaccent": "#FFFFFF",
        "ok": "#7DFE7D",
        "ok-bg": "rgba(125, 254, 125, 0.14)",
        "warn": "#FEDE00",
        "warn-bg": "rgba(254, 222, 0, 0.14)",
        "err": "#FF7A59",
        "err-bg": "rgba(255, 82, 1, 0.16)",
        "shadow": "0 10px 32px rgba(5, 7, 18, 0.55)",
        "shadow-lg": "0 18px 48px rgba(4, 6, 16, 0.72)",
    },
    "Light": {
        "bg": "#F5F7FC",
        "bg-grad": "radial-gradient(circle at 10% 8%, rgba(255, 82, 1, 0.12), transparent 36%), radial-gradient(circle at 50% 6%, rgba(31, 186, 220, 0.14), transparent 38%), radial-gradient(circle at 90% 14%, rgba(163, 22, 217, 0.12), transparent 40%)",
        "surface": "#FFFFFF",
        "surface-2": "#F8FAFF",
        "side": "#EDF1FA",
        "ink": "#0F172A",
        "ink-2": "#1E293B",
        "muted": "#334155",
        "subtle": "#475569",
        "line": "#CBD5E1",
        "line-strong": "#94A3B8",
        "accent": "#574EE6",
        "accent-2": "#FF5201",
        "accent-hover": "#A316D9",
        "rainbow": "linear-gradient(90deg, #FF5201, #FEDE00, #7DFE7D, #1FBADC, #574EE6, #A316D9, #FF5201)",
        "rainbow-btn": "linear-gradient(135deg, #FF5201 0%, #A316D9 45%, #574EE6 78%, #1FBADC 100%)",
        "soft": "rgba(87, 78, 230, 0.12)",
        "soft-border": "rgba(87, 78, 230, 0.36)",
        "soft-warm": "rgba(255, 82, 1, 0.10)",
        "soft-warm-border": "rgba(163, 22, 217, 0.38)",
        "onaccent": "#FFFFFF",
        "ok": "#047857",
        "ok-bg": "rgba(4, 120, 87, 0.10)",
        "warn": "#B45309",
        "warn-bg": "rgba(254, 222, 0, 0.24)",
        "err": "#C2270A",
        "err-bg": "rgba(255, 82, 1, 0.12)",
        "shadow": "0 8px 24px rgba(15, 23, 42, 0.08)",
        "shadow-lg": "0 16px 38px rgba(15, 23, 42, 0.14)",
    },
}

FONT_IMPORT = "@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');"

STATIC_CSS = """
/* Animations */
@keyframes foFadeSlideUp {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes foFadeIn {
  from { opacity: 0; }
  to   { opacity: 1; }
}
@keyframes foPulseDot {
  0%, 100% { transform: scale(1); opacity: 1; }
  50%      { transform: scale(1.35); opacity: 0.6; }
}
@keyframes foGrowBar {
  from { width: 0%; }
}
@keyframes foShimmer {
  0%   { background-position: 0% 50%; }
  50%  { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}

/* Base typography - never override Material Icon spans */
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input,
.stApp textarea, .stApp select, .stApp button, .stApp td, .stApp th {
  font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
  font-family: "Material Symbols Rounded", "Material Icons" !important;
}
.stApp code, .stApp pre {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

/* App & Background */
.stApp {
  background-color: var(--bg) !important;
  background-image: var(--bg-grad) !important;
  color: var(--ink) !important;
}
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {
  background: transparent !important;
  color: var(--ink) !important;
}
header[data-testid="stHeader"] {
  background: transparent !important;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] [data-testid="stIconMaterial"],
[data-testid="stSidebarHeader"] button,
[data-testid="stSidebarHeader"] [data-testid="stIconMaterial"],
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="collapsedControl"] button,
[data-testid="collapsedControl"] [data-testid="stIconMaterial"],
[data-testid="stTooltipIcon"],
[data-testid="stTooltipHoverTarget"] {
  color: var(--muted) !important;
  opacity: 1 !important;
}
[data-testid="stTooltipIcon"] svg,
[data-testid="stTooltipHoverTarget"] svg,
header[data-testid="stHeader"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="collapsedControl"] svg {
  color: var(--muted) !important;
  stroke: currentColor !important;
}
header[data-testid="stHeader"] button:hover,
header[data-testid="stHeader"] button:hover [data-testid="stIconMaterial"],
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover [data-testid="stIconMaterial"],
[data-testid="stTooltipIcon"]:hover svg {
  color: var(--accent) !important;
}
footer, [data-testid="stDecoration"] { display: none !important; }
.block-container,
[data-testid="stMainBlockContainer"] {
  max-width: 940px !important;
  padding-top: 4rem !important;
  padding-bottom: 7.5rem !important;
}

/* Universal high-contrast text visibility across Streamlit widgets */
.stApp p, .stApp li, .stApp label, .stApp summary,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMarkdownContainer"] span,
.stApp [data-testid="stMarkdownContainer"] strong,
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label,
.stApp [data-testid="stText"] {
  color: var(--ink) !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  color: var(--ink) !important;
  font-weight: 700 !important;
  letter-spacing: -0.02em;
}
.stApp a { color: var(--accent) !important; text-decoration: underline; text-underline-offset: 3px; }
.stApp a:hover { color: var(--accent-hover) !important; }
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stCaptionContainer"] span {
  color: var(--muted) !important;
  font-size: 0.84rem !important;
}
.stApp pre, .stApp code {
  background: var(--surface-2) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
}
.stApp blockquote {
  border-left: 3px solid var(--accent) !important;
  background: var(--surface-2) !important;
  padding: 0.5rem 0.9rem !important;
  border-radius: 0 8px 8px 0 !important;
  color: var(--ink-2) !important;
}
.stApp table {
  border-collapse: collapse;
  width: 100%;
  background: var(--surface) !important;
}
.stApp th, .stApp td {
  border: 1px solid var(--line) !important;
  padding: 0.5rem 0.75rem !important;
  color: var(--ink) !important;
}
.stApp th {
  background: var(--surface-2) !important;
  font-weight: 600 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--side) !important;
  border-right: 1px solid var(--line) !important;
}
[data-testid="stSidebar"] > div:first-child {
  background: var(--side) !important;
}
[data-testid="stSidebar"] .block-container {
  padding-top: 1.25rem !important;
  padding-bottom: 2rem !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span:not([data-testid="stIconMaterial"]) {
  color: var(--ink) !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
}

/* Brand & Header */
.fo-brand-wrap {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  margin-bottom: 0.25rem;
}
.fo-logo {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: var(--rainbow-btn);
  background-size: 200% 200%;
  animation: foShimmer 5s ease infinite;
  color: var(--onaccent);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 1.15rem;
  box-shadow: 0 4px 16px var(--soft);
  flex-shrink: 0;
}
.fo-brand {
  font-size: 1.45rem;
  font-weight: 700;
  color: var(--ink);
  letter-spacing: -0.02em;
  line-height: 1.1;
}
.fo-brand-sub {
  color: var(--muted);
  font-size: 0.82rem;
  margin: 0.1rem 0 0.9rem 0;
}
.fo-side-title {
  font-weight: 700;
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin: 1.15rem 0 0.5rem 0;
  padding-bottom: 0.35rem;
  border-bottom: 1px solid var(--line);
}

/* Status Pill */
.fo-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.28rem 0.7rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  margin-bottom: 0.45rem;
  border: 1px solid transparent;
}
.fo-pill-ok {
  background: var(--ok-bg);
  color: var(--ok);
  border-color: rgba(52, 211, 153, 0.32);
}
.fo-pill-warn {
  background: var(--warn-bg);
  color: var(--warn);
  border-color: rgba(251, 191, 36, 0.32);
}
.fo-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: currentColor;
  animation: foPulseDot 2s infinite ease-in-out;
}

/* Hero & Stats */
.fo-hero {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 1.35rem 1.5rem 1.2rem 1.5rem;
  margin-bottom: 1.25rem;
  box-shadow: var(--shadow);
  position: relative;
  overflow: hidden;
  animation: foFadeSlideUp 0.35s cubic-bezier(0.16, 1, 0.3, 1);
}
.fo-hero::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 4px;
  background: var(--rainbow);
  background-size: 250% 250%;
  animation: foShimmer 5s ease infinite;
}
.fo-hero-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 1rem;
  flex-wrap: wrap;
}
.fo-title {
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-size: 2.35rem;
  font-weight: 400;
  letter-spacing: -0.02em;
  line-height: 1.05;
  margin: 0;
  color: var(--ink);
}
.fo-sub {
  color: var(--muted);
  margin: 0.35rem 0 1rem 0;
  font-size: 0.96rem;
  line-height: 1.5;
  max-width: 64ch;
}
.fo-badge-live {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.3rem 0.78rem;
  border-radius: 999px;
  background: var(--soft-warm);
  border: 1px solid var(--soft-warm-border);
  color: var(--ink);
  font-size: 0.78rem;
  font-weight: 600;
  white-space: nowrap;
}
.fo-badge-live .fo-dot {
  color: var(--accent-2);
}
.fo-stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.65rem;
}
.fo-stat {
  background: var(--surface-2);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.65rem 0.85rem;
  transition: transform 0.18s ease, border-color 0.18s ease;
}
.fo-stat:hover {
  transform: translateY(-2px);
  border-color: var(--accent);
}
.fo-stat b {
  display: block;
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.fo-stat span {
  display: block;
  font-size: 0.76rem;
  font-weight: 500;
  color: var(--muted);
  margin-top: 0.1rem;
}

/* Sidebar Document Cards */
.fo-doc {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.55rem 0.7rem;
  transition: border-color 0.18s ease, transform 0.15s ease;
  animation: foFadeSlideUp 0.25s ease;
}
.fo-doc:hover {
  border-color: var(--accent);
}
.fo-doc-row {
  display: flex;
  align-items: center;
  gap: 0.45rem;
}
.fo-ext {
  font-size: 0.65rem;
  font-weight: 700;
  padding: 0.14rem 0.42rem;
  border-radius: 5px;
  background: var(--soft-warm);
  color: var(--ink);
  border: 1px solid var(--soft-warm-border);
  letter-spacing: 0.04em;
  flex-shrink: 0;
}
.fo-doc b {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--ink);
  word-break: break-word;
  line-height: 1.25;
}
.fo-doc-meta {
  font-size: 0.75rem;
  color: var(--muted);
  margin-top: 0.25rem;
}
.fo-thumb {
  width: 38px;
  height: 38px;
  object-fit: cover;
  border-radius: 7px;
  border: 1px solid var(--line-strong);
  flex-shrink: 0;
}

/* Empty State */
.fo-empty {
  border: 1px solid var(--line);
  border-radius: 16px;
  background: var(--surface);
  padding: 1.6rem 1.7rem;
  margin-bottom: 1rem;
  box-shadow: var(--shadow);
  animation: foFadeSlideUp 0.35s cubic-bezier(0.16, 1, 0.3, 1);
}
.fo-empty h3 {
  margin: 0 0 0.4rem 0;
  font-size: 1.32rem;
  color: var(--ink);
}
.fo-empty p {
  color: var(--muted) !important;
  margin: 0 0 0.9rem 0;
  line-height: 1.55;
  max-width: 65ch;
}
.fo-feature-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
  margin-top: 0.9rem;
}
.fo-feature {
  background: var(--surface-2);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.75rem 0.9rem;
}
.fo-feature b {
  display: block;
  font-size: 0.86rem;
  color: var(--ink);
  margin-bottom: 0.2rem;
}
.fo-feature span {
  display: block;
  font-size: 0.78rem;
  color: var(--muted);
  line-height: 1.4;
}

/* Chat Messages */
[data-testid="stChatMessage"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 16px !important;
  padding: 1.05rem 1.25rem !important;
  margin-bottom: 0.9rem !important;
  box-shadow: var(--shadow) !important;
  animation: foFadeSlideUp 0.28s cubic-bezier(0.16, 1, 0.3, 1) !important;
}
[data-testid="stChatMessage"][aria-label*="user"] {
  background: var(--surface-2) !important;
  border-color: var(--line-strong) !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span:not([data-testid="stIconMaterial"]) {
  color: var(--ink) !important;
  line-height: 1.65 !important;
}
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
  background: var(--soft) !important;
  color: var(--accent) !important;
  border: 1px solid var(--soft-border) !important;
}
.fo-msg-meta {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  margin-top: 0.45rem;
  margin-bottom: 0.35rem;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  background: var(--surface-2);
  border: 1px solid var(--line);
  color: var(--muted);
  font-size: 0.74rem;
  font-weight: 500;
}
.fo-answer-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  margin-bottom: 0.45rem;
  padding: 0.18rem 0.62rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.01em;
  border: 1px solid var(--soft-border);
  background: var(--soft);
  color: var(--ink);
}
.fo-answer-badge-web {
  border-color: var(--soft-warm-border);
  background: var(--soft-warm);
}
.fo-answer-badge-mix {
  border-color: rgba(125, 254, 125, 0.38);
  background: var(--ok-bg);
}
.fo-fallback-note {
  font-size: 0.78rem;
  color: var(--muted);
  margin: 0.25rem 0 0.35rem 0;
  font-style: italic;
}

/* Chat Input Bar */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
  background: var(--bg) !important;
  border-top: 1px solid var(--line) !important;
}
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div {
  background: var(--surface) !important;
  border: 1.5px solid var(--line-strong) !important;
  border-radius: 14px !important;
  box-shadow: var(--shadow) !important;
}
[data-testid="stChatInput"]:focus-within,
[data-testid="stChatInput"] > div:focus-within {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px var(--soft) !important;
}
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
  background: transparent !important;
  border: none !important;
}
[data-testid="stChatInput"] textarea {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
  background: transparent !important;
  caret-color: var(--accent) !important;
}
[data-testid="stChatInput"] textarea:disabled {
  color: var(--muted) !important;
  -webkit-text-fill-color: var(--muted) !important;
  opacity: 0.9 !important;
}
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInput"] textarea:disabled::placeholder {
  color: var(--muted) !important;
  -webkit-text-fill-color: var(--muted) !important;
  opacity: 0.85 !important;
}
[data-testid="stChatInput"] button {
  color: var(--accent) !important;
}
[data-testid="stChatInput"] button:disabled {
  color: var(--muted) !important;
  opacity: 0.6 !important;
}

/* Source Cards */
.src-card {
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.8rem 0.95rem;
  background: var(--surface-2);
  margin-bottom: 0.6rem;
  transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
  animation: foFadeSlideUp 0.25s ease;
}
.src-card:hover {
  transform: translateY(-2px);
  border-color: var(--accent);
  box-shadow: var(--shadow);
}
.src-top {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  margin-bottom: 0.45rem;
}
.src-id {
  background: var(--soft-warm);
  color: var(--ink);
  border: 1px solid var(--soft-warm-border);
  font-weight: 700;
  font-size: 0.78rem;
  min-width: 1.6rem;
  height: 1.6rem;
  border-radius: 7px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.src-name {
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--ink);
  flex: 1;
  min-width: 0;
  word-break: break-word;
}
.src-score {
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--accent);
  background: var(--soft);
  padding: 0.16rem 0.5rem;
  border-radius: 999px;
  white-space: nowrap;
}
.src-type {
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 0.14rem 0.48rem;
  border-radius: 999px;
  white-space: nowrap;
  border: 1px solid var(--soft-border);
  background: var(--soft);
  color: var(--ink);
}
.src-type-web {
  border-color: var(--soft-warm-border);
  background: var(--soft-warm);
}
.src-type-link {
  border-color: rgba(125, 254, 125, 0.42);
  background: var(--ok-bg);
}
.src-type-image {
  border-color: rgba(254, 222, 0, 0.45);
  background: var(--warn-bg);
}
.src-url {
  font-size: 0.76rem;
  color: var(--muted);
  word-break: break-all;
  margin-bottom: 0.35rem;
}
.src-bar {
  height: 5px;
  background: var(--line);
  border-radius: 999px;
  margin-bottom: 0.55rem;
  overflow: hidden;
}
.src-bar div {
  height: 100%;
  background: var(--rainbow);
  background-size: 200% 200%;
  border-radius: 999px;
  animation: foGrowBar 0.45s cubic-bezier(0.16, 1, 0.3, 1);
}
.src-text {
  font-size: 0.86rem;
  line-height: 1.6;
  color: var(--ink-2);
}

/* Buttons (descendant selector handles buttons wrapped in stTooltipHoverTarget when help= is set) */
.stButton button,
.stButton button[data-testid="stBaseButton-secondary"],
.stButton button[kind="secondary"],
.stDownloadButton button,
.stDownloadButton button[data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .stButton button,
[data-testid="stSidebar"] .stDownloadButton button,
[data-testid="stFileUploaderDropzone"] button {
  background: var(--surface) !important;
  background-color: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  transition: transform 0.14s ease, border-color 0.15s ease, background 0.15s ease, color 0.15s ease !important;
}
.stButton button span,
.stButton button p,
.stButton button [data-testid="stIconMaterial"],
.stButton button svg,
.stDownloadButton button span,
.stDownloadButton button p,
.stDownloadButton button [data-testid="stIconMaterial"],
.stDownloadButton button svg,
[data-testid="stFileUploaderDropzone"] button span {
  color: inherit !important;
  fill: currentColor !important;
}
.stButton button:hover,
.stButton button[data-testid="stBaseButton-secondary"]:hover,
.stButton button[kind="secondary"]:hover,
.stDownloadButton button:hover,
[data-testid="stFileUploaderDropzone"] button:hover {
  border-color: var(--accent) !important;
  color: var(--accent) !important;
  background: var(--surface-2) !important;
  background-color: var(--surface-2) !important;
  transform: translateY(-1px);
}
.stButton button:active,
.stDownloadButton button:active {
  transform: scale(0.98);
}
.stButton button[data-testid="stBaseButton-primary"],
.stButton button[kind="primary"] {
  background: var(--rainbow-btn) !important;
  background-size: 200% 200% !important;
  color: var(--onaccent) !important;
  border: none !important;
  box-shadow: 0 4px 18px var(--soft) !important;
}
.stButton button[data-testid="stBaseButton-primary"] p,
.stButton button[data-testid="stBaseButton-primary"] span,
.stButton button[data-testid="stBaseButton-primary"] svg,
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span,
.stButton button[kind="primary"] svg {
  color: var(--onaccent) !important;
  fill: var(--onaccent) !important;
}
.stButton button[data-testid="stBaseButton-primary"]:hover,
.stButton button[kind="primary"]:hover {
  filter: brightness(1.08);
  color: var(--onaccent) !important;
}
.stButton button:disabled,
[data-testid="stSidebar"] .stButton button:disabled,
.stButton button[data-testid="stBaseButton-primary"]:disabled,
.stButton button[kind="primary"]:disabled {
  background: var(--surface-2) !important;
  background-color: var(--surface-2) !important;
  color: var(--muted) !important;
  border: 1px solid var(--line-strong) !important;
  box-shadow: none !important;
  opacity: 0.85 !important;
  transform: none !important;
  cursor: not-allowed !important;
}
.stButton button:disabled p,
.stButton button:disabled span,
.stButton button:disabled svg,
.stButton button[data-testid="stBaseButton-primary"]:disabled p,
.stButton button[data-testid="stBaseButton-primary"]:disabled span,
.stButton button[data-testid="stBaseButton-primary"]:disabled svg,
.stButton button[kind="primary"]:disabled p,
.stButton button[kind="primary"]:disabled span,
.stButton button[kind="primary"]:disabled svg {
  color: var(--muted) !important;
  fill: var(--muted) !important;
}
[data-testid="stSidebar"] .stButton button,
[data-testid="stSidebar"] .stDownloadButton button {
  width: 100%;
}

/* Inputs, Selects, Sliders, Toggles, Radios, File Uploader */
.stApp [data-testid="stTextInputRootElement"],
.stApp [data-testid="stTextInputRootElement"] > div,
.stApp [data-baseweb="input"],
.stApp [data-baseweb="input"] > div,
.stApp [data-baseweb="base-input"],
.stApp [data-baseweb="base-input"] > div,
.stApp [data-testid="stSelectbox"] [data-baseweb="select"],
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.stApp [data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.stApp [data-baseweb="select"],
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="textarea"] {
  background: var(--surface) !important;
  background-color: var(--surface) !important;
  border-color: var(--line-strong) !important;
  color: var(--ink) !important;
}
.stApp [data-baseweb="input"],
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="textarea"] {
  border: 1px solid var(--line-strong) !important;
  border-radius: 10px !important;
}
.stApp [data-baseweb="input"] > div,
.stApp [data-baseweb="base-input"] > div,
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
.stApp [data-baseweb="select"] > div > div {
  border: none !important;
}
.stApp [data-testid="stSelectbox"] [role="group"],
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
.stApp [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"],
.stApp [data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
.stApp [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: var(--surface) !important;
  background-color: var(--surface) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 10px !important;
  color: var(--ink) !important;
}
.stApp [data-testid="stSelectbox"] [role="group"] > div,
.stApp [data-testid="stSelectbox"] [role="group"] input,
.stApp [data-testid="stSelectbox"] [role="group"] button,
.stApp [data-testid="stTextInputRootElement"] input,
.stApp input[type="password"],
.stApp input[type="text"],
.stApp [data-baseweb="input"] input,
.stApp [data-baseweb="base-input"] input,
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div div,
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div span,
.stApp [data-baseweb="select"] > div div,
.stApp [data-baseweb="select"] > div span,
.stApp [data-baseweb="textarea"] textarea {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
  background: transparent !important;
  background-color: transparent !important;
}
.stApp [data-testid="stSelectbox"] [role="group"] button,
.stApp [data-testid="stSelectbox"] [role="group"] svg {
  color: var(--ink) !important;
  fill: var(--ink) !important;
  border: none !important;
}
.stApp [data-testid="stTextInputRootElement"] input::placeholder,
.stApp input::placeholder,
.stApp [data-baseweb="input"] input::placeholder,
.stApp [data-baseweb="textarea"] textarea::placeholder {
  color: var(--muted) !important;
  -webkit-text-fill-color: var(--muted) !important;
  opacity: 0.9 !important;
}
[data-baseweb="input"] button,
[data-testid="stTextInputRootElement"] button {
  background: transparent !important;
  border: none !important;
  color: var(--muted) !important;
}
[data-baseweb="input"] button svg,
[data-testid="stTextInputRootElement"] button svg {
  fill: var(--muted) !important;
  color: var(--muted) !important;
}
[data-baseweb="input"] button:hover svg,
[data-testid="stTextInputRootElement"] button:hover svg {
  fill: var(--accent) !important;
  color: var(--accent) !important;
}
[data-baseweb="select"] svg {
  fill: var(--ink) !important;
  color: var(--ink) !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"] {
  background: var(--surface) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 10px !important;
  color: var(--ink) !important;
  box-shadow: var(--shadow-lg) !important;
}
[role="option"],
[data-baseweb="menu"] li {
  background: var(--surface) !important;
  color: var(--ink) !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"],
[data-baseweb="menu"] li:hover {
  background: var(--soft) !important;
  color: var(--accent) !important;
}
[data-baseweb="tooltip"],
[role="tooltip"] {
  background: var(--surface-2) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line-strong) !important;
}

/* File Uploader High-Contrast Fix (Dropzone + Uploaded File Chips) */
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface) !important;
  background-color: var(--surface) !important;
  border: 1.5px dashed var(--line-strong) !important;
  border-radius: 12px !important;
  transition: border-color 0.18s ease, background 0.18s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--accent) !important;
  background: var(--surface-2) !important;
  background-color: var(--surface-2) !important;
}
[data-testid="stFileUploader"] ul,
[data-testid="stFileUploader"] li,
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFile"] > div {
  background: var(--surface-2) !important;
  background-color: var(--surface-2) !important;
  color: var(--ink) !important;
  border-radius: 10px !important;
}
[data-testid="stFileUploaderFile"] {
  border: 1px solid var(--line-strong) !important;
  padding: 0.35rem 0.55rem !important;
  margin-top: 0.35rem !important;
}
[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileUploaderFile"] button {
  background: transparent !important;
  background-color: transparent !important;
  border: none !important;
  color: var(--muted) !important;
}
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderDropzoneInstructions"] *,
[data-testid="stFileUploaderFile"] *,
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileData"] {
  color: var(--ink) !important;
}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderFileData"] small {
  color: var(--muted) !important;
}
[data-testid="stFileUploaderDropzone"] svg,
[data-testid="stFileUploaderFile"] svg {
  fill: var(--accent) !important;
  color: var(--accent) !important;
}

/* Expanders, Status, Progress, Alerts, Radio, Slider */
[data-testid="stExpander"] {
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  background: var(--surface) !important;
  background-color: var(--surface) !important;
  overflow: hidden;
}
[data-testid="stExpander"] details,
[data-testid="stExpander"] details > div {
  background: var(--surface) !important;
  background-color: var(--surface) !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] details > summary,
[data-testid="stExpander"] details[open] > summary,
[data-testid="stExpander"] summary:focus {
  background: var(--surface) !important;
  background-color: var(--surface) !important;
  color: var(--ink) !important;
}
[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] details[open] > summary:hover {
  background: var(--surface-2) !important;
  background-color: var(--surface-2) !important;
  color: var(--ink) !important;
}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {
  color: var(--ink) !important;
  font-weight: 600 !important;
}
[data-testid="stExpander"] summary svg {
  fill: var(--ink) !important;
  color: var(--ink) !important;
}
[data-testid="stStatusWidget"],
[data-testid="stStatus"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
}
[data-testid="stStatus"] * {
  color: var(--ink) !important;
}
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-testid="stAlertContainer"],
[role="alert"] {
  background: var(--surface-2) !important;
  background-color: var(--surface-2) !important;
  color: var(--ink) !important;
  border-radius: 12px !important;
}
[data-testid="stAlertContainer"],
[data-testid="stAlert"] > div[role="alert"] {
  border: 1px solid var(--line-strong) !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stAlertContainer"] * {
  color: var(--ink) !important;
}
[data-testid="stAlert"] svg {
  fill: currentColor !important;
  color: var(--accent) !important;
}
[data-testid="stRadio"] label p,
[data-testid="stCheckbox"] label p,
[data-testid="stToggle"] label p {
  color: var(--ink) !important;
  font-weight: 500 !important;
}
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stSlider"] [data-testid="stThumbValue"] {
  color: var(--ink) !important;
}
div[data-testid="stSlider"] [role="slider"] {
  background: var(--accent) !important;
  box-shadow: 0 0 0 3px var(--soft);
}
[data-testid="stProgress"] > div > div > div > div {
  background: var(--rainbow) !important;
  background-size: 200% 200% !important;
}
[data-testid="stSpinner"] p {
  color: var(--ink) !important;
}

:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition: none !important; animation: none !important; }
}
@media (max-width: 720px) {
  .fo-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .fo-feature-grid { grid-template-columns: 1fr; }
  .fo-title { font-size: 1.9rem; }
}
"""


def inject_css(theme_name: str) -> None:
    t = THEMES[theme_name]
    variables = ":root{" + "".join(f"--{k}:{v};" for k, v in t.items()) + "}"
    st.markdown(f"<style>{FONT_IMPORT}{variables}{STATIC_CSS}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# State & Client Management
# --------------------------------------------------------------------------

SAMPLE_DOC_NAME = "Folio_Architecture_Guide.md"
SAMPLE_DOC_CONTENT = """# Folio High-Speed RAG Architecture Guide

## Overview
Folio is a single-file Retrieval-Augmented Generation (RAG) workspace built with Streamlit and the Google GenAI SDK. It transforms uploaded documents (PDF, DOCX, TXT, and Markdown) into searchable semantic passages and delivers grounded answers with verifiable citations.

## Multi-Threaded Ingestion Pipeline
1. **Parallel Parsing**: Uploaded files are extracted concurrently across worker threads. PDF files are parsed page-by-page with `pypdf`, DOCX files extract both body paragraphs and tables using `python-docx`, and plain text or Markdown files are decoded cleanly as UTF-8.
2. **Paragraph-Aware Chunking**: Documents are normalized and split along paragraph and sentence boundaries with configurable character length and overlap so context is never lost across chunk edges.
3. **Concurrent Batch Embeddings**: Passages are grouped into batches of up to 100 and embedded concurrently using a multi-threaded `ThreadPoolExecutor` with automatic exponential-backoff retries for transient rate limits (HTTP 429, 503, or timeouts).

## Hybrid Retrieval & Fast Streaming
- **Parallel Query Preparation**: When follow-up understanding is enabled, Folio rewrites conversational follow-ups into standalone search queries simultaneously alongside raw query embedding so follow-up turns do not double retrieval latency.
- **Hybrid Scoring**: Retrieval blends dense L2-normalized cosine similarity (85% weight) with exact keyword overlap scoring (15% weight), ensuring both conceptual queries and exact acronyms or product IDs rank accurately.
- **Instant Streaming**: Using Gemini Flash with low-latency thinking configuration enables tokens to stream to the UI in under a second while preserving strict citation grounding (`[1]`, `[2]`).
"""


def init_state() -> None:
    defaults = {
        "theme": "Dark",
        "docs": {},             # doc_id -> {"name", "pages", "passages", "ext", "seconds", ...}
        "chunks": [],           # list of {"doc_id", "doc", "page", "text", "tokens", "source_type", ...}
        "emb": None,            # np.ndarray (n, d), float32 L2-normalised
        "messages": [],         # {"role", "content", "sources", "meta", "source_mode", "notice", "fallback_note"}
        "uploader_key": 0,
        "pending_prompt": None,
        "query_emb_cache": {},  # (embed_model, query) -> np.ndarray
        "scope_doc": "All documents",
        "discovered_models": {},  # key_hash -> (gen_models, emb_models)
        "last_used_model": None,
        "search_web": True,
        "search_mode": WEB_MODES[0],
        "question_count": 0,
        "session_files_count": 0,
        "session_links_count": 0,
        "session_images_count": 0,
        "session_upload_bytes": 0,
        "link_url_input": "",
        "clear_link_input": False,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _clean_secret(val: object) -> str:
    if val is None:
        return ""
    return str(val).strip().strip('"').strip("'")


def get_server_api_key() -> str:
    """Read GEMINI_API_KEY server-side: st.secrets -> env var -> local .env file."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            secret_val = _clean_secret(st.secrets["GEMINI_API_KEY"])
            if secret_val:
                return secret_val
    except Exception:
        pass

    env_val = _clean_secret(os.environ.get("GEMINI_API_KEY"))
    if env_val:
        return env_val

    if load_dotenv is not None:
        try:
            load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)
        except Exception:
            pass
        dotenv_val = _clean_secret(os.environ.get("GEMINI_API_KEY"))
        if dotenv_val:
            return dotenv_val

    return ""


@st.cache_resource(show_spinner=False)
def get_client(api_key: str):
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30000))


def _model_rank(name: str) -> tuple:
    low = name.lower()
    is_flash = 0 if "flash" in low else 1
    is_lite = 1 if "lite" in low else 0
    is_preview = 1 if any(k in low for k in ("preview", "exp", "latest")) else 0
    m = re.search(r"(\d+(?:\.\d+)?)", low)
    ver = -float(m.group(1)) if m else 0.0
    return (is_flash, is_preview, is_lite, ver, low)


def get_discovered_models(api_key: str, force_refresh: bool = False) -> tuple[list[str], list[str]]:
    """Discover available generation & embedding models for the user's API key."""
    if not api_key:
        return list(ANSWER_MODELS), list(EMBED_MODELS)

    key_hash = hashlib.sha1(api_key.encode("utf-8")).hexdigest()[:12]
    cache = st.session_state.discovered_models
    if not force_refresh and key_hash in cache:
        return cache[key_hash]

    try:
        client = get_client(api_key)
        gen_models: list[str] = []
        emb_models: list[str] = []
        for m in with_retry(lambda: list(client.models.list(config={"page_size": 100})), tries=2):
            raw_name = getattr(m, "name", "") or ""
            short = raw_name.removeprefix("models/")
            low = short.lower()
            actions = {a.lower() for a in (getattr(m, "supported_actions", None) or [])}
            if ("generatecontent" in actions or not actions) and "gemini" in low:
                if not any(
                    skip in low
                    for skip in (
                        "embedding",
                        "imagen",
                        "veo",
                        "tts",
                        "audio",
                        "robotics",
                        "computer-use",
                        "aqa",
                        "-image",
                        "nano-banana",
                        "deep-research",
                        "antigravity",
                    )
                ):
                    gen_models.append(short)
            if "embedcontent" in actions or "embedding" in low:
                emb_models.append(short)

        gen_models = sorted(dict.fromkeys(gen_models), key=_model_rank)
        # Keep configured DEFAULT_CHAT_MODEL and FALLBACK_CHAT_MODEL first when available,
        # and deprioritize legacy 2.5 models that return 404 for newer keys.
        gen_models = [m for m in gen_models if not m.startswith("gemini-2.5-")] + [
            m for m in gen_models if m.startswith("gemini-2.5-")
        ]
        preferred = [m for m in (DEFAULT_CHAT_MODEL, FALLBACK_CHAT_MODEL) if m in gen_models]
        gen_models = preferred + [m for m in gen_models if m not in preferred]
        emb_models = sorted(
            dict.fromkeys(emb_models),
            key=lambda s: (0 if DEFAULT_EMBED_MODEL in s else 1, 0 if "gemini-embedding-001" in s else 1, s),
        )
        if gen_models or emb_models:
            result = (gen_models or list(ANSWER_MODELS), emb_models or list(EMBED_MODELS))
            cache[key_hash] = result
            return result
    except Exception:
        pass
    return list(ANSWER_MODELS), list(EMBED_MODELS)


# --------------------------------------------------------------------------
# Parallel Ingestion & Text Processing
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def tokenize(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def extract_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    """Extract (page_number | None, text) from PDF, DOCX, TXT, or MD."""
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else "txt"
    if ext == "pdf":
        if PdfReader is None:
            raise RuntimeError("PDF support requires the `pypdf` package.")
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for i, page in enumerate(reader.pages):
            try:
                txt = page.extract_text() or ""
            except Exception:
                txt = ""
            if txt.strip():
                pages.append((i + 1, txt))
        return pages
    if ext == "docx":
        if docx is None:
            raise RuntimeError("DOCX support requires the `python-docx` package.")
        d = docx.Document(io.BytesIO(data))
        parts = [p.text.strip() for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n\n".join(parts)
        return [(None, text)] if text else []
    text = data.decode("utf-8", errors="ignore").strip()
    return [(None, text)] if text else []


def _units(text: str, size: int):
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            yield para
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            while len(sent) > size:
                yield sent[:size]
                sent = sent[size:]
            if sent.strip():
                yield sent.strip()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Paragraph-aware chunking with character overlap."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, cur = [], ""
    for unit in _units(text, size):
        if cur and len(cur) + len(unit) + 2 > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.find(" ") + 1:]
            cur = (tail + " " + unit).strip()
        else:
            cur = f"{cur}\n\n{unit}" if cur else unit
    if cur.strip():
        chunks.append(cur)
    return chunks


_NON_RETRYABLE_MARKERS = (
    "400",
    "401",
    "403",
    "404",
    "INVALID_ARGUMENT",
    "API_KEY_INVALID",
    "API key",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "NOT_FOUND",
)

_TRANSIENT_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "INTERNAL",
    "timed out",
    "timeout",
    "Connection",
    "ConnectError",
    "APIConnectionError",
    "getaddrinfo",
    "gaierror",
    "11001",
    "RemoteProtocolError",
    "ReadTimeout",
    "PoolTimeout",
    "ConnectTimeout",
)


def _is_non_retryable_error(e: Exception) -> bool:
    msg = str(e)
    return any(k in msg for k in _NON_RETRYABLE_MARKERS)


def _is_transient_error(e: Exception) -> bool:
    if _is_non_retryable_error(e):
        return False
    msg = str(e)
    low = msg.lower()
    return any(k in msg or k.lower() in low for k in _TRANSIENT_MARKERS)


def with_retry(fn, tries: int = 4, on_retry=None):
    """Retry transient Gemini/network errors with exponential backoff (~1s, 2s, 4s, 8s) + jitter."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            if attempt == tries - 1 or not _is_transient_error(e):
                raise
            delay = min(8.5, (1.0 * (2 ** attempt)) + random.uniform(0.05, 0.35))
            logger.warning("Transient Gemini error (attempt %d/%d, retrying in %.2fs): %s", attempt + 1, tries, delay, e)
            if on_retry is not None:
                try:
                    on_retry(attempt + 1, tries, delay, e)
                except Exception:
                    pass
            time.sleep(delay)


def _embed_batch(client, model: str, batch: list[str], task: str, on_retry=None) -> list[list[float]]:
    res = with_retry(
        lambda: client.models.embed_content(
            model=model,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task),
        ),
        tries=4,
        on_retry=on_retry,
    )
    return [e.values for e in res.embeddings]


def embed_parallel(
    client,
    model: str,
    texts: list[str],
    task: str,
    max_workers: int = 6,
    on_batch_done=None,
    on_retry=None,
) -> np.ndarray:
    """Embed texts concurrently in batches of 100 while preserving order."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    batches = [texts[i : i + 100] for i in range(0, len(texts), 100)]
    if len(batches) == 1:
        vectors = _embed_batch(client, model, batches[0], task, on_retry=on_retry)
        if on_batch_done:
            on_batch_done(1, 1)
    else:
        ordered: list[list[list[float]] | None] = [None] * len(batches)
        workers = min(max_workers, len(batches))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(_embed_batch, client, model, batch, task): idx
                for idx, batch in enumerate(batches)
            }
            done = 0
            for fut in as_completed(future_map):
                idx = future_map[fut]
                ordered[idx] = fut.result()
                done += 1
                if on_batch_done:
                    on_batch_done(done, len(batches))
        vectors = [vec for group in ordered for vec in (group or [])]

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr /= np.maximum(norms, 1e-9)
    return arr


def _parse_and_chunk_file(name: str, data: bytes, chunk_size: int, overlap: int) -> dict:
    """Pure worker function (thread-safe, no Streamlit calls)."""
    t0 = time.perf_counter()
    doc_id = hashlib.sha1(data).hexdigest()[:12]
    ext = (name.rsplit(".", 1)[-1] if "." in name else "txt").upper()
    pages = extract_pages(name, data)
    passages = [
        {
            "doc_id": doc_id,
            "doc": name,
            "page": page,
            "text": text_chunk,
            "tokens": tokenize(text_chunk),
        }
        for page, text in pages
        for text_chunk in split_text(text, chunk_size, overlap)
    ]
    return {
        "doc_id": doc_id,
        "name": name,
        "ext": ext,
        "pages": len(pages),
        "chunks": passages,
        "parse_sec": time.perf_counter() - t0,
    }


IMAGE_DESCRIBE_PROMPT = (
    "Describe this image thoroughly for search and question answering. Include:\n"
    "1. Main objects, subjects, and scene.\n"
    "2. Colors, materials, and visual appearance.\n"
    "3. Brand, make, model, trim, or product name if visible.\n"
    "4. All visible text, numbers, logos, signs, or labels (exact OCR).\n"
    "5. Any notable details, layout, or context."
)


def _sniff_image_mime(raw_bytes: bytes, content_type: str = "") -> str | None:
    """Detect supported image MIME type (JPEG, PNG, WebP, GIF) via magic bytes or Content-Type."""
    if not raw_bytes:
        return None
    head = raw_bytes[:32]
    head_low = raw_bytes[:256].lstrip().lower()
    if head_low.startswith((b"<!doctype", b"<html", b"<head", b"<svg", b"{")):
        return None

    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"

    ct = (content_type or "").split(";")[0].strip().lower()
    if ct == "image/jpg":
        ct = "image/jpeg"
    if ct in SUPPORTED_IMAGE_MIMES:
        return ct
    return None


def _decode_text_bytes(raw_bytes: bytes, header_encoding: str = "") -> str:
    """Safely decode fetched text bytes without touching consumed requests.Response.apparent_encoding."""
    if not raw_bytes:
        return ""
    if header_encoding:
        try:
            return raw_bytes.decode(header_encoding, errors="ignore")
        except LookupError:
            pass
    m = re.search(rb'charset=["\']?([a-zA-Z0-9_\-]+)', raw_bytes[:4096], flags=re.IGNORECASE)
    if m:
        try:
            return raw_bytes.decode(m.group(1).decode("ascii", errors="ignore"), errors="ignore")
        except LookupError:
            pass
    try:
        from charset_normalizer import from_bytes
        best = from_bytes(raw_bytes[:65536]).best()
        if best and best.encoding:
            return raw_bytes.decode(best.encoding, errors="ignore")
    except Exception:
        pass
    return raw_bytes.decode("utf-8", errors="ignore")


def _make_thumbnail_uri(raw_bytes: bytes, mime_type: str) -> str:
    """Create a lightweight base64 data URI thumbnail for the sidebar library card."""
    if PILImage is not None:
        try:
            with PILImage.open(io.BytesIO(raw_bytes)) as img:
                thumb = img.copy()
                thumb.thumbnail((72, 72))
                if thumb.mode not in ("RGB", "RGBA"):
                    thumb = thumb.convert("RGB")
                out = io.BytesIO()
                fmt = "PNG" if thumb.mode == "RGBA" else "JPEG"
                out_mime = "image/png" if fmt == "PNG" else "image/jpeg"
                thumb.save(out, format=fmt, quality=80)
                b64 = base64.b64encode(out.getvalue()).decode("ascii")
                return f"data:{out_mime};base64,{b64}"
        except Exception:
            pass
    if len(raw_bytes) <= 120 * 1024:
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return f"data:{mime_type};base64,{b64}"
    return ""


def describe_image_with_gemini(client, image_bytes: bytes, mime_type: str, cfg: dict, label: str = "") -> str:
    """Generate a rich searchable description (with OCR) for an image using Gemini."""
    if client is None or types is None:
        raise RuntimeError("Gemini client is not available.")
    candidates = _model_candidates(cfg.get("model") or DEFAULT_CHAT_MODEL, cfg.get("avail_models"))
    prompt_text = f"{IMAGE_DESCRIBE_PROMPT}\nSource label: {label}" if label else IMAGE_DESCRIBE_PROMPT
    part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    last_err: Exception | None = None

    for cand in candidates[:3]:
        try:
            res = with_retry(
                lambda m=cand: client.models.generate_content(
                    model=m,
                    contents=[part, prompt_text],
                    config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=700),
                ),
                tries=4,
            )
            desc = (getattr(res, "text", None) or "").strip()
            if desc:
                return desc
        except Exception as e:
            last_err = e
            msg = str(e)
            if _is_non_retryable_error(e) and "404" not in msg and "NOT_FOUND" not in msg:
                raise
            logger.warning("Image description failed on %s (%s); trying fallback.", cand, e)
            continue

    raise last_err or RuntimeError("No available Gemini model could describe this image.")


def ingest_items(client, items: list[tuple[str, bytes]], cfg: dict) -> bool:
    """Parse documents and describe images, then batch-embed all chunks concurrently."""
    t_start = time.perf_counter()
    existing_docs = st.session_state.docs
    unique_doc_items: list[tuple[str, bytes]] = []
    unique_image_items: list[tuple[str, bytes, str]] = []
    seen_hashes: set[str] = set()
    skipped: list[str] = []
    size_rejected: list[str] = []
    errors: list[str] = []
    max_file_bytes = MAX_UPLOAD_MB * 1024 * 1024
    max_session_bytes = MAX_SESSION_UPLOAD_MB * 1024 * 1024

    for name, data in items:
        ext = (name.rsplit(".", 1)[-1] if "." in name else "").lower()
        is_img_ext = ext in IMAGE_UPLOAD_EXTS
        limit_bytes = MAX_IMAGE_BYTES if is_img_ext else max_file_bytes
        limit_mb = MAX_IMAGE_MB if is_img_ext else MAX_UPLOAD_MB

        if len(data) > limit_bytes:
            size_rejected.append(f"{name} (>{limit_mb} MB)")
            continue
        doc_id = hashlib.sha1(data).hexdigest()[:12]
        if doc_id in existing_docs or doc_id in seen_hashes:
            skipped.append(name)
            continue

        if is_img_ext:
            img_mime = _sniff_image_mime(data, "")
            if img_mime is None:
                errors.append(f"{name}: invalid or non-image file (expected valid PNG, JPEG, or WebP image).")
                continue
            seen_hashes.add(doc_id)
            unique_image_items.append((name, data, img_mime))
        elif ext in ("pdf", "docx", "txt", "md"):
            seen_hashes.add(doc_id)
            unique_doc_items.append((name, data))
        else:
            errors.append(f"{name}: unsupported file type. Upload PDF, DOCX, TXT, MD, PNG, JPG, JPEG, or WebP.")

    if size_rejected:
        st.warning(f"Skipped oversized file(s): {', '.join(size_rejected)}")

    total_new = len(unique_doc_items) + len(unique_image_items)
    if not total_new:
        for err in errors:
            st.warning(err)
        if skipped:
            st.info(f"Already in library: {', '.join(skipped)}")
        return False

    remaining_slots = MAX_FILES_PER_SESSION - st.session_state.session_files_count
    if remaining_slots <= 0:
        st.warning(f"Session file upload limit reached ({MAX_FILES_PER_SESSION} files per session).")
        return False
    if total_new > remaining_slots:
        st.warning(f"Only {remaining_slots} more file(s) allowed this session (limit {MAX_FILES_PER_SESSION}).")
        keep_docs = min(len(unique_doc_items), remaining_slots)
        unique_doc_items = unique_doc_items[:keep_docs]
        unique_image_items = unique_image_items[: max(0, remaining_slots - keep_docs)]

    if unique_image_items:
        rem_img = MAX_IMAGES_PER_SESSION - st.session_state.session_images_count
        if rem_img <= 0:
            st.warning(f"Session image limit reached ({MAX_IMAGES_PER_SESSION} images per session).")
            unique_image_items = []
        elif len(unique_image_items) > rem_img:
            st.warning(f"Only {rem_img} more image(s) allowed this session (limit {MAX_IMAGES_PER_SESSION}).")
            unique_image_items = unique_image_items[:rem_img]

    incoming_bytes = sum(len(d) for _, d in unique_doc_items) + sum(len(d) for _, d, _ in unique_image_items)
    if not (unique_doc_items or unique_image_items):
        for err in errors:
            st.warning(err)
        return False
    if st.session_state.session_upload_bytes + incoming_bytes > max_session_bytes:
        st.warning(f"Session total upload size limit reached ({MAX_SESSION_UPLOAD_MB} MB per session).")
        return False

    progress = st.progress(0.0, text="Processing uploaded files...")
    parsed_docs: list[dict] = []

    # Step 1a: Multi-threaded document parsing & chunking
    if unique_doc_items:
        workers = min(cfg["workers"], len(unique_doc_items))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(_parse_and_chunk_file, name, data, cfg["chunk"], cfg["overlap"]): name
                for name, data in unique_doc_items
            }
            done = 0
            for fut in as_completed(future_map):
                name = future_map[fut]
                done += 1
                try:
                    res = fut.result()
                    if not res["chunks"]:
                        errors.append(f"{name}: no extractable text found (scanned PDFs need OCR).")
                    else:
                        res["source_type"] = "document"
                        res["size_bytes"] = next(len(d) for n, d in unique_doc_items if n == name)
                        parsed_docs.append(res)
                except Exception as e:
                    errors.append(f"{name}: {e}")
                progress.progress(0.25 * (done / len(unique_doc_items)), text=f"Parsed {done}/{len(unique_doc_items)} files...")

    # Step 1b: Describe & chunk uploaded images via Gemini
    for idx_img, (name, data, img_mime) in enumerate(unique_image_items, 1):
        progress.progress(
            0.25 + 0.25 * (idx_img / max(1, len(unique_image_items))),
            text=f"Analyzing image {name} ({idx_img}/{len(unique_image_items)})...",
        )
        try:
            desc = describe_image_with_gemini(client, data, img_mime, cfg, label=name)
            doc_id = hashlib.sha1(data).hexdigest()[:12]
            text_chunks = split_text(desc, cfg["chunk"], cfg["overlap"])
            passages = [
                {
                    "doc_id": doc_id,
                    "doc": name,
                    "title": name,
                    "source_type": "image",
                    "mime_type": img_mime,
                    "page": None,
                    "text": tc,
                    "tokens": tokenize(tc),
                }
                for tc in text_chunks
            ]
            parsed_docs.append(
                {
                    "doc_id": doc_id,
                    "name": name,
                    "ext": "IMAGE",
                    "pages": 1,
                    "chunks": passages,
                    "source_type": "image",
                    "mime_type": img_mime,
                    "image_bytes": data,
                    "thumb_uri": _make_thumbnail_uri(data, img_mime),
                    "size_bytes": len(data),
                }
            )
        except Exception as e:
            logger.exception("Failed describing uploaded image %s: %s", name, e)
            errors.append(f"{name}: {explain(e)}")

    if not parsed_docs:
        progress.empty()
        for err in errors:
            st.warning(err)
        return False

    # Step 2: Concurrent batch embedding across all new chunks
    all_new_chunks = [c for d in parsed_docs for c in d["chunks"]]
    all_texts = [c["text"] for c in all_new_chunks]

    def _on_batch(done_b: int, total_b: int) -> None:
        frac = 0.50 + 0.45 * (done_b / max(1, total_b))
        progress.progress(frac, text=f"Embedding {len(all_texts)} passages ({done_b}/{total_b} batches)...")

    try:
        vecs = embed_parallel(
            client,
            cfg["embed_model"],
            all_texts,
            "RETRIEVAL_DOCUMENT",
            max_workers=cfg["workers"],
            on_batch_done=_on_batch,
        )
    except Exception as e:
        progress.empty()
        st.error(explain(e))
        return False

    emb = st.session_state.emb
    if emb is not None and emb.shape[1] != vecs.shape[1]:
        progress.empty()
        st.error("Embedding dimension changed. Remove existing sources before switching embedding models.")
        return False

    # Step 3: Commit atomically on main thread
    st.session_state.emb = vecs if emb is None else np.vstack([emb, vecs])
    st.session_state.chunks.extend(all_new_chunks)
    st.session_state.session_files_count += len(parsed_docs)
    st.session_state.session_images_count += sum(1 for d in parsed_docs if d.get("source_type") == "image")
    st.session_state.session_upload_bytes += sum(d["size_bytes"] for d in parsed_docs)
    total_sec = time.perf_counter() - t_start
    for d in parsed_docs:
        entry = {
            "name": d["name"],
            "ext": d["ext"],
            "pages": d["pages"],
            "passages": len(d["chunks"]),
            "seconds": round(total_sec, 2),
            "source_type": d["source_type"],
        }
        if d["source_type"] == "image":
            entry["mime_type"] = d["mime_type"]
            entry["image_bytes"] = d["image_bytes"]
            entry["thumb_uri"] = d["thumb_uri"]
        st.session_state.docs[d["doc_id"]] = entry

    progress.progress(1.0, text=f"Indexed {len(all_new_chunks)} passages in {total_sec:.2f}s")
    time.sleep(0.15)
    progress.empty()
    for err in errors:
        st.warning(err)
    if skipped:
        st.info(f"Skipped duplicates: {', '.join(skipped)}")
    st.session_state.uploader_key += 1
    return True


def remove_doc(doc_id: str) -> None:
    chunks = st.session_state.chunks
    keep = [i for i, c in enumerate(chunks) if c["doc_id"] != doc_id]
    st.session_state.chunks = [chunks[i] for i in keep]
    emb = st.session_state.emb
    st.session_state.emb = emb[keep] if (emb is not None and keep) else None
    removed = st.session_state.docs.pop(doc_id, None)
    if removed and st.session_state.scope_doc == removed["name"]:
        st.session_state.scope_doc = "All documents"


def clear_library() -> None:
    st.session_state.docs = {}
    st.session_state.chunks = []
    st.session_state.emb = None
    st.session_state.scope_doc = "All documents"


# --------------------------------------------------------------------------
# SSRF-Safe Link Fetching & Ingestion
# --------------------------------------------------------------------------

def normalize_url(raw_url: str) -> str:
    """Normalize an http/https URL and strip URL fragments."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise ValueError("Please enter a URL.")
    parts = urlsplit(cleaned)
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are supported.")
    if parts.username or parts.password:
        raise ValueError("This address is not allowed.")
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError("Invalid URL: missing hostname.")
    port = parts.port
    if port is not None and port not in (80, 443):
        raise ValueError("This address is not allowed (only ports 80 and 443 are allowed).")
    netloc = host if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443) else f"{host}:{port}"
    path = parts.path or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if _is_forbidden_ip(ip_obj.ipv4_mapped):
            return True
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in ipaddress.ip_network("100.64.0.0/10"):
        return True
    return False


def validate_public_url(raw_url: str) -> tuple[str, str]:
    """Validate URL scheme, port, hostname, and resolved public IP addresses (anti-SSRF)."""
    normalized = normalize_url(raw_url)
    parts = urlsplit(normalized)
    host = (parts.hostname or "").lower()
    port = parts.port or (443 if parts.scheme == "https" else 80)

    if host in ("localhost", "localhost.localdomain") or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("This address is not allowed.")

    # Direct IP literal check before DNS lookup
    try:
        literal_ip = ipaddress.ip_address(host.strip("[]"))
        if _is_forbidden_ip(literal_ip):
            raise ValueError("This address is not allowed.")
        return normalized, host
    except ValueError as ve:
        if "not allowed" in str(ve):
            raise

    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError("Could not resolve the URL hostname.") from e

    if not addr_infos:
        raise ValueError("Could not resolve the URL hostname.")

    has_valid_ip = False
    for info in addr_infos:
        ip_str = info[4][0].split("%")[0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if _is_forbidden_ip(ip_obj):
            raise ValueError("This address is not allowed.")
        has_valid_ip = True

    if not has_valid_ip:
        raise ValueError("Could not resolve a valid public IP for this URL.")

    return normalized, host


class _LinkFetchBlocked(ValueError):
    """Raised when direct HTTP fetch is blocked, JS-gated, or yields too little text."""


def _is_text_like(raw_bytes: bytes, content_type: str) -> tuple[bool, str]:
    """Check Content-Type or sniff bytes when Content-Type is missing or unusual."""
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct in ("text/html", "application/xhtml+xml", "text/plain", "text/markdown", "text/x-markdown"):
        return True, ct
    if ct.startswith(("image/", "video/", "audio/", "font/")) or ct in (
        "application/pdf",
        "application/zip",
        "application/gzip",
        "application/x-tar",
    ):
        return False, ct

    # Sniff sample when Content-Type is missing or odd (e.g. application/octet-stream)
    sample = raw_bytes[:2048]
    if b"\x00" in sample:
        return False, ct
    text_sample = sample.decode("utf-8", errors="ignore").lstrip().lower()
    if any(tok in text_sample for tok in ("<!doctype html", "<html", "<head", "<body", "<title", "<article")):
        return True, "text/html"
    if not ct or ct == "application/octet-stream":
        printable = sum(ch.isprintable() or ch in "\r\n\t" for ch in text_sample)
        if text_sample and (printable / max(1, len(text_sample))) > 0.85:
            return True, "text/plain"
    return False, ct


def extract_link_text(body: str, content_type: str) -> tuple[str, str]:
    """Extract (page_title, clean_text) from HTML or plain-text content."""
    ct = (content_type or "").lower()
    if "text/plain" in ct or "text/markdown" in ct:
        text = re.sub(r"\n{3,}", "\n\n", body).strip()
        return "", text

    title = ""
    extracted = ""
    if trafilatura is not None:
        try:
            extracted = (trafilatura.extract(body, include_comments=False, include_tables=True) or "").strip()
        except Exception:
            extracted = ""

    if BeautifulSoup is not None:
        soup = BeautifulSoup(body, "html.parser")
        if soup.title and soup.title.string:
            title = re.sub(r"\s+", " ", soup.title.string).strip()
        if not extracted:
            for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "svg", "form", "iframe"]):
                tag.decompose()
            raw_text = soup.get_text("\n")
            lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_text.splitlines()]
            extracted = "\n".join(ln for ln in lines if ln)
            extracted = re.sub(r"\n{3,}", "\n\n", extracted).strip()
    elif not extracted:
        m = re.search(r"<title[^>]*>(.*?)</title>", body, flags=re.IGNORECASE | re.DOTALL)
        title = html.unescape(re.sub(r"\s+", " ", m.group(1)).strip()) if m else ""
        cleaned = re.sub(r"<(script|style|noscript|nav|footer)[^>]*>.*?</\1>", " ", body, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"<[^>]+>", "\n", cleaned)
        extracted = re.sub(r"\n{3,}", "\n\n", html.unescape(cleaned)).strip()

    return title[:160], extracted


def _github_readme_candidates(url: str) -> list[str]:
    """If URL points to a GitHub repository root/tree, return raw README candidate URLs."""
    parts = urlsplit(url)
    if (parts.hostname or "").lower() != "github.com":
        return []
    segs = [s for s in parts.path.strip("/").split("/") if s]
    if len(segs) < 2:
        return []
    owner, repo = segs[0], segs[1].removesuffix(".git")
    # Skip GitHub non-repo top-level paths
    if owner in ("features", "explore", "topics", "trending", "collections", "orgs", "users", "settings", "login"):
        return []
    # Handle repo root or /tree/<branch>
    branch = "HEAD"
    if len(segs) >= 4 and segs[2] == "tree":
        branch = segs[3]
    elif len(segs) > 2:
        return []

    branches = [branch] if branch != "HEAD" else ["HEAD", "main", "master"]
    filenames = ["README.md", "readme.md", "README.rst", "README.txt", "README"]
    return [
        f"https://raw.githubusercontent.com/{owner}/{repo}/{b}/{fn}"
        for b in branches
        for fn in filenames
    ]


def _http_get_once(url: str) -> tuple[str, str, int, str, str, bytes]:
    """Fetch URL with manual SSRF-checked redirects (max 3). Returns (final_url, domain, status, content_type, header_encoding, raw_bytes)."""
    current_url, domain = validate_public_url(url)
    for hop in range(MAX_LINK_REDIRECTS + 1):
        current_url, domain = validate_public_url(current_url)
        with requests.get(
            current_url,
            headers=LINK_HEADERS,
            timeout=LINK_TIMEOUT_SEC,
            allow_redirects=False,
            stream=True,
        ) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("Location")
                if not location:
                    raise ValueError("The page returned an invalid redirect.")
                if hop >= MAX_LINK_REDIRECTS:
                    raise ValueError("Too many redirects while fetching this link.")
                current_url = urljoin(current_url, location)
                continue

            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > MAX_LINK_BYTES:
                raise ValueError(f"Page or image exceeds the {MAX_LINK_BYTES // (1024 * 1024)} MB limit.")

            chunks_buf: list[bytes] = []
            total_len = 0
            for chunk_b in resp.iter_content(chunk_size=65536):
                if not chunk_b:
                    continue
                total_len += len(chunk_b)
                if total_len > MAX_LINK_BYTES:
                    raise ValueError(f"Page or image exceeds the {MAX_LINK_BYTES // (1024 * 1024)} MB limit.")
                chunks_buf.append(chunk_b)

            raw_bytes = b"".join(chunks_buf)
            ct = resp.headers.get("Content-Type") or ""
            # Never access resp.apparent_encoding after iter_content consumes the stream
            header_enc = resp.encoding or ""
            return current_url, domain, resp.status_code, ct, header_enc, raw_bytes
    raise ValueError("Too many redirects while fetching this link.")


def _fetch_http_with_retry(url: str) -> tuple[str, str, int, str, str, bytes]:
    """Fetch a public URL, retrying once on transient network/server errors."""
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            final_url, domain, status, ct, header_enc, raw_bytes = _http_get_once(url)
            if status in (429, 500, 502, 503, 504) and attempt == 0:
                time.sleep(0.8)
                continue
            return final_url, domain, status, ct, header_enc, raw_bytes
        except requests.Timeout as e:
            last_exc = e
            if attempt == 0:
                time.sleep(0.8)
                continue
            logger.warning("Timed out fetching URL %s: %s", url, e)
            raise ValueError("Timed out while trying to reach this page.") from e
        except requests.RequestException as e:
            last_exc = e
            if attempt == 0:
                time.sleep(0.8)
                continue
            logger.warning("Network error fetching URL %s: %s", url, e)
            raise ValueError("Could not connect to this URL.") from e
    raise ValueError("Timed out while trying to reach this page.") from last_exc


def _extract_with_url_context(client, url: str, cfg: dict | None = None) -> tuple[str, str]:
    """Fallback: ask Gemini with UrlContext tool to read and extract readable text from a URL."""
    if client is None or types is None:
        return "", ""
    primary = (cfg or {}).get("model") or DEFAULT_CHAT_MODEL
    candidates = _model_candidates(primary, (cfg or {}).get("avail_models"))
    prompt = (
        f"Read the web page at {url} and extract its page title and main readable content accurately. "
        "Return the title on the first line as 'TITLE: <title>' followed by the main text content. "
        "If the page cannot be read because it requires login or is blocked, reply with 'UNREADABLE: <reason>'."
    )
    tool = types.Tool(url_context=types.UrlContext())
    for cand in candidates[:2]:
        try:
            res = with_retry(
                lambda m=cand: client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(tools=[tool], temperature=0.0),
                ),
                tries=2,
            )
            txt = (getattr(res, "text", None) or "").strip()
            if not txt or txt.upper().startswith("UNREADABLE:"):
                continue
            title = ""
            body = txt
            if txt.startswith("TITLE:"):
                first, _, rest = txt.partition("\n")
                title = first.removeprefix("TITLE:").strip()[:160]
                body = rest.strip()
            if len(body) >= 40:
                return title, body
        except Exception as e:
            logger.warning("UrlContext extraction fallback failed on %s with %s: %s", url, cand, e)
            continue
    return "", ""


def fetch_link_content(raw_url: str, client=None, cfg: dict | None = None) -> dict:
    """Safely fetch a public URL (HTML, plain text, GitHub README, or JPEG/PNG/WebP/GIF image)."""
    if requests is None:
        raise RuntimeError("Link fetching requires the `requests` package.")

    validated_url, domain = validate_public_url(raw_url)

    # 1. For GitHub repository URLs, fetch the raw README directly
    gh_candidates = _github_readme_candidates(validated_url)
    for gh_raw_url in gh_candidates:
        try:
            final_url, gh_domain, status, ct, enc, raw_bytes = _fetch_http_with_retry(gh_raw_url)
            if status == 200 and raw_bytes:
                text = _decode_text_bytes(raw_bytes, enc).strip()
                if len(text) >= 40:
                    repo_label = "/".join(urlsplit(validated_url).path.strip("/").split("/")[:2])
                    truncated = False
                    if len(text) > MAX_LINK_TEXT_CHARS:
                        text = text[:MAX_LINK_TEXT_CHARS].rsplit(" ", 1)[0].strip()
                        truncated = True
                    return {
                        "kind": "link",
                        "url": validated_url,
                        "domain": domain,
                        "title": f"{repo_label} (README)",
                        "text": text,
                        "truncated": truncated,
                        "via_url_context": False,
                    }
        except ValueError:
            continue

    # 2. Standard HTTP fetch with browser-like headers, redirect SSRF checks, and image/text sniffing
    blocked_reason: str | None = None
    final_resp_url = validated_url
    title = ""
    text = ""

    final_resp_url, domain, status, ct, raw_enc, raw_bytes = _fetch_http_with_retry(validated_url)
    if status == 403:
        blocked_reason = "This site blocked automated access (403)."
    elif status == 429:
        blocked_reason = "This site rate-limited requests (429)."
    elif status == 401:
        blocked_reason = "This page needs JavaScript or a login."
    elif status == 404:
        raise ValueError("Page or image not found (404).")
    elif status == 400:
        raise ValueError("The remote server rejected this URL (HTTP 400).")
    elif status >= 400:
        blocked_reason = f"Couldn't read text from this page (HTTP {status})."
    else:
        # Check if response is an image (Content-Type or magic-byte sniffing)
        img_mime = _sniff_image_mime(raw_bytes, ct)
        if img_mime is not None:
            if len(raw_bytes) > MAX_IMAGE_BYTES:
                raise ValueError(f"Image exceeds the {MAX_IMAGE_MB} MB limit.")
            path_tail = urlsplit(final_resp_url).path.rstrip("/").rsplit("/", 1)[-1]
            return {
                "kind": "image",
                "url": final_resp_url,
                "domain": domain,
                "title": path_tail or domain,
                "mime_type": img_mime,
                "image_bytes": raw_bytes,
                "truncated": False,
                "via_url_context": False,
            }

        ok_type, sniffed_ct = _is_text_like(raw_bytes, ct)
        if not ok_type:
            raise ValueError(
                f"Unsupported content type ({sniffed_ct or 'binary'}). "
                "Supported: HTML, plain text, and JPEG/PNG/WebP/GIF images."
            )
        body = _decode_text_bytes(raw_bytes, raw_enc)
        title, text = extract_link_text(body, sniffed_ct)
        low_body = body.lower()
        if len(text.strip()) < MIN_LINK_TEXT_CHARS:
            if any(k in low_body for k in ("enable javascript", "requires javascript", "sign in", "log in", "captcha")):
                blocked_reason = "This page needs JavaScript or a login."
            else:
                blocked_reason = "The page has too little readable text."

    # 3. Fallback to Gemini UrlContext when blocked (403/429) or too little text (< 200 chars)
    via_url_context = False
    if blocked_reason is not None and client is not None:
        uc_title, uc_text = _extract_with_url_context(client, final_resp_url, cfg)
        if len(uc_text.strip()) >= 40:
            title = uc_title or title
            text = uc_text
            blocked_reason = None
            via_url_context = True

    if blocked_reason is not None:
        if blocked_reason == "The page has too little readable text." and len(text.strip()) >= 40:
            pass
        elif len(text.strip()) < 40 and blocked_reason == "The page has too little readable text.":
            raise _LinkFetchBlocked("The page has no readable text.")
        else:
            raise _LinkFetchBlocked(blocked_reason)

    if len(text.strip()) < 40:
        raise ValueError("The page has no readable text.")

    truncated = False
    if len(text) > MAX_LINK_TEXT_CHARS:
        text = text[:MAX_LINK_TEXT_CHARS].rsplit(" ", 1)[0].strip()
        truncated = True

    return {
        "kind": "link",
        "url": final_resp_url,
        "domain": domain,
        "title": title or domain,
        "text": text,
        "truncated": truncated,
        "via_url_context": via_url_context,
    }


def _url_already_indexed(url: str) -> bool:
    norm = url.rstrip("/")
    for d in st.session_state.docs.values():
        existing = (d.get("url") or d.get("name") or "").rstrip("/")
        if existing and existing.lower() == norm.lower():
            return True
    return False


def ingest_link(client, raw_url: str, cfg: dict) -> tuple[bool, str]:
    """Fetch, extract/describe, chunk, embed, and add a web page or image link into the RAG index."""
    if st.session_state.session_links_count >= MAX_LINKS_PER_SESSION:
        return False, f"Session link limit reached ({MAX_LINKS_PER_SESSION} links per session)."

    try:
        validated_url, _ = validate_public_url(raw_url)
    except ValueError as e:
        return False, str(e)

    if _url_already_indexed(validated_url):
        return False, "This URL is already in your library."

    t_start = time.perf_counter()
    try:
        page_data = fetch_link_content(validated_url, client=client, cfg=cfg)
    except ValueError as e:
        return False, str(e)
    except Exception as e:
        logger.exception("Unexpected error fetching URL %s: %s", validated_url, e)
        return False, f"Could not read this URL ({type(e).__name__}: {str(e)[:120]})."

    final_url = page_data["url"]
    if _url_already_indexed(final_url):
        return False, "This URL is already in your library."

    if page_data.get("kind") == "image":
        if st.session_state.session_images_count >= MAX_IMAGES_PER_SESSION:
            return False, f"Session image limit reached ({MAX_IMAGES_PER_SESSION} images per session)."
        try:
            desc = describe_image_with_gemini(
                client,
                page_data["image_bytes"],
                page_data["mime_type"],
                cfg,
                label=final_url,
            )
        except Exception as e:
            logger.exception("Failed describing image URL %s: %s", final_url, e)
            return False, explain(e)

        doc_id = "img_" + hashlib.sha1(final_url.encode("utf-8")).hexdigest()[:10]
        text_chunks = split_text(desc, cfg["chunk"], cfg["overlap"])
        if not text_chunks:
            return False, "Could not generate a searchable description for this image."
        passages = [
            {
                "doc_id": doc_id,
                "doc": final_url,
                "title": page_data["title"],
                "url": final_url,
                "source_type": "image",
                "mime_type": page_data["mime_type"],
                "page": None,
                "text": tc,
                "tokens": tokenize(tc),
            }
            for tc in text_chunks
        ]
        try:
            vecs = embed_parallel(
                client,
                cfg["embed_model"],
                [p["text"] for p in passages],
                "RETRIEVAL_DOCUMENT",
                max_workers=cfg["workers"],
            )
        except Exception as e:
            logger.exception("Failed embedding image link %s: %s", final_url, e)
            return False, explain(e)

        emb = st.session_state.emb
        if emb is not None and emb.shape[1] != vecs.shape[1]:
            return False, "Embedding dimension changed. Remove existing sources before switching embedding models."

        st.session_state.emb = vecs if emb is None else np.vstack([emb, vecs])
        st.session_state.chunks.extend(passages)
        total_sec = time.perf_counter() - t_start
        st.session_state.session_links_count += 1
        st.session_state.session_images_count += 1
        st.session_state.docs[doc_id] = {
            "name": final_url,
            "title": page_data["title"],
            "domain": page_data["domain"],
            "url": final_url,
            "ext": "IMAGE",
            "source_type": "image",
            "mime_type": page_data["mime_type"],
            "image_bytes": page_data["image_bytes"],
            "thumb_uri": _make_thumbnail_uri(page_data["image_bytes"], page_data["mime_type"]),
            "pages": 1,
            "passages": len(passages),
            "seconds": round(total_sec, 2),
            "truncated": False,
        }
        return True, f"Added image '{page_data['title']}' ({len(passages)} passages indexed in {total_sec:.2f}s)."

    doc_id = "link_" + hashlib.sha1(final_url.encode("utf-8")).hexdigest()[:10]
    text_chunks = split_text(page_data["text"], cfg["chunk"], cfg["overlap"])
    if not text_chunks:
        return False, "The page has no readable text."

    passages = [
        {
            "doc_id": doc_id,
            "doc": final_url,
            "title": page_data["title"],
            "source_type": "link",
            "page": None,
            "text": tc,
            "tokens": tokenize(tc),
        }
        for tc in text_chunks
    ]

    try:
        vecs = embed_parallel(
            client,
            cfg["embed_model"],
            [p["text"] for p in passages],
            "RETRIEVAL_DOCUMENT",
            max_workers=cfg["workers"],
        )
    except Exception as e:
        logger.exception("Failed embedding link %s: %s", final_url, e)
        return False, explain(e)

    emb = st.session_state.emb
    if emb is not None and emb.shape[1] != vecs.shape[1]:
        return False, "Embedding dimension changed. Remove existing sources before switching embedding models."

    st.session_state.emb = vecs if emb is None else np.vstack([emb, vecs])
    st.session_state.chunks.extend(passages)
    total_sec = time.perf_counter() - t_start
    st.session_state.session_links_count += 1
    st.session_state.docs[doc_id] = {
        "name": final_url,
        "title": page_data["title"],
        "domain": page_data["domain"],
        "url": final_url,
        "ext": "LINK",
        "source_type": "link",
        "pages": 1,
        "passages": len(passages),
        "seconds": round(total_sec, 2),
        "truncated": page_data["truncated"],
    }
    msg = f"Added '{page_data['title']}' ({len(passages)} passages indexed in {total_sec:.2f}s)."
    if page_data.get("via_url_context"):
        msg += " Extracted via Gemini URL context."
    if page_data["truncated"]:
        msg += f" Note: page text was truncated at {MAX_LINK_TEXT_CHARS:,} characters."
    return True, msg


# --------------------------------------------------------------------------
# Fast Parallel Retrieval & Streaming Generation
# --------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You answer questions accurately using only the numbered context passages provided. "
    "Cite supporting passages inline using square brackets like [1] or [2][3]. "
    "If the passages do not contain enough evidence, say so clearly and do not guess. "
    "Structure answers cleanly using concise paragraphs, bold key terms, or bullet points."
)

SYSTEM_PROMPT_WEB = (
    "You answer questions accurately using Google Search web results. "
    "Be concise, factual, and structure answers cleanly using short paragraphs, bold key terms, or bullet points. "
    "If search results do not provide enough evidence, say so clearly and do not guess."
)

SYSTEM_PROMPT_COMBINED = (
    "You answer questions accurately using both the numbered document context passages provided "
    "and Google Search web results. "
    "Cite supporting document passages inline using their exact bracket numbers like [1] or [2]. "
    "Do not invent citation numbers for web results; web citations are linked automatically. "
    "Structure answers cleanly using concise paragraphs, bold key terms, or bullet points."
)


def _is_rate_or_auth_error(e: Exception) -> bool:
    m = str(e)
    low = m.lower()
    return any(
        k in m or k in low
        for k in (
            "API key",
            "API_KEY_INVALID",
            "401",
            "403",
            "429",
            "503",
            "RESOURCE_EXHAUSTED",
            "UNAVAILABLE",
            "quota",
            "rate limit",
        )
    )


def explain(e: Exception) -> str:
    m = str(e)
    low = m.lower()
    if any(k in m for k in ("API key", "API_KEY_INVALID", "401", "403", "PERMISSION_DENIED", "UNAUTHENTICATED")):
        return "API authentication failed. Please contact the app owner to check the server-side GEMINI_API_KEY configuration."
    if "400" in m or "INVALID_ARGUMENT" in m:
        return "The AI request could not be processed. Please rephrase your question and try again."
    if "429" in m or "RESOURCE_EXHAUSTED" in m or "quota" in low or "rate limit" in low:
        return "Google's AI service is busy right now. Please try again in a minute."
    if _is_transient_error(e) or "503" in m or "UNAVAILABLE" in m:
        return "Google's AI service is busy right now. Please try again in a minute."
    if "404" in m or "NOT_FOUND" in m:
        return "The selected AI model is currently unavailable. Choose an available model under Engine & Model Settings."
    if any(k in low for k in ("timeout", "timed out", "getaddrinfo", "connecterror", "connection")):
        return "Network error while contacting Google's AI service. Please try again shortly."
    return f"Unable to complete the request ({type(e).__name__}). Please try again."


def _model_candidates(primary: str, avail: list[str] | None = None) -> list[str]:
    """Build ordered fallback chain: primary -> lighter fallback -> remaining available models."""
    pool = avail or ANSWER_MODELS
    ordered = [primary, FALLBACK_CHAT_MODEL, *_EXTRA_FALLBACKS]
    # Prefer lighter flash-lite / flash variants next
    lighter = [m for m in pool if "lite" in m.lower() or "flash" in m.lower()]
    ordered.extend(lighter)
    ordered.extend(pool)
    ordered.extend(ANSWER_MODELS)
    return list(dict.fromkeys(m for m in ordered if m))


def _build_gen_config(
    model: str,
    temperature: float,
    speed_mode: str,
    system_instruction: str | None = None,
    max_tokens: int | None = None,
    tools: list | None = None,
):
    kwargs: dict = {"temperature": temperature}
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if max_tokens:
        kwargs["max_output_tokens"] = max_tokens
    if tools:
        kwargs["tools"] = tools

    # Tune thinking budget only for Gemini 2.5 models that support thinking_budget
    m_low = model.lower()
    if "2.5" in m_low:
        if speed_mode == "Instant" and "flash" in m_low:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif speed_mode == "Deep":
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=2048)

    return types.GenerateContentConfig(**kwargs)


def _condense_query(
    client,
    model: str,
    history: list[dict],
    question: str,
    fallback_models: list[str] | None = None,
    on_retry=None,
) -> str:
    convo = "\n".join(f"{m['role']}: {m['content'][:450]}" for m in history[-4:])
    prompt = (
        "Rewrite the final question into a concise standalone search query using the conversation context. "
        "Return ONLY the search query.\n\n"
        f"Conversation:\n{convo}\n\nQuestion: {question}\n\nStandalone query:"
    )
    candidates = _model_candidates(model, fallback_models)
    for cand in candidates[:3]:
        try:
            cfg = _build_gen_config(cand, 0.0, "Instant", max_tokens=64)
            res = with_retry(
                lambda m=cand, c=cfg: client.models.generate_content(model=m, contents=prompt, config=c),
                tries=4,
                on_retry=on_retry,
            )
            rewritten = (res.text or "").strip().strip('"').strip("'")
            if rewritten:
                return rewritten
        except Exception as e:
            if _is_non_retryable_error(e) and "404" not in str(e) and "NOT_FOUND" not in str(e):
                raise
            logger.warning("Query condensation fallback from %s: %s", cand, e)
            continue
    return question


def _get_query_embedding(client, embed_model: str, query: str, cache: dict, on_retry=None) -> np.ndarray:
    key = (embed_model, query)
    if key in cache:
        return cache[key]
    vec = embed_parallel(client, embed_model, [query], "RETRIEVAL_QUERY", max_workers=1, on_retry=on_retry)[0]
    if len(cache) > 128:
        cache.clear()
    cache[key] = vec
    return vec


def retrieve_parallel(
    client,
    cfg: dict,
    history: list[dict],
    prompt: str,
    search_docs: bool = True,
    on_retry=None,
) -> tuple[list[tuple[int, float]], str, float]:
    """Run query rewrite + embedding concurrently, then hybrid semantic + lexical search."""
    t0 = time.perf_counter()
    cache = st.session_state.query_emb_cache
    use_condense = bool(cfg["followups"] and history)
    emb = st.session_state.emb
    chunks = st.session_state.chunks
    has_index = search_docs and emb is not None and bool(chunks)

    if not has_index:
        if use_condense:
            avail_gen = cfg.get("avail_models") or []
            search_query = _condense_query(client, cfg["model"], history, prompt, avail_gen, on_retry=on_retry)
        else:
            search_query = prompt
        return [], search_query, time.perf_counter() - t0

    if use_condense:
        # Execute raw-query embedding and follow-up condensation simultaneously
        avail_gen = cfg.get("avail_models") or []
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_raw = pool.submit(_get_query_embedding, client, cfg["embed_model"], prompt, cache, None)
            fut_cond = pool.submit(_condense_query, client, cfg["model"], history, prompt, avail_gen, None)
            raw_vec = fut_raw.result()
            search_query = fut_cond.result()

        if search_query.lower() != prompt.lower():
            q_vec = _get_query_embedding(client, cfg["embed_model"], search_query, cache, on_retry=on_retry)
        else:
            q_vec = raw_vec
    else:
        search_query = prompt
        q_vec = _get_query_embedding(client, cfg["embed_model"], prompt, cache, on_retry=on_retry)

    # Pure semantic cosine similarity (vectorized C/BLAS speed)
    cos_sims = emb @ q_vec

    # Optional document scope mask
    scope = cfg.get("scope_doc", "All documents")
    if scope != "All documents":
        mask = np.array([c["doc"] == scope for c in chunks], dtype=bool)
        if not np.any(mask):
            return [], search_query, time.perf_counter() - t0
    else:
        mask = None

    # Hybrid lexical boost for exact acronyms, names, or IDs
    q_tokens = tokenize(search_query)
    if q_tokens:
        # Score top candidates first for O(k) lexical rerank at huge scale, or all if <= 5000
        q_len = len(q_tokens)
        if len(chunks) <= 5000:
            lex = np.array(
                [len(q_tokens & c["tokens"]) / q_len if c["tokens"] else 0.0 for c in chunks],
                dtype=np.float32,
            )
            scores = 0.86 * cos_sims + 0.14 * lex
        else:
            pre_top = np.argsort(-cos_sims)[: min(200, len(chunks))]
            scores = cos_sims.copy()
            for idx in pre_top:
                toks = chunks[idx]["tokens"]
                if toks:
                    scores[idx] = 0.86 * cos_sims[idx] + 0.14 * (len(q_tokens & toks) / q_len)
    else:
        scores = cos_sims

    if mask is not None:
        scores = np.where(mask, scores, -1.0)

    order = np.argsort(-scores)[: cfg["top_k"]]
    hits = [(int(i), float(scores[i])) for i in order if scores[i] >= cfg["min_score"]]
    # For generic overview/summary or visual image queries over indexed sources, fall back to leading passages
    if not hits and re.search(
        r"\b(summarize|summary|overview|what'?s\s+on|what\s+is\s+on|describe|what\s+car|what\s+color|in\s+(?:the|this)\s+image|this\s+(?:image|photo|picture))\b",
        prompt,
        re.IGNORECASE,
    ):
        valid_indices = [i for i in range(len(chunks)) if mask is None or mask[i]]
        hits = [(i, max(0.0, float(scores[i]))) for i in valid_indices[: cfg["top_k"]]]
    return hits, search_query, time.perf_counter() - t0


def _collect_grounding(part, grounding_state: dict | None) -> None:
    """Capture Google Search grounding metadata from streamed response chunks."""
    if grounding_state is None or part is None:
        return
    cands = getattr(part, "candidates", None) or []
    if not cands:
        return
    gm = getattr(cands[0], "grounding_metadata", None)
    if gm is None:
        return
    chunks = getattr(gm, "grounding_chunks", None)
    if chunks:
        grounding_state["chunks"] = list(chunks)
    supports = getattr(gm, "grounding_supports", None)
    if supports:
        grounding_state["supports"] = list(supports)
    queries = getattr(gm, "web_search_queries", None)
    if queries:
        grounding_state["queries"] = list(queries)


def extract_web_sources(grounding_state: dict, start_n: int = 1) -> tuple[list[dict], dict[int, int]]:
    """Build numbered Web source cards and chunk-index -> citation-number map."""
    raw_chunks = grounding_state.get("chunks") or []
    supports = grounding_state.get("supports") or []
    sources: list[dict] = []
    url_to_num: dict[str, int] = {}
    chunk_to_num: dict[int, int] = {}

    # Collect brief snippets per source number from grounding supports
    snippets_by_num: dict[int, list[str]] = {}
    next_n = start_n

    for idx, ch in enumerate(raw_chunks):
        web = getattr(ch, "web", None)
        if web is None:
            continue
        uri = (getattr(web, "uri", None) or "").strip()
        title = (getattr(web, "title", None) or "").strip()
        domain = (getattr(web, "domain", None) or "").strip()
        if not uri and not title:
            continue
        dedupe_key = uri or title
        if dedupe_key in url_to_num:
            chunk_to_num[idx] = url_to_num[dedupe_key]
            continue
        num = next_n
        next_n += 1
        url_to_num[dedupe_key] = num
        chunk_to_num[idx] = num
        sources.append(
            {
                "n": num,
                "type": "web",
                "title": title or domain or uri,
                "url": uri,
                "domain": domain,
                "text": "",
            }
        )

    for sup in supports:
        seg = getattr(sup, "segment", None)
        seg_text = (getattr(seg, "text", None) or "").strip() if seg else ""
        if not seg_text:
            continue
        for c_idx in getattr(sup, "grounding_chunk_indices", None) or []:
            num = chunk_to_num.get(c_idx)
            if num is not None:
                bucket = snippets_by_num.setdefault(num, [])
                if seg_text not in bucket and len(" ".join(bucket)) < 450:
                    bucket.append(seg_text)

    for src in sources:
        joined = " ".join(snippets_by_num.get(src["n"], []))
        src["text"] = joined[:450]
    return sources, chunk_to_num


def inject_web_citations(answer: str, grounding_state: dict, chunk_to_num: dict[int, int]) -> str:
    """Insert consistent [n] inline citations for grounded web segments."""
    if not answer or not chunk_to_num:
        return answer
    supports = grounding_state.get("supports") or []
    if not supports:
        return answer

    answer_bytes = answer.encode("utf-8")
    inserts: dict[int, list[int]] = {}

    for sup in supports:
        seg = getattr(sup, "segment", None)
        if seg is None:
            continue
        nums = sorted({chunk_to_num[i] for i in (getattr(sup, "grounding_chunk_indices", None) or []) if i in chunk_to_num})
        if not nums:
            continue

        char_pos: int | None = None
        end_idx = getattr(seg, "end_index", None)
        seg_text = (getattr(seg, "text", None) or "").strip()

        if isinstance(end_idx, int) and 0 < end_idx <= len(answer_bytes):
            prefix = answer_bytes[:end_idx].decode("utf-8", errors="ignore")
            candidate_pos = len(prefix)
            if not seg_text or seg_text[-12:] in answer[max(0, candidate_pos - len(seg_text) - 8) : candidate_pos + 4]:
                char_pos = candidate_pos

        if char_pos is None and seg_text:
            found = answer.find(seg_text)
            if found != -1:
                char_pos = found + len(seg_text)

        if char_pos is not None:
            bucket = inserts.setdefault(char_pos, [])
            for n in nums:
                if n not in bucket:
                    bucket.append(n)

    if not inserts:
        return answer

    out = answer
    for pos in sorted(inserts.keys(), reverse=True):
        nums = sorted(inserts[pos])
        marker = "".join(f"[{n}]" for n in nums)
        window = out[max(0, pos - 8) : min(len(out), pos + 8)]
        if marker in window:
            continue
        out = out[:pos] + marker + out[pos:]
    return out


def _open_stream(
    client,
    model: str,
    contents,
    cfg: dict,
    system_instruction: str = SYSTEM_PROMPT,
    use_web: bool = False,
    use_url_context: bool = False,
):
    tools_list = []
    if use_web:
        tools_list.append(types.Tool(google_search=types.GoogleSearch()))
    if use_url_context:
        tools_list.append(types.Tool(url_context=types.UrlContext()))
    tools = tools_list or None
    gen_cfg = _build_gen_config(
        model,
        cfg["temperature"],
        cfg["speed_mode"],
        system_instruction=system_instruction,
        tools=tools,
    )
    try:
        it = iter(client.models.generate_content_stream(model=model, contents=contents, config=gen_cfg))
        first = next(it, None)
        return first, it
    except Exception as e:
        msg = str(e)
        if "404" in msg or "NOT_FOUND" in msg:
            raise
        # Retry without thinking_config if the model rejects it (e.g., 400 INVALID_ARGUMENT)
        if getattr(gen_cfg, "thinking_config", None) is not None and (
            "thinking" in msg.lower() or "400" in msg or "INVALID_ARGUMENT" in msg
        ):
            fallback_cfg = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=cfg["temperature"],
                tools=tools,
            )
            it = iter(client.models.generate_content_stream(model=model, contents=contents, config=fallback_cfg))
            first = next(it, None)
            return first, it
        raise


def _format_passage_label(c: dict) -> str:
    if c.get("source_type") == "link":
        title = c.get("title")
        return f"Link: {title} ({c['doc']})" if title and title != c["doc"] else f"Link: {c['doc']}"
    if c.get("source_type") == "image":
        title = c.get("title")
        return f"Image: {title} ({c['doc']})" if title and title != c["doc"] else f"Image: {c['doc']}"
    return f"{c['doc']}{', page ' + str(c['page']) if c.get('page') else ''}"


SYSTEM_PROMPT_URL_CONTEXT = (
    "You answer questions accurately using the web page URLs provided via the URL context tool. "
    "Cite the provided URL(s) cleanly using [1] (or [1], [2] for multiple URLs). "
    "If the page cannot be read or lacks the answer, say so clearly and do not guess."
)


def stream_answer(
    client,
    cfg: dict,
    question: str,
    passages: list[dict],
    history: list[dict],
    mode_type: str = "docs",
    search_query: str | None = None,
    grounding_state: dict | None = None,
    on_retry=None,
    on_stream_ready=None,
    url_context_urls: list[str] | None = None,
    image_parts: list[tuple[bytes, str, str]] | None = None,
):
    convo = "\n".join(f"{m['role']}: {m['content'][:700]}" for m in history[-6:]) or "(none)"
    use_web = mode_type in ("web", "combined")
    use_url_context = mode_type == "url_context"

    if use_url_context:
        sys_inst = SYSTEM_PROMPT_URL_CONTEXT
        url_lines = "\n".join(f"[{idx}] {u}" for idx, u in enumerate(url_context_urls or [], 1))
        text_prompt = f"Reference URL(s):\n{url_lines}\n\nConversation so far:\n{convo}\n\nQuestion: {question}"
    elif mode_type == "web":
        sys_inst = SYSTEM_PROMPT_WEB
        q_block = (
            f"Standalone search query: {search_query}\nUser question: {question}"
            if search_query and search_query.strip().lower() != question.strip().lower()
            else f"Question: {question}"
        )
        text_prompt = f"Conversation so far:\n{convo}\n\n{q_block}"
    elif mode_type == "combined":
        sys_inst = SYSTEM_PROMPT_COMBINED
        ctx = "\n\n".join(
            f"[{n}] ({_format_passage_label(c)})\n{c['text']}"
            for n, c in enumerate(passages, 1)
        )
        q_block = (
            f"Standalone search query: {search_query}\nUser question: {question}"
            if search_query and search_query.strip().lower() != question.strip().lower()
            else f"Question: {question}"
        )
        text_prompt = f"Document context passages:\n{ctx}\n\nConversation so far:\n{convo}\n\n{q_block}"
    else:
        sys_inst = SYSTEM_PROMPT
        ctx = "\n\n".join(
            f"[{n}] ({_format_passage_label(c)})\n{c['text']}"
            for n, c in enumerate(passages, 1)
        )
        text_prompt = f"Context passages:\n{ctx}\n\nConversation so far:\n{convo}\n\nQuestion: {question}"

    if image_parts:
        img_note = "\n\nAttached original image(s) for visual inspection: " + ", ".join(lbl for _, _, lbl in image_parts)
        contents = [text_prompt + img_note] + [
            types.Part.from_bytes(data=img_b, mime_type=img_mime)
            for img_b, img_mime, _ in image_parts
        ]
    else:
        contents = text_prompt

    candidates = _model_candidates(cfg["model"], cfg.get("avail_models"))
    last_err = None
    first_part, stream_iter, used_model = None, None, cfg["model"]

    for cand in candidates[:3]:
        try:
            first_part, stream_iter = with_retry(
                lambda m=cand: _open_stream(
                    client,
                    m,
                    contents,
                    cfg,
                    system_instruction=sys_inst,
                    use_web=use_web,
                    use_url_context=use_url_context,
                ),
                tries=4,
                on_retry=on_retry,
            )
            used_model = cand
            break
        except Exception as e:
            last_err = e
            msg = str(e)
            if _is_non_retryable_error(e) and "404" not in msg and "NOT_FOUND" not in msg:
                raise
            logger.warning("Model %s failed (%s); trying next fallback model if available.", cand, e)
            continue

    if stream_iter is None:
        raise last_err or RuntimeError("No available Gemini generation model responded.")

    if on_stream_ready is not None:
        try:
            on_stream_ready()
        except Exception:
            pass

    cfg["_used_model"] = used_model
    cfg["_fallback_used"] = used_model if used_model != cfg["model"] else None
    yielded = False
    if first_part is not None:
        _collect_grounding(first_part, grounding_state)
        txt = getattr(first_part, "text", None)
        if txt:
            yielded = True
            yield txt
    for part in stream_iter:
        _collect_grounding(part, grounding_state)
        txt = getattr(part, "text", None)
        if txt:
            yielded = True
            yield txt
    if not yielded:
        yield "No response text was returned by the model. Please try rephrasing or switching models."


# --------------------------------------------------------------------------
# UI Components
# --------------------------------------------------------------------------

def _compute_source_mode(sources: list[dict], ran_web: bool = False) -> str:
    has_doc = any(s.get("type", "document") == "document" for s in sources)
    has_img = any(s.get("type") == "image" for s in sources)
    has_link = any(s.get("type") == "link" for s in sources)
    has_web = any(s.get("type") == "web" for s in sources) or (ran_web and not has_doc and not has_link and not has_img)
    parts = [
        label
        for cond, label in ((has_doc, "Documents"), (has_img, "Images"), (has_link, "Links"), (has_web, "Web"))
        if cond
    ]
    return " + ".join(parts) if parts else "Documents"


def _render_answer_badge(source_mode: str | None) -> None:
    if not source_mode:
        return
    cls = "fo-answer-badge"
    if source_mode == "Web":
        cls += " fo-answer-badge-web"
    elif "+" in source_mode or source_mode in ("Links", "Images"):
        cls += " fo-answer-badge-mix"
    st.markdown(
        f'<div class="{cls}">Answered from: {html.escape(source_mode)}</div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Retrieved Sources ({len(sources)})", expanded=False):
        for s in sources:
            src_type = s.get("type", "document")
            if src_type == "web":
                title = html.escape(s.get("title") or s.get("url") or "Web result")
                raw_url = (s.get("url") or "").strip()
                safe_url = html.escape(raw_url, quote=True)
                snippet = html.escape((s.get("text") or "").replace("\n", " ")[:450])
                more = "..." if len(s.get("text") or "") > 450 else ""
                name_html = (
                    f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">{title}</a>'
                    if safe_url
                    else title
                )
                url_html = f'<div class="src-url">{safe_url}</div>' if safe_url else ""
                text_html = f'<div class="src-text">{snippet}{more}</div>' if snippet else ""
                st.markdown(
                    f'<div class="src-card">'
                    f'<div class="src-top"><span class="src-id">{s["n"]}</span>'
                    f'<span class="src-type src-type-web">Web</span>'
                    f'<span class="src-name">{name_html}</span></div>'
                    f'{url_html}'
                    f'{text_html}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            elif src_type == "link":
                pct = int(round(max(0.0, min(1.0, s.get("score", 0.0))) * 100))
                raw_url = (s.get("url") or s.get("doc") or "").strip()
                safe_url = html.escape(raw_url, quote=True)
                title = html.escape(s.get("title") or raw_url or "Link")
                name_html = (
                    f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">{title}</a>'
                    if safe_url
                    else title
                )
                url_html = f'<div class="src-url">{safe_url}</div>' if safe_url else ""
                body = html.escape(s["text"][:850].replace("\n", " "))
                more = "..." if len(s["text"]) > 850 else ""
                st.markdown(
                    f'<div class="src-card">'
                    f'<div class="src-top"><span class="src-id">{s["n"]}</span>'
                    f'<span class="src-type src-type-link">Link</span>'
                    f'<span class="src-name">{name_html}</span>'
                    f'<span class="src-score">{pct}% match</span></div>'
                    f'{url_html}'
                    f'<div class="src-bar"><div style="width:{pct}%"></div></div>'
                    f'<div class="src-text">{body}{more}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            elif src_type == "image":
                pct = int(round(max(0.0, min(1.0, s.get("score", 0.0))) * 100))
                raw_url = (s.get("url") or "").strip()
                safe_url = html.escape(raw_url, quote=True)
                title = html.escape(s.get("title") or s.get("doc") or "Image")
                name_html = (
                    f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">{title}</a>'
                    if safe_url
                    else title
                )
                url_html = f'<div class="src-url">{safe_url}</div>' if safe_url else ""
                body = html.escape(s["text"][:850].replace("\n", " "))
                more = "..." if len(s["text"]) > 850 else ""
                st.markdown(
                    f'<div class="src-card">'
                    f'<div class="src-top"><span class="src-id">{s["n"]}</span>'
                    f'<span class="src-type src-type-image">Image</span>'
                    f'<span class="src-name">{name_html}</span>'
                    f'<span class="src-score">{pct}% match</span></div>'
                    f'{url_html}'
                    f'<div class="src-bar"><div style="width:{pct}%"></div></div>'
                    f'<div class="src-text">{body}{more}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                pct = int(round(max(0.0, min(1.0, s.get("score", 0.0))) * 100))
                loc = html.escape(s["doc"]) + (f" · Page {s['page']}" if s.get("page") else "")
                body = html.escape(s["text"][:850].replace("\n", " "))
                more = "..." if len(s["text"]) > 850 else ""
                st.markdown(
                    f'<div class="src-card">'
                    f'<div class="src-top"><span class="src-id">{s["n"]}</span>'
                    f'<span class="src-type">Document</span>'
                    f'<span class="src-name">{loc}</span>'
                    f'<span class="src-score">{pct}% match</span></div>'
                    f'<div class="src-bar"><div style="width:{pct}%"></div></div>'
                    f'<div class="src-text">{body}{more}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


def transcript_markdown() -> str:
    lines = ["# Folio Conversation", ""]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else "Folio"
        lines.append(f"### {who}")
        if m["role"] == "assistant" and m.get("source_mode"):
            lines.append(f"*Answered from: {m['source_mode']}*")
        if m["role"] == "assistant" and m.get("fallback_note"):
            lines.append(f"*{m['fallback_note']}*")
        lines += ["", m["content"], ""]
        if m.get("sources"):
            lines.append("**Sources:**")
            for s in m["sources"]:
                stype = s.get("type", "document")
                if stype == "web":
                    title = s.get("title") or s.get("url") or "Web result"
                    url = s.get("url") or ""
                    if url:
                        lines.append(f"- [{s['n']}] [Web] [{title}]({url}) — {url}")
                    else:
                        lines.append(f"- [{s['n']}] [Web] {title}")
                elif stype == "link":
                    title = s.get("title") or s.get("url") or s.get("doc") or "Link"
                    url = s.get("url") or s.get("doc") or ""
                    pct = int(round(s.get("score", 0.0) * 100))
                    if url:
                        lines.append(f"- [{s['n']}] [Link] [{title}]({url}) — {url} ({pct}%)")
                    else:
                        lines.append(f"- [{s['n']}] [Link] {title} ({pct}%)")
                elif stype == "image":
                    title = s.get("title") or s.get("doc") or "Image"
                    url = s.get("url") or ""
                    pct = int(round(s.get("score", 0.0) * 100))
                    desc = (s.get("text") or "").replace("\n", " ").strip()
                    if url:
                        lines.append(f"- [{s['n']}] [Image] [{title}]({url}) — {url} ({pct}%)")
                    else:
                        lines.append(f"- [{s['n']}] [Image] {title} ({pct}%)")
                    if desc:
                        lines.append(f"  > {desc[:400]}")
                else:
                    loc = s["doc"] + (f", page {s['page']}" if s.get("page") else "")
                    lines.append(f"- [{s['n']}] [Document] {loc} ({int(round(s.get('score', 0.0) * 100))}%)")
            lines.append("")
    return "\n".join(lines)


def sidebar(api_key: str) -> dict:
    with st.sidebar:
        st.markdown(
            '<div class="fo-brand-wrap">'
            '<div class="fo-logo">F</div>'
            '<div><div class="fo-brand">Folio</div></div>'
            '</div>'
            '<div class="fo-brand-sub">Document &amp; Web RAG Workspace</div>',
            unsafe_allow_html=True,
        )

        # Web Search Controls
        st.markdown('<div class="fo-side-title">Search Sources</div>', unsafe_allow_html=True)
        search_web = st.toggle(
            "Search the web",
            key="search_web",
            help="Use Gemini Google Search grounding when answering questions.",
        )
        search_mode = st.radio(
            "Search mode",
            WEB_MODES,
            key="search_mode",
            disabled=not search_web,
        )
        effective_mode = search_mode if search_web else "Documents only"
        if not search_web:
            st.caption("Web search is off (using Documents only).")

        avail_gen, avail_emb = get_discovered_models(api_key)

        # Performance & Model Settings
        with st.expander("Engine & Model Settings", expanded=False):
            gen_options = avail_gen + ["Custom"]
            model_choice = st.selectbox("Answer model", gen_options, index=0, key="sel_answer_model")
            model = (
                st.text_input("Custom answer model", value=avail_gen[0], key="txt_custom_model")
                if model_choice == "Custom"
                else model_choice
            )

            emb_options = avail_emb + ["Custom"]
            embed_choice = st.selectbox("Embedding model", emb_options, index=0, key="sel_embed_model")
            embed_model = (
                st.text_input("Custom embedding model", value=avail_emb[0], key="txt_custom_embed")
                if embed_choice == "Custom"
                else embed_choice
            )

            if st.button("Refresh available models", icon=":material/sync:", key="btn_refresh_models"):
                get_discovered_models(api_key, force_refresh=True)
                st.rerun()

            speed_mode = st.select_slider(
                "Response speed",
                options=["Instant", "Balanced", "Deep"],
                value="Instant",
                help="Instant minimizes thinking latency on Flash models for sub-second streaming.",
            )
            workers = st.slider("Parallel worker threads", 2, 12, 6, 1)
            top_k = st.slider("Passages per answer", 1, 12, 5)
            min_score = st.slider("Minimum match threshold", 0.0, 0.8, 0.25, 0.05)
            temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
            chunk = st.slider("Passage length (chars)", 400, 2000, 1000, 100)
            overlap = st.slider("Passage overlap (chars)", 0, 400, 150, 25)
            followups = st.toggle("Parallel follow-up rewrite", value=True)
            show_sources = st.toggle("Show retrieved source cards", value=True)

        # Document Library
        st.markdown('<div class="fo-side-title">Document Library</div>', unsafe_allow_html=True)
        files = st.file_uploader(
            "Upload PDF, DOCX, TXT, MD, or Images",
            type=UPLOAD_FILE_TYPES,
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
            label_visibility="collapsed",
        )
        st.caption(
            f"Limits: max {MAX_FILES_PER_SESSION} files/session · {MAX_UPLOAD_MB} MB/doc · {MAX_IMAGE_MB} MB/image"
        )

        cfg = {
            "key": api_key,
            "model": model.strip(),
            "embed_model": embed_model.strip(),
            "avail_models": avail_gen,
            "avail_embed_models": avail_emb,
            "speed_mode": speed_mode,
            "workers": workers,
            "top_k": top_k,
            "min_score": min_score,
            "temperature": temperature,
            "chunk": chunk,
            "overlap": min(overlap, chunk // 2),
            "followups": followups,
            "show_sources": show_sources,
            "scope_doc": st.session_state.scope_doc,
            "search_web": search_web,
            "search_mode": effective_mode,
        }

        if st.button(
            f"Index {len(files)} file(s)" if files else "Index selected files",
            type="primary",
            icon=":material/bolt:",
            disabled=not files,
            key="btn_index_sidebar",
        ):
            items = [(f.name, f.getvalue()) for f in files]
            if ingest_items(get_client(api_key), items, cfg):
                st.rerun()

        # Add a link section
        st.markdown('<div class="fo-side-title">Add a link</div>', unsafe_allow_html=True)
        if st.session_state.clear_link_input:
            st.session_state.link_url_input = ""
            st.session_state.clear_link_input = False
        link_url = st.text_input(
            "Page URL",
            placeholder="https://example.com/article",
            key="link_url_input",
            label_visibility="collapsed",
        )
        st.caption(
            f"Limits: max {MAX_LINKS_PER_SESSION} links/session · {MAX_LINK_BYTES // (1024 * 1024)} MB/page"
        )
        if st.button(
            "Add link",
            icon=":material/add_link:",
            disabled=not link_url.strip(),
            key="btn_add_link",
        ):
            with st.spinner("Fetching and indexing link..."):
                ok, msg = ingest_link(get_client(api_key), link_url, cfg)
            st.session_state.link_feedback = ("ok" if ok else "err", msg)
            if ok:
                st.session_state.clear_link_input = True
                st.rerun()
        feedback = st.session_state.pop("link_feedback", None)
        if feedback:
            kind, msg = feedback
            if kind == "ok":
                st.success(msg)
            else:
                st.warning(msg)

        if len(st.session_state.docs) > 1:
            doc_names = ["All documents"] + [d["name"] for d in st.session_state.docs.values()]
            if st.session_state.scope_doc not in doc_names:
                st.session_state.scope_doc = "All documents"
            cfg["scope_doc"] = st.selectbox(
                "Search scope",
                doc_names,
                index=doc_names.index(st.session_state.scope_doc),
                key="scope_select",
            )
            st.session_state.scope_doc = cfg["scope_doc"]

        for doc_id, d in list(st.session_state.docs.items()):
            col_info, col_rm = st.columns([5, 1.3], gap="small")
            with col_info:
                if d.get("source_type") == "image":
                    label = html.escape(d.get("title") or d.get("domain") or d["name"])
                    sub = html.escape(d.get("domain") or d.get("mime_type") or "Image")
                    thumb = d.get("thumb_uri") or ""
                    thumb_html = f'<img class="fo-thumb" src="{thumb}" alt="thumbnail">' if thumb else ""
                    safe_url = html.escape(d.get("url") or "", quote=True)
                    title_html = (
                        f'<b><a href="{safe_url}" target="_blank" rel="noopener noreferrer">{label}</a></b>'
                        if safe_url
                        else f'<b>{label}</b>'
                    )
                    st.markdown(
                        f'<div class="fo-doc">'
                        f'<div class="fo-doc-row">{thumb_html}<span class="fo-ext">IMAGE</span>'
                        f'{title_html}</div>'
                        f'<div class="fo-doc-meta">{sub} · {d["passages"]} passages · {d["seconds"]}s</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                elif d.get("source_type") == "link":
                    label = html.escape(d.get("title") or d.get("domain") or d["name"])
                    domain = html.escape(d.get("domain") or "")
                    trunc = " · truncated" if d.get("truncated") else ""
                    safe_url = html.escape(d.get("url") or d["name"], quote=True)
                    st.markdown(
                        f'<div class="fo-doc">'
                        f'<div class="fo-doc-row"><span class="fo-ext">LINK</span>'
                        f'<b><a href="{safe_url}" target="_blank" rel="noopener noreferrer">{label}</a></b></div>'
                        f'<div class="fo-doc-meta">{domain} · {d["passages"]} passages · {d["seconds"]}s{trunc}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    pages = f"{d['pages']}p · " if d["pages"] > 1 else ""
                    st.markdown(
                        f'<div class="fo-doc">'
                        f'<div class="fo-doc-row"><span class="fo-ext">{html.escape(d["ext"])}</span>'
                        f'<b>{html.escape(d["name"])}</b></div>'
                        f'<div class="fo-doc-meta">{pages}{d["passages"]} passages · {d["seconds"]}s</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            with col_rm:
                st.button(
                    "",
                    key=f"rm_{doc_id}",
                    on_click=remove_doc,
                    args=(doc_id,),
                    icon=":material/delete:",
                    help=f"Remove {d['name']}",
                )

        if len(st.session_state.docs) > 1:
            if st.button("Clear all documents", icon=":material/delete_sweep:", key="btn_clear_docs"):
                clear_library()
                st.rerun()

        # Conversation Controls
        st.markdown('<div class="fo-side-title">Conversation</div>', unsafe_allow_html=True)
        st.caption(
            f"Session usage: {st.session_state.question_count}/{MAX_QUESTIONS_PER_SESSION} questions · "
            f"{st.session_state.session_files_count}/{MAX_FILES_PER_SESSION} files · "
            f"{st.session_state.session_links_count}/{MAX_LINKS_PER_SESSION} links · "
            f"{st.session_state.session_images_count}/{MAX_IMAGES_PER_SESSION} images"
        )
        if st.session_state.messages:
            st.download_button(
                "Export Markdown",
                transcript_markdown(),
                file_name="folio-conversation.md",
                mime="text/markdown",
                icon=":material/download:",
            )
            st.download_button(
                "Export JSON",
                json.dumps(st.session_state.messages, indent=2),
                file_name="folio-conversation.json",
                mime="application/json",
                icon=":material/code:",
            )
            if st.button("Clear conversation", icon=":material/restart_alt:", key="btn_clear_chat"):
                st.session_state.messages = []
                st.rerun()
        else:
            st.caption("Ask a question to start a conversation.")

        # Theme Switcher
        st.markdown('<div class="fo-side-title">Appearance</div>', unsafe_allow_html=True)
        st.radio(
            "Theme",
            list(THEMES),
            key="theme",
            horizontal=True,
            label_visibility="collapsed",
        )
    return cfg


def header(cfg: dict) -> None:
    docs = len(st.session_state.docs)
    passages = len(st.session_state.chunks)
    scope_label = "All docs" if cfg["scope_doc"] == "All documents" else cfg["scope_doc"]
    st.markdown(
        '<div class="fo-hero">'
        '<div class="fo-hero-top">'
        '<div>'
        '<h1 class="fo-title">Folio</h1>'
        '<p class="fo-sub">Multi-threaded document &amp; web intelligence with hybrid retrieval, '
        'Google Search grounding, live streaming, and verifiable citations.</p>'
        '</div>'
        f'<div class="fo-badge-live"><span class="fo-dot"></span>{html.escape(cfg["speed_mode"])} · {cfg["workers"]} Threads</div>'
        '</div>'
        '<div class="fo-stats">'
        f'<div class="fo-stat"><b>{docs}</b><span>Documents &amp; Links</span></div>'
        f'<div class="fo-stat"><b>{passages}</b><span>Indexed passages</span></div>'
        f'<div class="fo-stat"><b>{html.escape(cfg["model"] or "unset")}</b><span>Answer model</span></div>'
        f'<div class="fo-stat"><b>{html.escape(scope_label)}</b><span>Search scope</span></div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def empty_state(cfg: dict) -> None:
    web_enabled = cfg["search_mode"] != "Documents only"
    heading = "Ask anything or add documents" if web_enabled else "Add documents to start querying"
    intro = (
        "Ask a question below right away using live web search, drop PDF, DOCX, TXT, MD, or image files "
        "(PNG/JPG/WebP) below or in the sidebar, or paste a page or image URL under <b>Add a link</b>."
        if web_enabled
        else "Drop PDF, DOCX, TXT, MD, or image files below or in the sidebar, or paste a page or image URL under "
        "<b>Add a link</b>. Folio extracts and embeds your passages concurrently for instant search."
    )
    st.markdown(
        '<div class="fo-empty">'
        f'<h3>{heading}</h3>'
        f'<p>{intro}</p>'
        '<div class="fo-feature-grid">'
        '<div class="fo-feature"><b>Parallel Indexing</b><span>Multi-threaded parsing &amp; batch embeddings with smart retries.</span></div>'
        '<div class="fo-feature"><b>Hybrid + Web Search</b><span>Blends document vector retrieval with Google Search grounding.</span></div>'
        '<div class="fo-feature"><b>Grounded Citations</b><span>Every answer links directly to scored passages and web sources.</span></div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    col_up, col_demo = st.columns([2.2, 1], gap="medium")
    with col_up:
        main_files = st.file_uploader(
            "Quick upload",
            type=UPLOAD_FILE_TYPES,
            accept_multiple_files=True,
            key=f"main_uploader_{st.session_state.uploader_key}",
            label_visibility="collapsed",
        )
        if main_files:
            if st.button(
                f"Index {len(main_files)} uploaded file(s)",
                type="primary",
                icon=":material/bolt:",
                use_container_width=True,
                key="btn_index_main",
            ):
                items = [(f.name, f.getvalue()) for f in main_files]
                if ingest_items(get_client(cfg["key"]), items, cfg):
                    st.rerun()
    with col_demo:
        st.markdown("<div style='height: 0.35rem'></div>", unsafe_allow_html=True)
        if st.button(
            "Load sample guide",
            icon=":material/auto_stories:",
            use_container_width=True,
            key="btn_load_sample",
            help="Loads a built-in architecture guide so you can test document Q&A immediately.",
        ):
            items = [(SAMPLE_DOC_NAME, SAMPLE_DOC_CONTENT.encode("utf-8"))]
            if ingest_items(get_client(cfg["key"]), items, cfg):
                st.rerun()


SUGGESTIONS = [
    "Summarize the main points with citations",
    "List key terms, concepts, and definitions",
    "What conclusions or recommendations are given?",
]

WEB_SUGGESTIONS = [
    "What are the latest Python 3.13 features?",
    "Compare vector search and BM25 hybrid retrieval",
    "What is Streamlit Community Cloud?",
]


def _queue_prompt(text: str) -> None:
    st.session_state.pending_prompt = text


def _render_missing_key_notice() -> None:
    st.markdown(
        '<div class="fo-hero">'
        '<div class="fo-hero-top">'
        '<div>'
        '<h1 class="fo-title">Folio</h1>'
        '<p class="fo-sub">Document &amp; Web Q&amp;A powered by Gemini.</p>'
        '</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.error("The app owner has not configured GEMINI_API_KEY")
    st.markdown(
        """
**Administrator setup steps:**

1. **Local (Streamlit secrets):** Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
2. **Local (`.env` or environment variable):** Create a `.env` file with `GEMINI_API_KEY=your_key_here`, or export `GEMINI_API_KEY` in your shell before running `streamlit run app.py`.
3. **Streamlit Community Cloud:** Open your app **Settings → Secrets** and add `GEMINI_API_KEY = "your_key_here"`.
        """
    )


_PROMPT_URL_RE = re.compile(r"(?:https?|file|ftp)://[^\s<>\"']+", re.IGNORECASE)
_LINK_REF_RE = re.compile(
    r"\b(?:the|this|that|above|added)\s+links?\b|\b(?:on|in|from|summarize|read|check)\s+the\s+link\b",
    re.IGNORECASE,
)


def _extract_urls_from_prompt(prompt: str) -> list[str]:
    urls: list[str] = []
    for raw in _PROMPT_URL_RE.findall(prompt or ""):
        cleaned = raw.rstrip(".,;:!?)]}\"'")
        if cleaned and cleaned not in urls:
            urls.append(cleaned)
    return urls


def _prompt_refers_to_link(prompt: str) -> bool:
    return bool(_LINK_REF_RE.search(prompt or ""))


def _run_turn(client, cfg: dict, history: list[dict], prompt: str) -> tuple[str, list[dict], str, str | None, str | None, str | None, bool]:
    """Execute link auto-ingestion, retrieval, and/or web search for one user question."""
    t_total = time.perf_counter()
    effective_mode = cfg["search_mode"]
    retry_slot = st.empty()

    def _on_retry(attempt: int, tries: int, delay: float, exc: Exception) -> None:
        retry_slot.caption(f"Service is busy, retrying... (attempt {attempt + 1}/{tries})")

    def _clear_retry() -> None:
        retry_slot.empty()

    try:
        cfg["_fallback_used"] = None
        urls_in_prompt = _extract_urls_from_prompt(prompt)
        direct_url_fallback: list[str] = []
        link_notices: list[str] = []
        effective_prompt = prompt

        # 1. Auto-fetch and index any URLs pasted directly in the chat message
        if urls_in_prompt:
            remaining_text = _PROMPT_URL_RE.sub("", prompt).strip(" \t\r\n.,:;!?-")
            if not remaining_text:
                effective_prompt = "Summarize the main points of the provided link with citations."

            for raw_u in urls_in_prompt:
                try:
                    norm_u, _ = validate_public_url(raw_u)
                except ValueError as ve:
                    err_msg = str(ve)
                    st.warning(err_msg)
                    return err_msg, [], "", None, None, None, False

                if not _url_already_indexed(norm_u):
                    with st.status(f"Fetching {norm_u}...", expanded=False) as link_st:
                        ok, link_msg = ingest_link(client, norm_u, cfg)
                        if ok:
                            link_st.update(label=link_msg, state="complete")
                            link_notices.append(link_msg)
                        elif "not allowed" in link_msg.lower() or "only http" in link_msg.lower() or "session link limit" in link_msg.lower():
                            link_st.update(label=link_msg, state="error")
                            st.warning(link_msg)
                            return link_msg, [], "", None, None, None, False
                        else:
                            link_st.update(label="Using Gemini URL context for this link...", state="complete")
                            direct_url_fallback.append(norm_u)

        # 2. If user refers to "the link" when no links are indexed and no URL was pasted
        has_indexed_links = any(
            d.get("source_type") == "link" or bool(d.get("url"))
            for d in st.session_state.docs.values()
        )
        if not urls_in_prompt and not has_indexed_links and _prompt_refers_to_link(prompt):
            answer = "I don't have a link yet. Paste a URL in the chat or use Add a link in the sidebar."
            st.markdown(answer)
            return answer, [], "", None, None, None, False

        # 3. Direct UrlContext answer if pasted URL(s) could not be scraped/indexed locally
        if direct_url_fallback:
            grounding_state: dict = {}
            answer = str(
                st.write_stream(
                    stream_answer(
                        client,
                        cfg,
                        effective_prompt,
                        [],
                        history,
                        mode_type="url_context",
                        url_context_urls=direct_url_fallback,
                        grounding_state=grounding_state,
                        on_retry=_on_retry,
                        on_stream_ready=_clear_retry,
                    )
                )
                or ""
            )
            sources = [
                {
                    "n": idx,
                    "type": "link",
                    "doc": u,
                    "title": urlsplit(u).netloc or u,
                    "url": u,
                    "score": 1.0,
                    "text": "Read directly via Gemini URL Context.",
                }
                for idx, u in enumerate(direct_url_fallback, 1)
            ]
            total_sec = time.perf_counter() - t_total
            used = cfg.get("_used_model") or cfg["model"]
            fallback_used = cfg.get("_fallback_used")
            fallback_note = f"Answered with fallback model: {fallback_used}" if fallback_used else None
            meta_text = f"{used} · {len(sources)} sources · total {total_sec:.2f}s"
            return answer, sources, meta_text, "Links", " | ".join(link_notices) or None, fallback_note, True

        has_docs = bool(st.session_state.docs)
        search_docs = has_docs and effective_mode in ("Documents first, web as fallback", "Documents + web", "Documents only")

        status_label = "Searching documents & links..." if search_docs else "Preparing search query..."
        with st.status(status_label, expanded=False) as status:
            hits, search_query, search_sec = retrieve_parallel(
                client,
                cfg,
                history,
                effective_prompt,
                search_docs=search_docs,
                on_retry=_on_retry,
            )
            _clear_retry()
            if search_docs:
                if hits:
                    status.update(label=f"Matched {len(hits)} passages in {int(search_sec * 1000)}ms", state="complete")
                else:
                    lbl = "No document/link matches; switching to web search" if effective_mode != "Documents only" else "No matching passages above threshold"
                    status.update(label=lbl, state="complete")
            else:
                status.update(label="Searching the web with Google Search...", state="complete")

        doc_passages = [st.session_state.chunks[i] for i, _ in hits]
        doc_sources: list[dict] = []
        image_parts: list[tuple[bytes, str, str]] = []
        seen_img_ids: set[str] = set()
        for n, (c, (_, s)) in enumerate(zip(doc_passages, hits), 1):
            stype = c.get("source_type", "document")
            if stype == "image":
                doc_sources.append(
                    {
                        "n": n,
                        "type": "image",
                        "doc": c["doc"],
                        "title": c.get("title") or c["doc"],
                        "url": c.get("url") or "",
                        "mime_type": c.get("mime_type") or "",
                        "score": s,
                        "text": c["text"],
                    }
                )
                did = c.get("doc_id")
                if did and did not in seen_img_ids and len(image_parts) < 3:
                    d_entry = st.session_state.docs.get(did)
                    if d_entry and d_entry.get("image_bytes") and d_entry.get("mime_type"):
                        seen_img_ids.add(did)
                        image_parts.append(
                            (d_entry["image_bytes"], d_entry["mime_type"], d_entry.get("title") or d_entry["name"])
                        )
            elif stype == "link":
                doc_sources.append(
                    {
                        "n": n,
                        "type": "link",
                        "doc": c["doc"],
                        "title": c.get("title") or c["doc"],
                        "url": c["doc"],
                        "score": s,
                        "text": c["text"],
                    }
                )
            else:
                doc_sources.append(
                    {
                        "n": n,
                        "type": "document",
                        "doc": c["doc"],
                        "page": c.get("page"),
                        "score": s,
                        "text": c["text"],
                    }
                )

        grounding_state = {}
        sources: list[dict] = []
        source_mode: str | None = None
        notice: str | None = " | ".join(link_notices) if link_notices else None
        answer = ""

        if effective_mode == "Documents only":
            if not doc_passages:
                answer = (
                    "No passages in your documents or links matched closely enough. "
                    "Try rephrasing your question, lowering **Minimum match threshold** in Engine & Model Settings, "
                    "or enabling **Search the web**."
                )
                st.markdown(answer)
                source_mode = "Documents"
                meta_text = f"0 matches · {int(search_sec * 1000)}ms search"
                return answer, [], meta_text, source_mode, notice, None, True
            answer = str(
                st.write_stream(
                    stream_answer(
                        client,
                        cfg,
                        effective_prompt,
                        doc_passages,
                        history,
                        mode_type="docs",
                        on_retry=_on_retry,
                        on_stream_ready=_clear_retry,
                        image_parts=image_parts,
                    )
                )
                or ""
            )
            sources = doc_sources
            source_mode = _compute_source_mode(sources, ran_web=False)

        elif effective_mode == "Documents first, web as fallback":
            if doc_passages:
                answer = str(
                    st.write_stream(
                        stream_answer(
                            client,
                            cfg,
                            effective_prompt,
                            doc_passages,
                            history,
                            mode_type="docs",
                            on_retry=_on_retry,
                            on_stream_ready=_clear_retry,
                            image_parts=image_parts,
                        )
                    )
                    or ""
                )
                sources = doc_sources
                source_mode = _compute_source_mode(sources, ran_web=False)
            else:
                try:
                    answer = str(
                        st.write_stream(
                            stream_answer(
                                client,
                                cfg,
                                effective_prompt,
                                [],
                                history,
                                mode_type="web",
                                search_query=search_query,
                                grounding_state=grounding_state,
                                on_retry=_on_retry,
                                on_stream_ready=_clear_retry,
                            )
                        )
                        or ""
                    )
                    web_sources, chunk_to_num = extract_web_sources(grounding_state, start_n=1)
                    answer = inject_web_citations(answer, grounding_state, chunk_to_num)
                    sources = web_sources
                    source_mode = _compute_source_mode(sources, ran_web=True)
                except Exception as web_err:
                    if _is_rate_or_auth_error(web_err) or _is_transient_error(web_err):
                        raise
                    logger.warning("Web search fallback failed: %s", web_err)
                    notice = "Web search is unavailable right now; fell back to documents-only mode."
                    st.info(notice)
                    answer = (
                        "Web search is currently unavailable, and no uploaded documents or links matched your question. "
                        "Please try again shortly or add relevant sources."
                    )
                    st.markdown(answer)
                    sources = []
                    source_mode = "Documents"

        else:  # "Documents + web"
            mode_type = "combined" if doc_passages else "web"
            try:
                answer = str(
                    st.write_stream(
                        stream_answer(
                            client,
                            cfg,
                            effective_prompt,
                            doc_passages,
                            history,
                            mode_type=mode_type,
                            search_query=search_query,
                            grounding_state=grounding_state,
                            on_retry=_on_retry,
                            on_stream_ready=_clear_retry,
                            image_parts=image_parts,
                        )
                    )
                    or ""
                )
                web_sources, chunk_to_num = extract_web_sources(grounding_state, start_n=len(doc_sources) + 1)
                answer = inject_web_citations(answer, grounding_state, chunk_to_num)
                sources = doc_sources + web_sources
                source_mode = _compute_source_mode(sources, ran_web=not doc_sources)
            except Exception as web_err:
                if not doc_passages and (_is_rate_or_auth_error(web_err) or _is_transient_error(web_err)):
                    raise
                if _is_rate_or_auth_error(web_err) and any(k in str(web_err) for k in ("401", "403", "API key", "API_KEY_INVALID")):
                    raise
                logger.warning("Combined web search failed, falling back to docs/links: %s", web_err)
                notice = (
                    "Web search is unavailable right now; answering from uploaded documents & links only."
                    if doc_passages
                    else "Web search is unavailable right now; fell back to documents-only mode."
                )
                st.info(notice)
                if doc_passages:
                    answer = str(
                        st.write_stream(
                            stream_answer(
                                client,
                                cfg,
                                effective_prompt,
                                doc_passages,
                                history,
                                mode_type="docs",
                                on_retry=_on_retry,
                                on_stream_ready=_clear_retry,
                                image_parts=image_parts,
                            )
                        )
                        or ""
                    )
                    sources = doc_sources
                    source_mode = _compute_source_mode(sources, ran_web=False)
                else:
                    answer = "Web search is currently unavailable, and no documents or links are indexed."
                    st.markdown(answer)
                    sources = []
                    source_mode = "Documents"

        total_sec = time.perf_counter() - t_total
        used = cfg.get("_used_model") or cfg["model"]
        fallback_used = cfg.get("_fallback_used")
        fallback_note = f"Answered with fallback model: {fallback_used}" if fallback_used else None
        meta_text = f"{used} · {len(sources)} sources · search {int(search_sec * 1000)}ms · total {total_sec:.2f}s"
        return answer, sources, meta_text, source_mode, notice, fallback_note, True
    finally:
        _clear_retry()


# --------------------------------------------------------------------------
# Main Application Loop
# --------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Folio · Document & Web RAG",
        page_icon=":material/menu_book:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    inject_css(st.session_state.theme)

    if genai is None:
        st.error("Missing dependency: `google-genai`. Run `pip install -r requirements.txt`.")
        st.stop()

    api_key = get_server_api_key()
    if not api_key:
        _render_missing_key_notice()
        st.stop()

    cfg = sidebar(api_key)
    header(cfg)

    has_docs = bool(st.session_state.docs)
    web_enabled = cfg["search_mode"] != "Documents only"
    limit_reached = st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION
    ready = (has_docs or web_enabled) and not limit_reached

    if not has_docs:
        empty_state(cfg)

    # Render conversation history
    for m in st.session_state.messages:
        avatar = ":material/person:" if m["role"] == "user" else ":material/auto_awesome:"
        with st.chat_message(m["role"], avatar=avatar):
            if m["role"] == "assistant":
                _render_answer_badge(m.get("source_mode"))
                if m.get("fallback_note"):
                    st.markdown(
                        f'<div class="fo-fallback-note">{html.escape(m["fallback_note"])}</div>',
                        unsafe_allow_html=True,
                    )
                if m.get("notice"):
                    st.info(m["notice"])
            if m.get("is_error"):
                st.error(m["content"])
            else:
                st.markdown(m["content"])
            if m.get("meta"):
                st.markdown(f'<div class="fo-msg-meta">{html.escape(m["meta"])}</div>', unsafe_allow_html=True)
            if m["role"] == "assistant" and cfg["show_sources"]:
                render_sources(m.get("sources") or [])

    if limit_reached:
        st.warning(
            f"Session limit of {MAX_QUESTIONS_PER_SESSION} questions reached. Refresh the page to start a new session."
        )

    # Regenerate last response button
    if (
        ready
        and st.session_state.messages
        and st.session_state.messages[-1]["role"] == "assistant"
        and len(st.session_state.messages) >= 2
    ):
        if st.button("Regenerate last answer", icon=":material/refresh:", key="btn_regen"):
            last_user = st.session_state.messages[-2]["content"]
            st.session_state.messages = st.session_state.messages[:-2]
            st.session_state.pending_prompt = last_user
            st.rerun()

    # Suggestion chips before first message
    if ready and not st.session_state.messages and not st.session_state.pending_prompt:
        chips = SUGGESTIONS if has_docs else WEB_SUGGESTIONS
        st.caption("Quick prompts")
        cols = st.columns(len(chips))
        for col, text in zip(cols, chips):
            col.button(
                text,
                key=f"sg_{text}",
                on_click=_queue_prompt,
                args=(text,),
                use_container_width=True,
            )

    placeholder = (
        "Ask about your documents or the web..."
        if web_enabled
        else "Ask anything about your documents..."
    )
    typed = st.chat_input(placeholder, disabled=not ready)
    if typed:
        st.session_state.pending_prompt = typed
        st.rerun()

    prompt = st.session_state.pending_prompt
    if not prompt:
        return
    st.session_state.pending_prompt = None

    if st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION:
        st.warning(f"Session limit of {MAX_QUESTIONS_PER_SESSION} questions reached.")
        return

    client = get_client(cfg["key"])
    history = list(st.session_state.messages)

    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    sources: list[dict] = []
    answer = ""
    meta_text = ""
    source_mode: str | None = None
    notice: str | None = None
    fallback_note: str | None = None
    is_error = False

    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        try:
            answer, sources, meta_text, source_mode, notice, fallback_note, counted = _run_turn(
                client, cfg, history, prompt
            )
            if counted:
                st.session_state.question_count += 1
            _render_answer_badge(source_mode)
            if fallback_note:
                st.markdown(
                    f'<div class="fo-fallback-note">{html.escape(fallback_note)}</div>',
                    unsafe_allow_html=True,
                )
            if meta_text:
                st.markdown(f'<div class="fo-msg-meta">{html.escape(meta_text)}</div>', unsafe_allow_html=True)
            if cfg["show_sources"]:
                render_sources(sources)
        except Exception as e:
            logger.exception("Gemini turn failed: %s", e)
            answer = explain(e)
            st.error(answer)
            sources = []
            source_mode = None
            is_error = True

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "meta": meta_text,
            "source_mode": source_mode,
            "notice": notice,
            "fallback_note": fallback_note,
            "is_error": is_error,
        }
    )
    st.rerun()


if __name__ == "__main__":
    main()
