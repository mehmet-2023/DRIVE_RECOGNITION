from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Test Süreci Tamamlandı",
    page_icon="⬛",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

    :root {
        --ink: #0a0a0a;
        --paper: #ffffff;
        --soft: #f3f3f0;
        --muted: #686868;
        --line: #0a0a0a;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp, div[data-testid="stAppViewContainer"] {
        background: var(--paper);
        color: var(--ink);
    }
    div[data-testid="stHeader"] { background: transparent; }
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"],
    div[data-testid="stSidebar"],
    div[data-testid="stSidebarCollapsedControl"],
    div[data-testid="stStatusWidget"],
    #MainMenu, footer { display: none !important; }

    .block-container {
        max-width: 880px;
        padding: 0 24px 72px;
    }

    .hero {
        background: var(--ink);
        color: var(--paper);
        padding: 56px 40px 48px;
        margin: 0 0 40px;
    }
    .hero-top {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 24px;
        margin-bottom: 40px;
    }
    .brand, .kicker {
        font-family: 'Space Mono', monospace;
        font-size: .68rem;
        letter-spacing: .2em;
        text-transform: uppercase;
    }
    .brand { color: #fff; font-weight: 700; }
    .kicker { color: #9a9a9a; }
    .hero h1 {
        font-family: 'Space Mono', monospace;
        color: #fff;
        font-size: clamp(2.2rem, 6vw, 4.2rem);
        line-height: .98;
        letter-spacing: -.06em;
        margin: 0 0 20px;
    }
    .hero p {
        color: #c9c9c9;
        font-size: 1rem;
        line-height: 1.6;
        max-width: 600px;
        margin: 0;
    }

    .notice {
        border: 1px solid var(--line);
        background: var(--soft);
        padding: 28px 28px 30px;
        margin: 0 0 32px;
    }
    .notice-label {
        font-family: 'Space Mono', monospace;
        font-size: .68rem;
        letter-spacing: .2em;
        text-transform: uppercase;
        color: var(--muted);
        display: block;
        margin-bottom: 12px;
    }
    .notice p {
        margin: 0 0 14px;
        font-size: .98rem;
        line-height: 1.65;
    }
    .notice p:last-child { margin-bottom: 0; }
    .notice strong { font-weight: 600; }

    .cta {
        display: block;
        border: 2px solid var(--ink);
        background: var(--ink);
        color: var(--paper) !important;
        padding: 26px 28px;
        margin: 0 0 40px;
        text-decoration: none !important;
        transition: background .15s ease, color .15s ease;
    }
    .cta:hover { background: var(--paper); color: var(--ink) !important; }
    .cta-label {
        font-family: 'Space Mono', monospace;
        font-size: .68rem;
        letter-spacing: .2em;
        text-transform: uppercase;
        opacity: .7;
        display: block;
        margin-bottom: 10px;
    }
    .cta-title {
        font-family: 'Space Mono', monospace;
        font-size: 1.25rem;
        letter-spacing: -.03em;
        display: block;
        margin-bottom: 6px;
    }
    .cta-url {
        font-size: .92rem;
        opacity: .8;
        word-break: break-all;
    }
    .cta:hover .cta-url { opacity: .9; }

    .footer {
        display: flex;
        justify-content: space-between;
        gap: 16px;
        border-top: 1px solid var(--line);
        padding-top: 20px;
        font-family: 'Space Mono', monospace;
        font-size: .7rem;
        letter-spacing: .06em;
        text-transform: uppercase;
        color: var(--muted);
    }

    @media (max-width: 700px) {
        .block-container { padding: 1.75rem 16px 56px; }
        .hero { padding: 36px 22px; margin-bottom: 28px; }
        .hero-top { flex-direction: column; gap: 10px; margin-bottom: 28px; }
        .notice, .cta { padding: 22px; }
        .footer { flex-direction: column; gap: 6px; }
    }
    </style>

    <div class="hero">
      <div class="hero-top">
        <span class="brand">BY OCAL</span>
        <span class="kicker">Drive Yüz Tanıma · Test Sürümü</span>
      </div>
      <h1>Test süreci<br>tamamlandı.</h1>
      <p>Bu uygulama yalnızca test amacıyla yayınlanmıştı ve test süreci artık sona erdi.</p>
    </div>

    <div class="notice">
      <span class="notice-label">Teşekkürler</span>
      <p>Test sürecinde uygulamayı kullanan, deneyen ve geri bildirim veren <strong>herkese teşekkür ederiz</strong>.</p>
      <p>Gösterdiğiniz ilgi bu projenin gelişmesinde çok değerliydi.</p>
    </div>

    <a class="cta" href="https://momenz.vercel.app" target="_blank" rel="noopener">
      <span class="cta-label">Yeni adres</span>
      <span class="cta-title">Dilediğiniz gibi, daha kaliteli kullanın →</span>
      <span class="cta-url">momenz.vercel.app</span>
    </a>

    <div class="footer">
      <span>BY OCAL</span>
      <span>Bu test sürümü devre dışı bırakıldı.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
