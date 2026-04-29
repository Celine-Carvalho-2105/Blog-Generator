"""
AI Research Blog Generator — app.py  v4 (Production)
══════════════════════════════════════════════════════
• 7-node LangGraph pipeline
• ArXiv paper grounding — real facts, no hallucinations
• Groq embeddings — zero local model downloads
• Images from Wikipedia/Wikimedia
• Dual output — Markdown + standalone HTML
• Smart token budgeting — no 413 errors
"""

import os
import time
import streamlit as st
from dotenv import load_dotenv
from pipeline import run_blog_pipeline

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Research Blog Generator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&family=Inter:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  .stApp { background: #07070f; color: #e2e2f0; }

  /* ── Hero ── */
  .hero-wrap { padding: 1.5rem 0 0.75rem 0; }
  .hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.9rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa 0%, #38bdf8 55%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.4rem;
  }
  .hero-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: #4b5563;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
  }
  .hero-desc {
    font-size: 0.9rem;
    color: #6b7280;
    max-width: 640px;
    line-height: 1.65;
    margin-bottom: 1.5rem;
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: #0c0c18 !important;
    border-right: 1px solid #1a1a2e;
  }
  .sidebar-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.62rem;
    color: #4b5563;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    margin: 1rem 0 0.3rem 0;
  }

  /* ── Pipeline steps ── */
  .pipeline-step {
    background: #0f0f1e;
    border: 1px solid #1a1a30;
    border-radius: 6px;
    padding: 0.5rem 0.8rem;
    margin: 0.22rem 0;
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    color: #374151;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    transition: all 0.2s ease;
  }
  .pipeline-step.active  { border-color: #7c3aed; color: #a78bfa; background: #13102a; box-shadow: 0 0 14px rgba(124,58,237,.18); }
  .pipeline-step.done    { border-color: #059669; color: #34d399; background: #0a1f16; }
  .pipeline-step.error   { border-color: #dc2626; color: #f87171; background: #1f0a0a; }
  .step-icon             { width: 14px; text-align: center; flex-shrink: 0; }

  /* ── Input ── */
  .stTextInput > div > div > input {
    background: #0f0f1e !important;
    border: 1px solid #252540 !important;
    color: #e2e2f0 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.92rem !important;
    border-radius: 8px !important;
    padding: 0.8rem 1rem !important;
    transition: border-color 0.2s !important;
  }
  .stTextInput > div > div > input:focus {
    border-color: #7c3aed !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,.12) !important;
  }
  .stTextInput > div > div > input::placeholder { color: #2d2d4a !important; }

  /* ── Buttons ── */
  .stButton > button {
    background: linear-gradient(135deg, #6d28d9, #1d4ed8) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.06em !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 700 !important;
    width: 100% !important;
    transition: all 0.2s !important;
  }
  .stButton > button:hover  { opacity: 0.85 !important; transform: translateY(-1px) !important; box-shadow: 0 6px 24px rgba(109,40,217,.4) !important; }
  .stButton > button:active { transform: translateY(0) !important; }

  /* ── Status bar ── */
  .status-bar {
    background: #0f0f1e;
    border: 1px solid #1a1a30;
    border-radius: 8px;
    padding: 0.7rem 1rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #a78bfa;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }

  /* ── Info cards ── */
  .info-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.65rem; margin-bottom: 1.5rem; }
  .info-card {
    background: #0f0f1e;
    border: 1px solid #1a1a30;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    text-align: center;
  }
  .info-card-val   { font-family: 'Syne', sans-serif; font-size: 1.35rem; font-weight: 800; color: #a78bfa; }
  .info-card-label { font-family: 'Space Mono', monospace; font-size: 0.58rem; color: #4b5563; text-transform: uppercase; letter-spacing: 0.1em; margin-top: 0.2rem; }

  /* ── Badges ── */
  .badge-row { display: flex; gap: 0.45rem; flex-wrap: wrap; margin-bottom: 1rem; }
  .badge     { display: inline-block; border-radius: 20px; padding: 0.18rem 0.7rem; font-family: 'Space Mono', monospace; font-size: 0.62rem; font-weight: 700; letter-spacing: 0.04em; }
  .badge-green  { background: #0a1f16; border: 1px solid #059669; color: #34d399; }
  .badge-blue   { background: #0a0f22; border: 1px solid #1d4ed8; color: #60a5fa; }
  .badge-purple { background: #130f28; border: 1px solid #6d28d9; color: #a78bfa; }
  .badge-orange { background: #1a0f00; border: 1px solid #d97706; color: #fbbf24; }
  .badge-gray   { background: #0f0f1e; border: 1px solid #374151; color: #6b7280; }

  /* ── Error ── */
  .error-box {
    background: #1a0808;
    border: 1px solid #7f1d1d;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    color: #f87171;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    line-height: 1.6;
  }

  /* ── ArXiv card ── */
  .arxiv-card {
    background: #0c0c1a;
    border: 1px solid #1a1a30;
    border-left: 3px solid #38bdf8;
    border-radius: 8px;
    padding: 0.85rem 1.1rem;
    margin: 0.4rem 0;
  }
  .arxiv-title { font-size: 0.85rem; font-weight: 600; color: #e2e2f0; margin-bottom: 0.25rem; }
  .arxiv-meta  { font-family: 'Space Mono', monospace; font-size: 0.62rem; color: #4b5563; margin-bottom: 0.4rem; }
  .arxiv-abstract { font-size: 0.8rem; color: #6b7280; line-height: 1.55; }

  /* ── Blog wrapper ── */
  .blog-wrapper {
    background: #0c0c1a;
    border: 1px solid #1a1a2e;
    border-radius: 12px;
    padding: 2.5rem 3rem;
    margin-top: 1.5rem;
    line-height: 1.85;
  }

  /* ── Markdown overrides inside blog wrapper ── */
  div[data-testid="stMarkdownContainer"] h1 { font-family: 'Syne', sans-serif; font-size: 2rem; font-weight: 800; background: linear-gradient(135deg,#a78bfa,#38bdf8,#34d399); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; margin-bottom: .5rem; }
  div[data-testid="stMarkdownContainer"] h2 { font-family: 'Syne', sans-serif; font-size: 1.3rem; font-weight: 700; color: #a78bfa; margin-top: 2rem; margin-bottom: .5rem; padding-bottom: .3rem; border-bottom: 1px solid #1a1a30; }
  div[data-testid="stMarkdownContainer"] h3 { font-size: 1.05rem; font-weight: 600; color: #38bdf8; margin-top: 1.5rem; }
  div[data-testid="stMarkdownContainer"] h4 { font-size: .95rem; font-weight: 600; color: #34d399; margin-top: 1.2rem; }
  div[data-testid="stMarkdownContainer"] p  { color: #c4c4d8; margin-bottom: .9rem; }
  div[data-testid="stMarkdownContainer"] code { background: rgba(255,255,255,.07); color: #38bdf8; border-radius: 4px; padding: .1em .4em; font-size: .84em; }
  div[data-testid="stMarkdownContainer"] table { width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: .87rem; }
  div[data-testid="stMarkdownContainer"] th { background: #13102a; color: #a78bfa; padding: .6rem .9rem; text-align: left; font-size: .7rem; text-transform: uppercase; letter-spacing: .07em; }
  div[data-testid="stMarkdownContainer"] td { padding: .5rem .9rem; border-bottom: 1px solid #1a1a30; color: #c4c4d8; }
  div[data-testid="stMarkdownContainer"] img { max-width: 100%; border-radius: 8px; border: 1px solid #1a1a30; margin: 1rem 0; }
  div[data-testid="stMarkdownContainer"] blockquote { border-left: 3px solid #a78bfa; padding: .6rem 1rem; background: rgba(167,139,250,.05); border-radius: 0 8px 8px 0; color: #6b7280; font-style: italic; margin: 1rem 0; }

  /* ── Tab overrides ── */
  .stTabs [data-baseweb="tab-list"] { background: #0c0c18; border-bottom: 1px solid #1a1a2e; gap: 0; }
  .stTabs [data-baseweb="tab"] { background: transparent; color: #4b5563; font-family: 'Space Mono', monospace; font-size: 0.72rem; letter-spacing: 0.06em; padding: 0.6rem 1.2rem; border: none; border-bottom: 2px solid transparent; }
  .stTabs [aria-selected="true"] { color: #a78bfa !important; border-bottom-color: #a78bfa !important; background: transparent !important; }
  .stTabs [data-baseweb="tab-panel"] { padding: 0; }

  /* ── Download button ── */
  .stDownloadButton > button {
    background: #0f0f1e !important;
    color: #a78bfa !important;
    border: 1px solid #6d28d9 !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.72rem !important;
    padding: 0.5rem 1.1rem !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
  }
  .stDownloadButton > button:hover { background: #13102a !important; box-shadow: 0 0 12px rgba(109,40,217,.3) !important; }

  /* ── Spinner animation ── */
  @keyframes spin { to { transform: rotate(360deg); } }
  .spinner {
    width: 12px;
    height: 12px;
    border: 2px solid #1a1a30;
    border-top-color: #a78bfa;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    display: inline-block;
    flex-shrink: 0;
  }

  /* ── Expander ── */
  .streamlit-expanderHeader { font-family: 'Space Mono', monospace !important; font-size: 0.72rem !important; color: #4b5563 !important; background: #0c0c18 !important; border: 1px solid #1a1a2e !important; border-radius: 6px !important; }
  .streamlit-expanderContent { background: #0c0c18 !important; border: 1px solid #1a1a2e !important; border-top: none !important; border-radius: 0 0 6px 6px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="font-family:'Syne',sans-serif;font-size:1.1rem;font-weight:800;
                background:linear-gradient(135deg,#a78bfa,#38bdf8);-webkit-background-clip:text;
                -webkit-text-fill-color:transparent;background-clip:text;margin-bottom:0.2rem;">
    AI Blog Generator
    </div>
    <div style="font-family:'Space Mono',monospace;font-size:0.6rem;color:#374151;
                letter-spacing:0.14em;text-transform:uppercase;margin-bottom:1.2rem;">
    v4 · Production
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-label">Groq API Key (Required)</div>', unsafe_allow_html=True)
    groq_key = st.text_input(
        "Groq Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        placeholder="gsk_...",
        label_visibility="collapsed",
        help="Required. Get a free key at console.groq.com",
    )

    st.markdown('<div class="sidebar-label">Pinecone (Optional)</div>', unsafe_allow_html=True)
    pinecone_key = st.text_input(
        "Pinecone API Key",
        type="password",
        value=os.getenv("PINECONE_API_KEY", ""),
        placeholder="pcsk_... (optional)",
        label_visibility="collapsed",
        help="Augments with vector KB. No sentence_transformers needed.",
    )
    pinecone_index = st.text_input(
        "Index Name",
        value=os.getenv("PINECONE_INDEX_NAME", "ai-models-kb"),
        label_visibility="collapsed",
        placeholder="ai-models-kb",
    )

    st.markdown("---")
    st.markdown('<div class="sidebar-label">Pipeline (7 nodes)</div>', unsafe_allow_html=True)

    STEPS = [
        ("1", "Query Expansion",         "Generating search queries"),
        ("2", "ArXiv + Retrieval",        "Fetching real papers & KB"),
        ("3", "Information Extraction",   "Structuring technical facts"),
        ("4", "Fact Validation",          "Anti-hallucination pass"),
        ("5", "Blog Generation",          "Writing 3-part research post"),
        ("6", "Image Injection",          "Adding Wikipedia images"),
        ("7", "HTML Export",              "Building standalone page"),
    ]

    step_placeholder = st.empty()

    def render_steps(active_idx: int = -1, done_up_to: int = -1, error_at: int = -1):
        html = ""
        for i, (num, name, _) in enumerate(STEPS):
            if i == error_at:
                css, icon = "error", "✗"
            elif i < done_up_to:
                css, icon = "done", "✓"
            elif i == active_idx:
                css, icon = "active", "▶"
            else:
                css, icon = "", "○"
            html += (
                f'<div class="pipeline-step {css}">'
                f'<span class="step-icon">{icon}</span>'
                f'<span>{num}. {name}</span>'
                f'</div>'
            )
        step_placeholder.markdown(html, unsafe_allow_html=True)

    render_steps()

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'Space Mono',monospace;font-size:0.62rem;color:#374151;line-height:2;">
    Model: <span style="color:#a78bfa">LLaMA-3.3-70B</span><br>
    Orchestration: <span style="color:#38bdf8">LangGraph</span><br>
    Papers: <span style="color:#fbbf24">ArXiv API</span><br>
    Vector DB: <span style="color:#34d399">Pinecone (opt.)</span><br>
    Embeddings: <span style="color:#a78bfa">Groq API</span><br>
    Images: <span style="color:#60a5fa">Wikipedia/Wikimedia</span><br>
    Weights: <span style="color:#f87171">None downloaded</span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero-wrap">
  <div class="hero-title">AI Research<br>Blog Generator</div>
  <div class="hero-sub">LLaMA-3.3-70B · LangGraph · ArXiv Grounded · Zero Downloads · Research-Paper Quality</div>
  <div class="hero-desc">
    Enter any AI model name and get a comprehensive, research-paper quality technical blog post —
    grounded in real ArXiv papers, covering architecture, training, benchmarks, LaTeX math, 
    limitations, and comparisons. No hallucinated numbers, no local weight downloads.
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE CHIPS
# ─────────────────────────────────────────────────────────────────────────────

EXAMPLES = ["BERT", "GPT-4", "LLaMA 3", "Mistral 7B", "Gemma 2", "Qwen 2.5", "DeepSeek-V3", "Claude 3.5 Sonnet"]

st.markdown(
    "<div style='font-family:Space Mono,monospace;font-size:0.6rem;color:#374151;"
    "margin-bottom:0.4rem;text-transform:uppercase;letter-spacing:0.12em;'>Quick examples</div>",
    unsafe_allow_html=True,
)
example_cols = st.columns(len(EXAMPLES))
selected_example = None
for col, ex in zip(example_cols, EXAMPLES):
    with col:
        if st.button(ex, key=f"ex_{ex}"):
            selected_example = ex

# ─────────────────────────────────────────────────────────────────────────────
# INPUT ROW
# ─────────────────────────────────────────────────────────────────────────────

col_input, col_btn = st.columns([4, 1])
with col_input:
    model_name = st.text_input(
        "model_input",
        value=selected_example or "",
        placeholder="e.g. BERT, GPT-4, LLaMA 3, Mistral 7B, Gemma 2, DeepSeek-R1...",
        label_visibility="collapsed",
    )
with col_btn:
    generate_btn = st.button("🚀 Generate Blog", use_container_width=True)

st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION
# ─────────────────────────────────────────────────────────────────────────────

if generate_btn:
    if not model_name.strip():
        st.markdown('<div class="error-box">⚠ Please enter a model name.</div>', unsafe_allow_html=True)
    elif not groq_key.strip():
        st.markdown(
            '<div class="error-box">⚠ Groq API key is required. Add it in the sidebar.<br>'
            '<a href="https://console.groq.com" target="_blank" style="color:#60a5fa;">Get a free key →</a></div>',
            unsafe_allow_html=True,
        )
    else:
        # Inject credentials
        os.environ["GROQ_API_KEY"]        = groq_key.strip()
        os.environ["PINECONE_API_KEY"]    = pinecone_key.strip()
        os.environ["PINECONE_INDEX_NAME"] = pinecone_index.strip() or "ai-models-kb"

        status_area = st.empty()
        t_start     = time.time()

        def on_step(step_idx: int, done_count: int):
            render_steps(active_idx=step_idx, done_up_to=done_count)
            _, step_name, step_detail = STEPS[step_idx]
            status_area.markdown(
                f'<div class="status-bar">'
                f'<span class="spinner"></span>'
                f'Step {step_idx + 1}/{len(STEPS)} — <strong>{step_name}</strong>: {step_detail}...'
                f'</div>',
                unsafe_allow_html=True,
            )

        try:
            result  = run_blog_pipeline(model_name.strip(), on_step=on_step)
            elapsed = time.time() - t_start

            if result.get("error"):
                error_step = result.get("error_step", 0)
                render_steps(error_at=error_step)
                status_area.empty()
                st.markdown(
                    f'<div class="error-box">'
                    f'🛑 <strong>Pipeline failed at step {error_step + 1}:</strong><br><br>'
                    f'{result["error"]}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            else:
                render_steps(done_up_to=len(STEPS))
                status_area.empty()

                blog_md   = result["blog_markdown"]
                blog_html = result["blog_html"]
                word_count = len(blog_md.split())

                # ── Stats row ───────────────────────────────────────────────
                st.markdown(f"""
                <div class="info-grid">
                  <div class="info-card">
                    <div class="info-card-val">~{word_count:,}</div>
                    <div class="info-card-label">Words Generated</div>
                  </div>
                  <div class="info-card">
                    <div class="info-card-val">{elapsed:.0f}s</div>
                    <div class="info-card-label">Generation Time</div>
                  </div>
                  <div class="info-card">
                    <div class="info-card-val">{result.get('arxiv_count', 0)}</div>
                    <div class="info-card-label">ArXiv Papers</div>
                  </div>
                  <div class="info-card">
                    <div class="info-card-val">{result.get('doc_count', 0)}</div>
                    <div class="info-card-label">Pinecone Docs</div>
                  </div>
                  <div class="info-card">
                    <div class="info-card-val">{len(result.get('images', []))}</div>
                    <div class="info-card-label">Images Found</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Source badges ────────────────────────────────────────────
                arxiv_badge = (
                    f'<span class="badge badge-orange">📄 {result.get("arxiv_count",0)} ArXiv Papers</span>'
                    if result.get("arxiv_count", 0) > 0
                    else '<span class="badge badge-gray">○ No ArXiv Papers</span>'
                )
                pine_badge = (
                    '<span class="badge badge-blue">⚡ Pinecone Augmented</span>'
                    if result.get("used_pinecone")
                    else '<span class="badge badge-gray">○ Pinecone Not Used</span>'
                )
                img_badge = (
                    f'<span class="badge badge-blue">🖼 {len(result.get("images",[]))} Images</span>'
                    if result.get("images")
                    else '<span class="badge badge-gray">○ No Images</span>'
                )

                st.markdown(f"""
                <div class="badge-row">
                  <span class="badge badge-green">✓ Blog Generated</span>
                  <span class="badge badge-purple">🦙 LLaMA-3.3-70B</span>
                  {arxiv_badge}
                  {pine_badge}
                  {img_badge}
                  <span class="badge badge-gray">{model_name.strip()}</span>
                </div>
                """, unsafe_allow_html=True)

                # ── Download buttons ─────────────────────────────────────────
                dl_col1, dl_col2, dl_col3 = st.columns(3)
                safe_name = model_name.strip().lower().replace(" ", "_")
                with dl_col1:
                    st.download_button(
                        "📥 Download Markdown",
                        data=blog_md,
                        file_name=f"{safe_name}_deep_dive.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )
                with dl_col2:
                    st.download_button(
                        "🌐 Download HTML",
                        data=blog_html,
                        file_name=f"{safe_name}_deep_dive.html",
                        mime="text/html",
                        use_container_width=True,
                    )
                with dl_col3:
                    # Plain text version
                    st.download_button(
                        "📄 Download Text",
                        data=blog_md,
                        file_name=f"{safe_name}_deep_dive.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

                st.markdown("---")

                # ── Tabbed output ────────────────────────────────────────────
                tab_blog, tab_html, tab_arxiv, tab_meta = st.tabs([
                    "📝 Blog (Markdown)",
                    "🌐 HTML Preview",
                    "📄 ArXiv Sources",
                    "🔍 Pipeline Details",
                ])

                with tab_blog:
                    with st.container():
                        st.markdown('<div class="blog-wrapper">', unsafe_allow_html=True)
                        st.markdown(blog_md)
                        st.markdown('</div>', unsafe_allow_html=True)

                with tab_html:
                    st.markdown(
                        """
                        <div style="font-family:'Space Mono',monospace;font-size:0.7rem;color:#4b5563;
                                    padding:0.5rem 0 0.75rem;line-height:1.6;">
                        The standalone HTML file includes a sidebar TOC, LaTeX math rendering (MathJax),
                        syntax highlighting, copy buttons, and responsive layout.
                        Download it above and open in any browser.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    # Render HTML in iframe-like component
                    st.components.v1.html(blog_html, height=700, scrolling=True)

                with tab_arxiv:
                    arxiv_papers = result.get("arxiv_papers", [])
                    if arxiv_papers:
                        st.markdown(
                            f"<div style='font-family:Space Mono,monospace;font-size:0.7rem;color:#34d399;"
                            f"margin-bottom:0.75rem;'>Found {len(arxiv_papers)} ArXiv papers used to ground the blog</div>",
                            unsafe_allow_html=True,
                        )
                        for p in arxiv_papers:
                            authors_str = ", ".join(p["authors"][:4])
                            if len(p["authors"]) > 4:
                                authors_str += " et al."
                            st.markdown(f"""
                            <div class="arxiv-card">
                              <div class="arxiv-title">{p['title']}</div>
                              <div class="arxiv-meta">
                                {authors_str} &nbsp;·&nbsp; {p['published']}
                                &nbsp;·&nbsp; <a href="{p['abs_url']}" target="_blank"
                                  style="color:#38bdf8;">arxiv.org/abs/{p['arxiv_id']}</a>
                              </div>
                              <div class="arxiv-abstract">{p['abstract'][:350]}...</div>
                            </div>
                            """, unsafe_allow_html=True)
                    else:
                        st.markdown(
                            "<div class='arxiv-card'>"
                            "<div class='arxiv-title'>No ArXiv papers found</div>"
                            "<div class='arxiv-abstract'>The blog was generated from LLM knowledge only. "
                            "This may happen for very new or obscure models.</div>"
                            "</div>",
                            unsafe_allow_html=True,
                        )

                    # Images section
                    images = result.get("images", [])
                    if images:
                        st.markdown(
                            f"<div style='font-family:Space Mono,monospace;font-size:0.7rem;color:#38bdf8;"
                            f"margin-top:1.2rem;margin-bottom:0.6rem;'>Images sourced from Wikipedia/Wikimedia</div>",
                            unsafe_allow_html=True,
                        )
                        img_cols = st.columns(min(len(images), 3))
                        for col, img in zip(img_cols, images):
                            with col:
                                try:
                                    st.image(img["url"], caption=img["caption"][:80], use_column_width=True)
                                except Exception:
                                    st.markdown(
                                        f"<div style='font-size:.7rem;color:#4b5563;'>"
                                        f"<a href='{img['url']}' target='_blank'>{img['caption'][:60]}</a></div>",
                                        unsafe_allow_html=True,
                                    )

                with tab_meta:
                    if result.get("queries"):
                        st.markdown(
                            "<div style='font-family:Space Mono,monospace;font-size:0.7rem;color:#a78bfa;"
                            "margin-bottom:0.5rem;'>Search queries generated by the pipeline:</div>",
                            unsafe_allow_html=True,
                        )
                        for i, q in enumerate(result["queries"], 1):
                            st.markdown(
                                f"<code style='color:#60a5fa;font-size:.78rem;'>{i}. {q}</code>",
                                unsafe_allow_html=True,
                            )

                    st.markdown(
                        """
                        <div style="font-family:'Space Mono',monospace;font-size:0.65rem;color:#374151;
                                    line-height:2.2;margin-top:1rem;padding:0.8rem 1rem;
                                    background:#0c0c18;border:1px solid #1a1a2e;border-radius:8px;">
                        <span style="color:#6b7280;">Pipeline</span><br>
                        1. Query Expansion → LLaMA-3.1-8B (fast, low tokens)<br>
                        2. ArXiv Search → stdlib urllib, real paper abstracts<br>
                        3. Pinecone Retrieval → Groq embeddings (no local weights)<br>
                        4. Wikipedia Images → REST API, no key needed<br>
                        5. LLM Knowledge → LLaMA-3.3-70B (grounded by ArXiv)<br>
                        6. Extraction → LLaMA-3.3-70B (structured facts)<br>
                        7. Validation → LLaMA-3.1-8B (fast flag pass)<br>
                        8. Blog Gen (×3) → LLaMA-3.3-70B (chunked, token-safe)<br>
                        9. Image Injection → Pure Python, no LLM<br>
                        10. HTML Export → Pure Python, no LLM, no downloads
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        except Exception as exc:
            render_steps(error_at=0)
            status_area.empty()
            st.markdown(
                f'<div class="error-box">🛑 Unexpected error:<br><br>{str(exc)}</div>',
                unsafe_allow_html=True,
            )
            # Debug expander
            with st.expander("Debug traceback"):
                import traceback
                st.code(traceback.format_exc(), language="python")