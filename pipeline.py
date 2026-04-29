"""
AI Research Blog Generator — pipeline.py  v4 (Production)
══════════════════════════════════════════════════════════
• Zero local weight downloads  — all inference via Groq API only
• Groq embeddings API          — replaces sentence_transformers entirely
• ArXiv paper search           — fetches REAL paper data to ground facts
• Smart token budgeting        — chunked prompts, never hits 413
• llama-3.3-70b-versatile      — for long-form writing (higher quality)
• Image sourcing               — Wikipedia + Wikimedia for real model diagrams
• Dual output                  — Markdown + standalone HTML w/ sidebar TOC
• LangGraph orchestrated       — 7-node agentic pipeline
• Anti-hallucination           — grounded in real ArXiv abstract data
"""

from __future__ import annotations

import html as html_lib
import json
import os
import re
import textwrap
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Callable, Dict, List, Optional, TypedDict

from groq import Groq
from langgraph.graph import END, StateGraph

# ══════════════════════════════════════════════════════════════════════════════
# MODEL & TOKEN CONFIG
# ══════════════════════════════════════════════════════════════════════════════
#
# Free-tier Groq TPM limits (tokens/minute):
#   llama-3.1-8b-instant      → fast, 6K TPM  — tiny tasks only
#   llama-3.3-70b-versatile   → best quality,  6K TPM  — main writer
#   llama3-groq-70b-8192-tool-use-preview → tool-use capable
#
# Strategy:
#   - Use llama-3.1-8b-instant for query expansion (tiny output)
#   - Use llama-3.3-70b-versatile for knowledge synthesis + blog writing
#   - Split blog into THREE separate calls to stay under TPM
#   - Sleep between calls to respect per-minute budget
#   - Hard output-token ceilings prevent 413 errors

MODEL_FAST   = "llama-3.1-8b-instant"
MODEL_WRITER = "llama-3.3-70b-versatile"   # primary writing model

BUDGET_TINY  = 512    # query expansion, validation flags
BUDGET_SMALL = 900    # paper search summary, quick extract
BUDGET_MED   = 1800   # knowledge synthesis, extraction
BUDGET_BLOG  = 2800   # each blog chunk (3 calls × 2800 ≈ 8400 total)

# Chars fed as context (1 char ≈ 0.25 tokens)
CTX_KNOWLEDGE = 4000
CTX_EXTRACT   = 4000
CTX_BLOG_SRC  = 3500

MAX_RETRIES   = 3
RETRY_DELAY   = 12    # seconds between retries on rate-limit
INTER_CALL    = 5     # seconds between consecutive Groq calls (burst protection)


# ══════════════════════════════════════════════════════════════════════════════
# STATE
# ══════════════════════════════════════════════════════════════════════════════

class BlogState(TypedDict):
    model_name:     str
    queries:        List[str]
    arxiv_papers:   List[Dict]        # real paper data from ArXiv
    pinecone_docs:  List[str]
    llm_knowledge:  str
    extracted_info: str
    validated_info: str
    images:         List[Dict]        # {url, caption, alt, source}
    blog_markdown:  str
    blog_html:      str
    error:          Optional[str]
    error_step:     Optional[int]


# ══════════════════════════════════════════════════════════════════════════════
# GROQ WRAPPER
# ══════════════════════════════════════════════════════════════════════════════

def _strip_think(text: str) -> str:
    """Remove Qwen3/thinking model <think>…</think> blocks."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[... truncated for token budget ...]"


def call_groq(
    system: str,
    user: str,
    *,
    model: str = MODEL_WRITER,
    max_tokens: int = BUDGET_MED,
    temperature: float = 0.3,
) -> str:
    """
    Call Groq API with automatic retry on 413/429 rate-limit errors.
    Zero model weights are downloaded — pure remote inference.
    """
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw = resp.choices[0].message.content or ""
            return _strip_think(raw).strip()

        except Exception as exc:
            err_str = str(exc)
            is_rate = any(x in err_str for x in ("413", "429", "rate_limit", "too large", "Request too large"))
            if is_rate and attempt < MAX_RETRIES:
                wait = RETRY_DELAY * attempt
                time.sleep(wait)
                continue
            # Final fallback — shrink to fast model + truncate inputs
            if is_rate:
                try:
                    resp = client.chat.completions.create(
                        model=MODEL_FAST,
                        messages=[
                            {"role": "system", "content": system[:400]},
                            {"role": "user",   "content": user[:1200]},
                        ],
                        temperature=temperature,
                        max_tokens=min(max_tokens, BUDGET_SMALL),
                    )
                    raw = resp.choices[0].message.content or ""
                    return _strip_think(raw).strip()
                except Exception:
                    pass
            raise


def groq_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings via Groq's embedding endpoint.
    Replaces sentence_transformers entirely — no local weights downloaded.
    Falls back gracefully if embedding endpoint unavailable.
    """
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return [[0.0] * 1536 for _ in texts]
    try:
        import httpx
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        results = []
        for text in texts:
            payload = {
                "model": "llama3-groq-70b-8192-tool-use-preview",
                "input": text[:1500],
            }
            # Groq embedding endpoint (if available)
            resp = httpx.post(
                "https://api.groq.com/openai/v1/embeddings",
                headers=headers,
                json=payload,
                timeout=15.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                results.append(data["data"][0]["embedding"])
            else:
                results.append([0.0] * 1536)
        return results
    except Exception:
        # Silent fallback — pipeline continues without embeddings
        return [[0.0] * 1536 for _ in texts]


# ══════════════════════════════════════════════════════════════════════════════
# ARXIV SEARCH  — grounds facts in real published papers
# ══════════════════════════════════════════════════════════════════════════════

def search_arxiv(model_name: str, max_results: int = 6) -> List[Dict]:
    """
    Search ArXiv for real papers about the model.
    Returns list of {title, authors, abstract, published, arxiv_id, pdf_url}.
    Zero dependencies — pure stdlib urllib.
    """
    papers = []
    # Multiple search strategies to maximize hit rate
    queries = [
        model_name,
        f'"{model_name}" language model',
        f'"{model_name}" transformer',
    ]

    seen_ids = set()
    for query in queries:
        if len(papers) >= max_results:
            break
        try:
            encoded = urllib.parse.quote(query)
            url = (
                f"http://export.arxiv.org/api/query"
                f"?search_query=ti:{encoded}&start=0&max_results=5"
                f"&sortBy=relevance&sortOrder=descending"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                xml_data = resp.read().decode("utf-8")

            root = ET.fromstring(xml_data)
            ns = {"atom": "http://www.w3.org/2005/Atom"}

            for entry in root.findall("atom:entry", ns):
                arxiv_id_raw = entry.findtext("atom:id", "", ns)
                arxiv_id = arxiv_id_raw.split("/abs/")[-1].strip() if "/abs/" in arxiv_id_raw else arxiv_id_raw

                if arxiv_id in seen_ids:
                    continue
                seen_ids.add(arxiv_id)

                title     = (entry.findtext("atom:title", "", ns) or "").replace("\n", " ").strip()
                abstract  = (entry.findtext("atom:summary", "", ns) or "").replace("\n", " ").strip()
                published = (entry.findtext("atom:published", "", ns) or "")[:10]
                authors   = [
                    a.findtext("atom:name", "", ns)
                    for a in entry.findall("atom:author", ns)
                ]

                if not title or not abstract:
                    continue

                # Score relevance — prefer titles containing the model name
                name_lower = model_name.lower()
                title_lower = title.lower()
                score = 0
                if name_lower in title_lower:
                    score += 10
                if any(w in title_lower for w in name_lower.split()):
                    score += 3
                if name_lower in abstract.lower():
                    score += 1

                papers.append({
                    "title":      title,
                    "authors":    authors[:6],
                    "abstract":   abstract[:1200],
                    "published":  published,
                    "arxiv_id":   arxiv_id,
                    "pdf_url":    f"https://arxiv.org/pdf/{arxiv_id}",
                    "abs_url":    f"https://arxiv.org/abs/{arxiv_id}",
                    "score":      score,
                })

            time.sleep(1)  # be polite to ArXiv
        except Exception:
            continue  # ArXiv unreachable — continue gracefully

    papers.sort(key=lambda x: x["score"], reverse=True)
    return papers[:max_results]


# ══════════════════════════════════════════════════════════════════════════════
# IMAGE SOURCING  — Wikipedia / Wikimedia, no API key needed
# ══════════════════════════════════════════════════════════════════════════════

def fetch_model_images(model_name: str) -> List[Dict]:
    """
    Fetch relevant images from Wikipedia's API.
    Returns list of {url, caption, alt, source, width, height}.
    Pure stdlib — no API keys, no local downloads.
    """
    images = []

    # Search Wikipedia for the model page
    try:
        search_url = (
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            + urllib.parse.quote(model_name.replace(" ", "_"))
        )
        req = urllib.request.Request(
            search_url,
            headers={"User-Agent": "AIBlogGenerator/4.0 (educational)"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        # Page thumbnail
        if data.get("thumbnail", {}).get("source"):
            img = data["thumbnail"]
            images.append({
                "url":     img["source"],
                "caption": data.get("description", model_name),
                "alt":     f"{model_name} overview",
                "source":  "Wikipedia",
                "width":   img.get("width", 300),
                "height":  img.get("height", 200),
            })

        # Original image if different and larger
        if data.get("originalimage", {}).get("source"):
            orig = data["originalimage"]
            if orig["source"] != data.get("thumbnail", {}).get("source"):
                images.append({
                    "url":     orig["source"],
                    "caption": f"{model_name} — Wikipedia",
                    "alt":     f"{model_name} illustration",
                    "source":  "Wikipedia",
                    "width":   orig.get("width", 400),
                    "height":  orig.get("height", 300),
                })
    except Exception:
        pass

    # Fallback: try Wikimedia Commons API for transformer/architecture images
    if len(images) < 1:
        commons_queries = [
            f"{model_name} artificial intelligence",
            "transformer neural network architecture",
            "large language model architecture",
        ]
        for q in commons_queries[:2]:
            try:
                encoded = urllib.parse.quote(q)
                url = (
                    f"https://commons.wikimedia.org/w/api.php"
                    f"?action=query&generator=search&gsrsearch={encoded}"
                    f"&gsrnamespace=6&gsrlimit=3&prop=imageinfo"
                    f"&iiprop=url|size&format=json"
                )
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "AIBlogGenerator/4.0 (educational)"},
                )
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode("utf-8"))

                pages = data.get("query", {}).get("pages", {})
                for page in list(pages.values())[:2]:
                    info = page.get("imageinfo", [{}])[0]
                    img_url = info.get("url", "")
                    if img_url and any(
                        img_url.lower().endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".svg", ".webp"]
                    ):
                        images.append({
                            "url":     img_url,
                            "caption": page.get("title", "").replace("File:", ""),
                            "alt":     f"Illustration for {model_name}",
                            "source":  "Wikimedia Commons",
                            "width":   info.get("width", 400),
                            "height":  info.get("height", 300),
                        })
                if len(images) >= 2:
                    break
                time.sleep(0.5)
            except Exception:
                continue

    return images[:3]


# ══════════════════════════════════════════════════════════════════════════════
# PINECONE  (optional — no local weights, Groq embeddings or metadata-filter)
# ══════════════════════════════════════════════════════════════════════════════

def retrieve_from_pinecone(model_name: str) -> List[str]:
    """
    Fetch docs from Pinecone.
    Uses Groq embeddings (no sentence_transformers).
    Falls back to metadata-filter query on embedding failure.
    Returns [] gracefully on any error.
    """
    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        return []

    try:
        from pinecone import Pinecone  # type: ignore
        pc         = Pinecone(api_key=api_key)
        index_name = os.environ.get("PINECONE_INDEX_NAME", "ai-models-kb")
        available  = [idx.name for idx in pc.list_indexes()]
        if index_name not in available:
            return []

        index = pc.Index(index_name)
        stats = index.describe_index_stats()
        dim   = stats.get("dimension", 1536)
        docs:  List[str] = []
        seen:  set       = set()

        # Strategy A: metadata filter (always works, no embedding needed)
        try:
            res = index.query(
                vector=[0.0] * dim,
                top_k=15,
                include_metadata=True,
                filter={"model": {"$eq": model_name}},
            )
            for m in res.get("matches", []):
                t = m.get("metadata", {}).get("text", "")
                if t and t not in seen:
                    seen.add(t)
                    docs.append(t)
        except Exception:
            pass

        # Strategy B: semantic search via Groq embeddings
        if not docs:
            try:
                query_text = f"{model_name} architecture training benchmarks"
                embedding_list = groq_embeddings([query_text])
                embedding = embedding_list[0] if embedding_list else [0.0] * dim

                # Pad/trim to match index dimension
                if len(embedding) < dim:
                    embedding = embedding + [0.0] * (dim - len(embedding))
                embedding = embedding[:dim]

                res = index.query(
                    vector=embedding,
                    top_k=12,
                    include_metadata=True,
                )
                for m in res.get("matches", []):
                    meta  = m.get("metadata", {})
                    t     = meta.get("text", "")
                    mname = meta.get("model", "")
                    if t and t not in seen and model_name.lower() in (t + mname).lower():
                        seen.add(t)
                        docs.append(t)
            except Exception:
                pass

        # Strategy C: text scan
        if not docs:
            try:
                res = index.query(vector=[0.0] * dim, top_k=20, include_metadata=True)
                for m in res.get("matches", []):
                    meta  = m.get("metadata", {})
                    t     = meta.get("text", "")
                    mname = meta.get("model", "")
                    if t and t not in seen and model_name.lower() in (t + mname).lower():
                        seen.add(t)
                        docs.append(t)
            except Exception:
                pass

        return docs[:12]
    except Exception:
        return []


# ══════════════════════════════════════════════════════════════════════════════
# NODE 1 — QUERY EXPANSION
# ══════════════════════════════════════════════════════════════════════════════

def node_query_expansion(state: BlogState) -> BlogState:
    name = state["model_name"]
    raw = call_groq(
        "You are an AI research assistant. Output ONLY a valid JSON array, nothing else.",
        (
            f'Generate 6 precise ArXiv search queries for the AI model "{name}".\n'
            "Cover: architecture paper, training methodology, benchmark evaluation, key innovations, "
            "limitations/analysis, and comparison with similar models.\n"
            'Return ONLY a JSON array: ["query1","query2","query3","query4","query5","query6"]\n'
            "Make queries specific enough to find the original paper."
        ),
        model=MODEL_FAST,
        max_tokens=BUDGET_TINY,
        temperature=0.2,
    )
    queries: List[str] = []
    try:
        m = re.search(r"\[.*?\]", raw, re.DOTALL)
        queries = json.loads(m.group(0)) if m else json.loads(raw)
        if not isinstance(queries, list):
            raise ValueError
        queries = [str(q).strip() for q in queries[:6] if str(q).strip()]
    except Exception:
        queries = [
            f"{name} architecture technical details",
            f"{name} training data methodology",
            f"{name} benchmark performance evaluation",
            f"{name} key innovations contributions",
            f"{name} limitations analysis",
            f"{name} comparison similar models",
        ]
    return {**state, "queries": queries}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 2 — ARXIV + HYBRID RETRIEVAL
# ══════════════════════════════════════════════════════════════════════════════

def node_retrieval(state: BlogState) -> BlogState:
    name = state["model_name"]

    # 1. ArXiv — real paper data (primary grounding source)
    arxiv_papers = search_arxiv(name, max_results=5)

    # 2. Pinecone (optional, no local weights)
    pinecone_docs = retrieve_from_pinecone(name)

    # 3. Images from Wikipedia/Wikimedia
    images = fetch_model_images(name)

    # 4. Build ArXiv context string
    arxiv_context = ""
    if arxiv_papers:
        paper_summaries = []
        for p in arxiv_papers[:4]:
            authors_str = ", ".join(p["authors"][:4])
            if len(p["authors"]) > 4:
                authors_str += " et al."
            paper_summaries.append(
                f"PAPER: {p['title']}\n"
                f"AUTHORS: {authors_str}\n"
                f"DATE: {p['published']}\n"
                f"ARXIV: {p['abs_url']}\n"
                f"ABSTRACT: {p['abstract'][:600]}"
            )
        arxiv_context = "ARXIV PAPERS FOUND:\n\n" + "\n\n---\n\n".join(paper_summaries)

    # 5. LLM knowledge synthesis — grounded by ArXiv data
    pinecone_ctx = ""
    if pinecone_docs:
        pinecone_ctx = "\n\nKNOWLEDGE BASE:\n" + _truncate(
            "\n---\n".join(pinecone_docs[:5]), 1500
        )

    time.sleep(INTER_CALL)

    knowledge = call_groq(
        (
            "You are an expert ML researcher. Provide ONLY factual information you are confident about. "
            "Use 'Unknown' for any value you are not sure of. "
            "If ArXiv papers are provided, prioritize their data over your own knowledge. "
            "Never invent benchmark scores, parameter counts, or dates."
        ),
        textwrap.dedent(f"""
            Provide a factual research-level summary of the AI model: {name}

            {arxiv_context}

            {pinecone_ctx}

            Based on the above (and your knowledge for anything not covered), provide:
            1. Full name, acronym meaning, release date, paper title, lead authors, institution
            2. Architecture: type (encoder-only/decoder-only/encoder-decoder/MoE/SSM),
               layers, attention heads, hidden dim, context window, positional encoding,
               normalization type, activation function
            3. Parameter counts for all model variants (if known)
            4. Training: dataset names + approximate token counts, training objective/loss function
            5. Key benchmark scores: MMLU, HumanEval, GSM8K, HellaSwag, ARC-Challenge
               (write "Unknown" for any you are not sure about)
            6. 3-5 key architectural innovations vs prior work
            7. 3-5 main limitations
            8. Official variants and successors

            Use "Unknown" strictly for values you are not confident about.
        """).strip(),
        model=MODEL_WRITER,
        max_tokens=BUDGET_MED,
        temperature=0.1,
    )

    return {
        **state,
        "arxiv_papers":  arxiv_papers,
        "pinecone_docs": pinecone_docs,
        "llm_knowledge": knowledge,
        "images":        images,
    }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 3 — STRUCTURED EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def node_extraction(state: BlogState) -> BlogState:
    if state.get("error"):
        return state

    name      = state["model_name"]
    knowledge = _truncate(state["llm_knowledge"], CTX_KNOWLEDGE)
    pine_ctx  = ""
    if state["pinecone_docs"]:
        pine_ctx = "\n\nKB SNIPPETS:\n" + _truncate(
            "\n---\n".join(state["pinecone_docs"][:4]), 1200
        )

    # Build ArXiv context summary
    arxiv_ctx = ""
    if state.get("arxiv_papers"):
        top_paper = state["arxiv_papers"][0]
        arxiv_ctx = (
            f"\n\nTOP ARXIV PAPER:\n"
            f"Title: {top_paper['title']}\n"
            f"Authors: {', '.join(top_paper['authors'][:5])}\n"
            f"Published: {top_paper['published']}\n"
            f"Abstract: {top_paper['abstract'][:500]}"
        )

    time.sleep(INTER_CALL)

    extracted = call_groq(
        (
            "You are a technical information extractor. "
            "Extract and structure facts ONLY from the provided sources. "
            "Use 'N/A' for missing data. Never fabricate numbers."
        ),
        textwrap.dedent(f"""
            Extract structured technical facts about "{name}".
            Use ONLY the information provided below — do NOT invent data.

            SOURCE:
            {knowledge}{pine_ctx}{arxiv_ctx}

            Structure your output with these labeled sections:

            IDENTITY: full name, acronym expansion, paper title, authors, institution, release date, license
            ARCHITECTURE: type, encoder/decoder, layers, heads, hidden_dim, ffn_dim, context_window,
                         positional_encoding, normalization, activation, special_features
            SCALE: all variants with parameter counts, active params (for MoE), KV cache details
            TRAINING: datasets + token counts, training objective, hardware, compute cost, alignment method
            INNOVATIONS: 3-5 bullets — what is novel vs predecessors, with specific technical details
            BENCHMARKS: scores for MMLU / HumanEval / GSM8K / HellaSwag / ARC-C vs competitors
            USE_CASES: top 5 real-world applications
            LIMITATIONS: top 5 technical or safety limitations with specifics
            VARIANTS: all official sizes, instruct/chat/quantized versions, HuggingFace handles
            COMPARISON: vs 3 competitor models (params, benchmarks, architecture, license)
            CITATION: full APA citation for the primary paper
        """).strip(),
        model=MODEL_WRITER,
        max_tokens=BUDGET_MED,
        temperature=0.05,
    )

    if len(extracted.strip()) < 100:
        return {**state, "error": "Extraction produced insufficient output.", "error_step": 2}

    return {**state, "extracted_info": extracted}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 4 — FACT VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def node_validation(state: BlogState) -> BlogState:
    if state.get("error"):
        return state

    name      = state["model_name"]
    extracted = _truncate(state["extracted_info"], CTX_EXTRACT)

    # Also pass ArXiv paper titles as ground truth reference
    arxiv_titles = ""
    if state.get("arxiv_papers"):
        arxiv_titles = "CONFIRMED ARXIV PAPERS:\n" + "\n".join(
            f"- {p['title']} ({p['published']})" for p in state["arxiv_papers"][:3]
        )

    time.sleep(INTER_CALL)

    validated = call_groq(
        (
            f"You are a fact-checker for AI model documentation about '{name}'. "
            "Your job is to catch hallucinated numbers and flag them — NOT delete content. "
            "Mark uncertain benchmark scores with [UNVERIFIED]. "
            "Mark confirmed facts with [OK]. Keep ALL sections. Return the COMPLETE document."
        ),
        textwrap.dedent(f"""
            Review and annotate these extracted facts about {name}.

            {arxiv_titles}

            INSTRUCTIONS:
            - Keep every section and bullet point
            - Add [OK] to facts that look plausible and consistent
            - Add [UNVERIFIED] to specific numbers (benchmark scores, param counts, dates)
              that could not be confirmed from the ArXiv papers above
            - Never delete any section
            - Return the complete annotated content

            FACTS TO REVIEW:
            {extracted}
        """).strip(),
        model=MODEL_FAST,
        max_tokens=BUDGET_MED,
        temperature=0.05,
    )

    # Safety net: if model over-filtered, keep original
    if not validated or len(validated.strip()) < len(extracted.strip()) * 0.35:
        validated = extracted

    return {**state, "validated_info": validated}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 5 — BLOG GENERATION  (3 API calls, smart token budget)
# ══════════════════════════════════════════════════════════════════════════════

_BLOG_SYS = (
    "You are a world-class ML researcher and technical blogger writing at the level of "
    "Lilian Weng or Jay Alammar. Your writing is factual, precise, and technically deep. "
    "Use LaTeX math ($$...$$) for key equations. Use Markdown tables for comparisons. "
    "Write 'Unknown' for any value you are unsure of — never invent benchmark scores or dates. "
    "When facts are marked [UNVERIFIED], note uncertainty with phrases like 'reportedly' or "
    "'according to unofficial estimates'. Write complete flowing prose — not just bullet lists."
)

_PART_A = """\
# {name}: A Complete Technical Deep Dive

## Abstract
Write 2-3 paragraphs: what this model is, its primary contributions, and why it matters in the context of AI progress.

## 1. Introduction & Background
Describe the research problem this model addresses, what existed before it, and the gap it fills. Reference the original paper. (150-200 words)

## 2. Model Overview
| Field | Details |
|---|---|
Give a quick-reference overview table: Organization | Release Date | Model Family | Paper Title | Lead Authors | License | HuggingFace Handle

## 3. Architecture Deep Dive

### 3.1 High-Level Design
Describe the architecture class (encoder-only / decoder-only / encoder-decoder / MoE / SSM / hybrid) and the design philosophy.

### 3.2 Key Components
Describe each component: attention mechanism, feed-forward network, normalization, positional encoding, activation function — explaining WHY each design choice was made.

### 3.3 Architectural Innovations
What is technically novel compared to predecessors? Give specific, quantitative impact where known.

### 3.4 Mathematical Formulation
Write the core equations in LaTeX $$ $$ display blocks: self-attention formula, the key loss/training objective, any model-specific mathematical innovation.

## 4. Scale & Parameters
Markdown table: Variant | Parameters | Layers | Heads | Hidden Dim | Context Window | License
"""

_PART_B = """\
## 5. Training Methodology

### 5.1 Pre-training Data
Dataset names, approximate token counts, domains covered, data filtering strategy.

### 5.2 Training Objective
Loss function in detail, masking strategy if applicable, next-token prediction setup.

### 5.3 Infrastructure & Compute
Hardware (GPU/TPU type and count), training duration if known, estimated compute budget (FLOPS or GPU-hours).

### 5.4 Alignment & Fine-tuning
RLHF / DPO / SFT / Constitutional AI / GRPO details if applicable. Safety measures.

## 6. Benchmark Performance
Markdown table comparing {name} against 3-4 contemporary models:
| Model | MMLU | HumanEval | GSM8K | HellaSwag | ARC-C | MT-Bench |
Use "N/A" for genuinely unknown values. Mark uncertain values with [?].

## 7. Strengths & Best Use Cases
Top 5-7 tasks this model excels at with concrete real-world examples.

## 8. Limitations & Known Weaknesses
Honest technical assessment: context length limits, hallucination rates, reasoning gaps, cost, safety issues.
"""

_PART_C = """\
## 9. Model Comparison
Markdown table: Model | Parameters | Context Window | Architecture | Key Strength | Open-Source | License

## 10. Variants, Versions & Ecosystem
All official sizes, instruct/chat/code versions, quantized formats (GGUF/GPTQ/AWQ), API access providers, HuggingFace links.

## 11. Practical Deployment
Key APIs, Hugging Face model handles, Ollama tag, vLLM/TGI support, recommended inference settings (temperature, sampling).

## 12. Research Impact & Legacy
Why this model matters scientifically, what it proved or advanced in the field, its influence on subsequent models.

## 13. Conclusion
Balanced summary of contributions, current standing in the model landscape, future direction.

## References & Further Reading
- Original paper: [title] — [authors] ([year]). [full APA citation with ArXiv link if available]
- List 2-3 key related papers
- List 2 high-quality blog resources (Jay Alammar, Lilian Weng, HuggingFace blog, etc.)
"""


def node_blog_generation(state: BlogState) -> BlogState:
    if state.get("error"):
        return state

    name      = state["model_name"]
    validated = _truncate(state["validated_info"], CTX_BLOG_SRC)

    if len(validated.strip()) < 80:
        return {**state, "error": "Insufficient validated content for blog.", "error_step": 4}

    # Build ArXiv reference block for the writer
    arxiv_ref = ""
    if state.get("arxiv_papers"):
        refs = []
        for p in state["arxiv_papers"][:3]:
            a_str = ", ".join(p["authors"][:3])
            if len(p["authors"]) > 3:
                a_str += " et al."
            refs.append(f"- {p['title']} | {a_str} | {p['published']} | {p['abs_url']}")
        arxiv_ref = "\n\nCONFIRMED ARXIV PAPERS (use these for citations):\n" + "\n".join(refs)

    def write_part(template: str, part_label: str) -> str:
        sections = template.replace("{name}", name)
        prompt = (
            f"Write ONLY the following sections for a technical deep-dive blog about **{name}**.\n"
            f"This is part {part_label} of the blog — do not repeat sections from other parts.\n\n"
            f"FACTUAL CONTEXT (use this for accuracy):\n{validated}\n"
            f"{arxiv_ref}\n\n"
            "---\nSECTIONS TO WRITE NOW:\n\n" + sections
        )
        return call_groq(
            _BLOG_SYS,
            prompt,
            model=MODEL_WRITER,
            max_tokens=BUDGET_BLOG,
            temperature=0.3,
        )

    part_a = write_part(_PART_A, "1/3 (Abstract through Scale & Parameters)")
    time.sleep(INTER_CALL + 3)

    part_b = write_part(_PART_B, "2/3 (Training through Limitations)")
    time.sleep(INTER_CALL + 3)

    part_c = write_part(_PART_C, "3/3 (Comparison through References)")

    blog_md = (
        part_a.rstrip()
        + "\n\n"
        + part_b.lstrip().rstrip()
        + "\n\n"
        + part_c.lstrip()
    )

    if len(blog_md.strip()) < 300:
        return {**state, "error": "Blog generation produced empty output.", "error_step": 4}

    return {**state, "blog_markdown": blog_md}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 6 — IMAGE INJECTION  (injects real images into Markdown)
# ══════════════════════════════════════════════════════════════════════════════

def node_image_injection(state: BlogState) -> BlogState:
    """Inject fetched images into the Markdown at appropriate positions."""
    if state.get("error"):
        return state

    blog_md = state.get("blog_markdown", "")
    images  = state.get("images", [])

    if not images or not blog_md:
        return state

    lines = blog_md.split("\n")
    result_lines: List[str] = []
    images_inserted = 0

    # Insertion targets (section headings after which to inject images)
    insertion_targets = {
        "## 1.": 0,   # After intro — overview image
        "## 3.": 1,   # After architecture — architecture diagram
        "## 6.": 2,   # After benchmarks — third image
    }

    for line in lines:
        result_lines.append(line)
        for target_prefix, img_idx in insertion_targets.items():
            if line.startswith(target_prefix) and img_idx < len(images):
                img = images[img_idx]
                # Only insert image once per target
                img_md = (
                    f"\n![{img['alt']}]({img['url']})\n"
                    f"*{img['caption']} — Source: [{img['source']}]*\n"
                )
                result_lines.append(img_md)
                images_inserted += 1

    # If no images were injected at targets, append one after the abstract
    if images_inserted == 0 and images:
        img = images[0]
        final_md_lines = []
        abstract_done = False
        for line in result_lines:
            final_md_lines.append(line)
            if not abstract_done and line.startswith("## 1."):
                img_md = (
                    f"\n![{img['alt']}]({img['url']})\n"
                    f"*{img['caption']} — Source: [{img['source']}]*\n"
                )
                final_md_lines.append(img_md)
                abstract_done = True
        result_lines = final_md_lines

    return {**state, "blog_markdown": "\n".join(result_lines)}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 7 — HTML EXPORT  (pure Python, no LLM, no downloads)
# ══════════════════════════════════════════════════════════════════════════════

def _esc(s: str) -> str:
    return html_lib.escape(s)


def _inline(s: str) -> str:
    """Process inline Markdown markup → HTML."""
    # Inline code (before bold/italic to avoid conflicts)
    s = re.sub(r"`([^`]+)`", lambda m: f"<code>{_esc(m.group(1))}</code>", s)
    # Bold
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"__(.+?)__",     r"<strong>\1</strong>", s)
    # Italic
    s = re.sub(r"\*(.+?)\*", r"<em>\1</em>", s)
    s = re.sub(r"_([^_]+)_",  r"<em>\1</em>", s)
    # Links
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2" target="_blank" rel="noopener">\1</a>', s)
    return s


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _md_to_html(md: str, title: str, images: List[Dict] = None) -> str:
    lines    = md.split("\n")
    out:     List[str] = []
    i        = 0
    in_code  = False
    in_table = False
    in_ul    = False
    in_ol    = False
    code_lang = ""

    def close_all():
        nonlocal in_ul, in_ol, in_table
        if in_ul:    out.append("</ul>");                       in_ul    = False
        if in_ol:    out.append("</ol>");                       in_ol    = False
        if in_table: out.append("</tbody></table></div>");      in_table = False

    while i < len(lines):
        line = lines[i]

        # Fenced code block open/close
        if line.startswith("```"):
            lang = line[3:].strip()
            close_all()
            if not in_code:
                in_code   = True
                code_lang = lang
                cls = f' class="language-{_esc(lang)}"' if lang else ""
                out.append(f'<pre><code{cls}>')
            else:
                in_code   = False
                code_lang = ""
                out.append("</code></pre>")
            i += 1; continue

        if in_code:
            out.append(_esc(line)); i += 1; continue

        # Horizontal rule
        if re.match(r"^[-*_]{3,}\s*$", line):
            close_all(); out.append("<hr>"); i += 1; continue

        # Headings
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            close_all()
            lvl  = len(m.group(1))
            text = _inline(_esc(m.group(2)))
            sid  = _slug(m.group(2))
            out.append(f'<h{lvl} id="{sid}">{text}</h{lvl}>'); i += 1; continue

        # Blockquote
        if line.startswith("> "):
            close_all()
            out.append(f"<blockquote><p>{_inline(_esc(line[2:]))}</p></blockquote>"); i += 1; continue

        # Image (Markdown image syntax)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line.strip())
        if img_m:
            close_all()
            alt = _esc(img_m.group(1))
            src = _esc(img_m.group(2))
            out.append(
                f'<figure class="blog-img">'
                f'<img src="{src}" alt="{alt}" loading="lazy" onerror="this.parentElement.style.display=\'none\'">'
                f'</figure>'
            )
            i += 1; continue

        # Image caption line (italic after image)
        if i > 0 and lines[i-1].strip().startswith("![") and line.startswith("*") and line.endswith("*"):
            caption = _inline(_esc(line.strip("*").strip()))
            # Replace last </figure> with captioned figure
            for j in range(len(out)-1, -1, -1):
                if out[j].endswith("</figure>"):
                    out[j] = out[j].replace("</figure>", f'<figcaption>{caption}</figcaption></figure>')
                    break
            i += 1; continue

        # Unordered list
        if re.match(r"^[-*+] ", line):
            if not in_ul:
                close_all(); out.append("<ul>"); in_ul = True
            out.append(f"<li>{_inline(_esc(line[2:]))}</li>"); i += 1; continue

        # Ordered list
        if re.match(r"^\d+\. ", line):
            if not in_ol:
                close_all(); out.append("<ol>"); in_ol = True
            text = re.sub(r"^\d+\.\s*", "", line)
            out.append(f"<li>{_inline(_esc(text))}</li>"); i += 1; continue

        # Table header row + separator
        if "|" in line and i + 1 < len(lines) and re.match(r"^\|?[-| :]+\|?$", lines[i + 1]):
            close_all()
            headers = [c.strip() for c in line.strip("|").split("|")]
            out.append('<div class="table-wrap"><table><thead><tr>')
            for h in headers:
                out.append(f"<th>{_inline(_esc(h))}</th>")
            out.append("</tr></thead><tbody>")
            in_table = True; i += 2; continue

        # Table body row
        if in_table and "|" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            out.append("<tr>")
            for c in cells:
                out.append(f"<td>{_inline(_esc(c))}</td>")
            out.append("</tr>"); i += 1; continue

        # End of table
        if in_table and "|" not in line:
            out.append("</tbody></table></div>"); in_table = False

        # Empty line
        if line.strip() == "":
            close_all(); i += 1; continue

        # Paragraph
        close_all()
        out.append(f"<p>{_inline(_esc(line))}</p>"); i += 1

    close_all()
    if in_code:
        out.append("</code></pre>")

    body = "\n".join(out)

    # Build sidebar TOC from h2/h3 headings
    toc = []
    for m in re.finditer(r'<h([23]) id="([^"]+)">(.+?)</h\1>', body):
        lvl  = int(m.group(1))
        sid  = m.group(2)
        text = re.sub(r"<[^>]+>", "", m.group(3))
        indent_cls = ' class="toc-l3"' if lvl == 3 else ""
        toc.append(f'<li{indent_cls}><a href="#{sid}">{_esc(text)}</a></li>')

    return _HTML_TEMPLATE \
        .replace("{{TITLE}}",  _esc(title)) \
        .replace("{{TOC}}",    "\n".join(toc)) \
        .replace("{{BODY}}",   body)


def node_html_export(state: BlogState) -> BlogState:
    """Convert Markdown → polished standalone HTML. Pure Python, no LLM."""
    if state.get("error"):
        return state
    md    = state.get("blog_markdown", "")
    title = f"{state['model_name']}: A Complete Technical Deep Dive"
    html  = _md_to_html(md, title, images=state.get("images", []))
    return {**state, "blog_html": html}


# ══════════════════════════════════════════════════════════════════════════════
# HTML TEMPLATE
# ══════════════════════════════════════════════════════════════════════════════

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{TITLE}}</title>
<!-- MathJax for LaTeX rendering -->
<script>
window.MathJax = {
  tex: {
    inlineMath: [['$','$'],['\\\\(','\\\\)']],
    displayMath: [['$$','$$'],['\\\\[','\\\\]']]
  },
  svg: { fontCache: 'global' }
};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
<!-- Syntax highlighting -->
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/atom-one-dark.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
<script>document.addEventListener('DOMContentLoaded', () => hljs.highlightAll());</script>
<style>
:root {
  --bg: #07070f;
  --surface: #0e0e1c;
  --surface2: #131325;
  --border: #1e1e32;
  --a1: #a78bfa;
  --a2: #38bdf8;
  --a3: #34d399;
  --text: #d4d4e8;
  --muted: #6b7280;
  --code-bg: #0a0a18;
  --r: 10px;
}
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  font-size: 16px;
  line-height: 1.85;
  display: grid;
  grid-template-columns: 270px 1fr;
  min-height: 100vh;
}

/* ── TOC Sidebar ── */
#toc {
  position: sticky;
  top: 0;
  height: 100vh;
  overflow-y: auto;
  background: var(--surface);
  border-right: 1px solid var(--border);
  padding: 2rem 1rem 2rem 1.2rem;
  scrollbar-width: thin;
  scrollbar-color: var(--border) transparent;
}
#toc::-webkit-scrollbar { width: 4px; }
#toc::-webkit-scrollbar-track { background: transparent; }
#toc::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
#toc h2 {
  font-size: .58rem;
  text-transform: uppercase;
  letter-spacing: .18em;
  color: var(--muted);
  margin-bottom: 1rem;
  font-family: monospace;
}
#toc ul { list-style: none; }
#toc li { margin: .15rem 0; }
#toc a {
  color: var(--muted);
  text-decoration: none;
  font-size: .74rem;
  display: block;
  padding: .22rem .6rem;
  border-radius: 5px;
  border-left: 2px solid transparent;
  transition: all .15s ease;
  line-height: 1.4;
}
#toc a:hover, #toc a.active {
  color: var(--a1);
  border-left-color: var(--a1);
  background: rgba(167,139,250,.07);
}
#toc li.toc-l3 a {
  padding-left: 1.5rem;
  font-size: .68rem;
  color: #4b5563;
}
#toc li.toc-l3 a:hover, #toc li.toc-l3 a.active {
  color: var(--a2);
  border-left-color: var(--a2);
}

/* ── Main Content ── */
main {
  max-width: 840px;
  padding: 3rem 2.5rem 6rem;
  margin: 0 auto;
  width: 100%;
}

/* ── Typography ── */
h1 {
  font-size: 2.2rem;
  font-weight: 800;
  line-height: 1.15;
  margin-bottom: .7rem;
  background: linear-gradient(135deg, var(--a1), var(--a2), var(--a3));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}
h2 {
  font-size: 1.35rem;
  font-weight: 700;
  color: var(--a1);
  margin: 2.8rem 0 .85rem;
  padding-bottom: .4rem;
  border-bottom: 1px solid var(--border);
}
h3 {
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--a2);
  margin: 2rem 0 .55rem;
}
h4 {
  font-size: .95rem;
  font-weight: 600;
  color: var(--a3);
  margin: 1.3rem 0 .4rem;
}
p { color: var(--text); margin-bottom: 1.1rem; }
a { color: var(--a2); text-decoration: none; }
a:hover { text-decoration: underline; }
strong { color: #e8e8f8; }
em { color: var(--a1); }
hr { border: none; border-top: 1px solid var(--border); margin: 2.5rem 0; }

blockquote {
  border-left: 3px solid var(--a1);
  padding: .7rem 1.2rem;
  background: rgba(167,139,250,.05);
  border-radius: 0 8px 8px 0;
  color: var(--muted);
  font-style: italic;
  margin: 1.2rem 0;
}

ul, ol { padding-left: 1.6rem; margin-bottom: 1.1rem; }
li { margin: .35rem 0; color: var(--text); }
li::marker { color: var(--a1); }

/* ── Code ── */
pre {
  background: var(--code-bg) !important;
  border: 1px solid var(--border);
  border-radius: var(--r);
  padding: 1.3rem;
  overflow-x: auto;
  margin: 1.3rem 0;
  font-size: .82rem;
  line-height: 1.65;
  position: relative;
}
code {
  background: rgba(255,255,255,.06);
  color: var(--a2);
  border-radius: 4px;
  padding: .1em .4em;
  font-family: 'Cascadia Code', 'Fira Code', 'JetBrains Mono', monospace;
  font-size: .84em;
  border: 1px solid var(--border);
}
pre code { background: transparent; border: none; padding: 0; color: inherit; }

/* Copy button on code blocks */
.copy-btn {
  position: absolute;
  top: .6rem;
  right: .6rem;
  background: var(--border);
  color: var(--muted);
  border: none;
  border-radius: 4px;
  padding: .2rem .55rem;
  font-size: .65rem;
  cursor: pointer;
  font-family: monospace;
  letter-spacing: .04em;
  transition: all .2s;
}
.copy-btn:hover { background: var(--a1); color: #fff; }

/* ── Tables ── */
.table-wrap {
  overflow-x: auto;
  margin: 1.3rem 0;
  border-radius: var(--r);
  border: 1px solid var(--border);
}
table { width: 100%; border-collapse: collapse; font-size: .87rem; }
th {
  background: #13102a;
  color: var(--a1);
  padding: .7rem 1rem;
  text-align: left;
  font-family: monospace;
  font-size: .68rem;
  text-transform: uppercase;
  letter-spacing: .08em;
  border-bottom: 1px solid var(--border);
}
td {
  padding: .6rem 1rem;
  border-bottom: 1px solid var(--border);
  color: var(--text);
  vertical-align: top;
}
tr:last-child td { border-bottom: none; }
tr:hover td { background: rgba(255,255,255,.02); }

/* ── Images ── */
.blog-img {
  margin: 1.8rem 0;
  border-radius: var(--r);
  overflow: hidden;
  border: 1px solid var(--border);
  background: var(--surface2);
  text-align: center;
}
.blog-img img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
  max-height: 420px;
  object-fit: contain;
  padding: .5rem;
}
.blog-img figcaption {
  padding: .5rem 1rem .7rem;
  font-size: .75rem;
  color: var(--muted);
  font-style: italic;
  border-top: 1px solid var(--border);
  background: var(--surface);
}

/* ── Meta badges ── */
.meta-row {
  display: flex;
  gap: .5rem;
  flex-wrap: wrap;
  margin: .5rem 0 1.8rem;
}
.badge {
  display: inline-block;
  padding: .2rem .75rem;
  border-radius: 20px;
  font-family: monospace;
  font-size: .62rem;
  font-weight: 700;
  letter-spacing: .05em;
}
.bp { background: #13102a; border: 1px solid #6d28d9; color: var(--a1); }
.bb { background: #0a0f22; border: 1px solid #1d4ed8; color: var(--a2); }
.bg { background: #0a1f16; border: 1px solid #059669; color: var(--a3); }
.bo { background: #1a0f00; border: 1px solid #d97706; color: #fbbf24; }

/* ── Responsive ── */
@media (max-width: 768px) {
  body { grid-template-columns: 1fr; }
  #toc { display: none; }
  main { padding: 1.5rem 1rem 4rem; }
  h1 { font-size: 1.7rem; }
}
@media print {
  body { display: block; background: white; color: black; }
  #toc { display: none; }
  main { max-width: 100%; padding: 1rem; }
  h1, h2, h3 { color: black !important; -webkit-text-fill-color: black !important; }
}
</style>
</head>
<body>
<nav id="toc">
  <h2>Contents</h2>
  <ul>{{TOC}}</ul>
</nav>
<main>
<div class="meta-row">
  <span class="badge bp">&#129504; LLaMA-3.3-70B</span>
  <span class="badge bb">&#9889; Groq API</span>
  <span class="badge bg">&#10003; ArXiv Grounded</span>
  <span class="badge bo">&#128209; Research Blog</span>
</div>
{{BODY}}
</main>
<script>
(function() {
  // Active TOC highlight on scroll
  const headings = document.querySelectorAll('h2[id], h3[id]');
  const tocLinks = document.querySelectorAll('#toc a');

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          tocLinks.forEach(l => l.classList.remove('active'));
          const active = document.querySelector('#toc a[href="#' + entry.target.id + '"]');
          if (active) active.classList.add('active');
        }
      });
    },
    { rootMargin: '-15% 0px -75% 0px' }
  );

  headings.forEach(h => observer.observe(h));

  // Copy buttons on code blocks
  document.querySelectorAll('pre').forEach(pre => {
    const btn = document.createElement('button');
    btn.className = 'copy-btn';
    btn.textContent = 'copy';
    btn.onclick = () => {
      navigator.clipboard.writeText(pre.querySelector('code')?.innerText || pre.innerText)
        .then(() => { btn.textContent = 'copied!'; setTimeout(() => btn.textContent = 'copy', 2000); });
    };
    pre.style.position = 'relative';
    pre.appendChild(btn);
  });
})();
</script>
</body>
</html>
"""


# ══════════════════════════════════════════════════════════════════════════════
# ROUTING
# ══════════════════════════════════════════════════════════════════════════════

def _ok(state: BlogState, nxt: str) -> str:
    return "err" if state.get("error") else nxt

def r1(s): return _ok(s, "extraction")
def r2(s): return _ok(s, "validation")
def r3(s): return _ok(s, "blog_gen")
def r4(s): return _ok(s, "img_inject")
def r5(s): return _ok(s, "html_export")

def node_err(state: BlogState) -> BlogState:
    return state


# ══════════════════════════════════════════════════════════════════════════════
# GRAPH
# ══════════════════════════════════════════════════════════════════════════════

def build_graph():
    g = StateGraph(BlogState)
    g.add_node("query_expansion", node_query_expansion)
    g.add_node("retrieval",       node_retrieval)
    g.add_node("extraction",      node_extraction)
    g.add_node("validation",      node_validation)
    g.add_node("blog_gen",        node_blog_generation)
    g.add_node("img_inject",      node_image_injection)
    g.add_node("html_export",     node_html_export)
    g.add_node("err",             node_err)

    g.set_entry_point("query_expansion")
    g.add_edge("query_expansion",  "retrieval")
    g.add_conditional_edges("retrieval",  r1, {"err": "err", "extraction":  "extraction"})
    g.add_conditional_edges("extraction", r2, {"err": "err", "validation":  "validation"})
    g.add_conditional_edges("validation", r3, {"err": "err", "blog_gen":    "blog_gen"})
    g.add_conditional_edges("blog_gen",   r4, {"err": "err", "img_inject":  "img_inject"})
    g.add_conditional_edges("img_inject", r5, {"err": "err", "html_export": "html_export"})
    g.add_edge("html_export", END)
    g.add_edge("err",         END)
    return g.compile()


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

STEP_NODE_MAP = {
    0: "query_expansion",
    1: "retrieval",
    2: "extraction",
    3: "validation",
    4: "blog_gen",
    5: "img_inject",
    6: "html_export",
}

STEP_LABELS = [
    "Query Expansion",
    "ArXiv + Knowledge Retrieval",
    "Information Extraction",
    "Fact Validation",
    "Blog Generation (3 parts)",
    "Image Injection",
    "HTML Export",
]


def run_blog_pipeline(
    model_name: str,
    on_step: Optional[Callable] = None,
) -> dict:
    """
    Run full 7-node pipeline.
    Returns Markdown, standalone HTML, ArXiv papers, images, and metadata.

    Keys returned:
        blog_markdown, blog_html, error, error_step,
        queries, doc_count, used_pinecone, arxiv_count,
        arxiv_papers, images
    """
    app  = build_graph()
    init: BlogState = {
        "model_name":     model_name,
        "queries":        [],
        "arxiv_papers":   [],
        "pinecone_docs":  [],
        "llm_knowledge":  "",
        "extracted_info": "",
        "validated_info": "",
        "images":         [],
        "blog_markdown":  "",
        "blog_html":      "",
        "error":          None,
        "error_step":     None,
    }
    final = dict(init)

    for event in app.stream(init):
        node_name = list(event.keys())[0]
        update    = event[node_name]
        for idx, name in STEP_NODE_MAP.items():
            if name == node_name:
                if on_step:
                    on_step(idx, idx)
                break
        if isinstance(update, dict):
            final = {**final, **update}

    return {
        "blog_markdown": final.get("blog_markdown", ""),
        "blog_html":     final.get("blog_html", ""),
        "error":         final.get("error"),
        "error_step":    final.get("error_step", 0),
        "queries":       final.get("queries", []),
        "doc_count":     len(final.get("pinecone_docs", [])),
        "used_pinecone": len(final.get("pinecone_docs", [])) > 0,
        "arxiv_count":   len(final.get("arxiv_papers", [])),
        "arxiv_papers":  final.get("arxiv_papers", []),
        "images":        final.get("images", []),
    }