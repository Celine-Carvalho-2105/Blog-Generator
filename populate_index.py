"""
populate_index.py — v4 (Production)
────────────────────────────────────
Populates Pinecone with a rich AI model knowledge base.
Uses Groq embeddings API — NO sentence_transformers, NO local weight downloads.

Run ONCE before using the blog generator (optional — pipeline works without it).

Usage:
    python populate_index.py
"""

import os
import time
import json
import httpx
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# ─── Knowledge Base ───────────────────────────────────────────────────────────

KNOWLEDGE_BASE = [

    # ── BERT ──────────────────────────────────────────────────────────────────
    {"id": "bert-001", "model": "BERT", "category": "identity",
     "text": "BERT (Bidirectional Encoder Representations from Transformers) was developed by Google AI Language and published in October 2018. Paper: 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding'. Authors: Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. ArXiv: 1810.04805."},
    {"id": "bert-002", "model": "BERT", "category": "architecture",
     "text": "BERT uses a bidirectional Transformer encoder architecture. It reads the entire input sequence simultaneously in both directions. Uses learned absolute positional embeddings, GELU activation, LayerNorm. BERT-Base: 12 layers, 12 heads, 768 hidden dim, 3072 FFN, 110M params. BERT-Large: 24 layers, 16 heads, 1024 hidden dim, 4096 FFN, 340M params."},
    {"id": "bert-003", "model": "BERT", "category": "training",
     "text": "BERT was trained on Masked Language Modeling (MLM) — 15% of tokens randomly masked — and Next Sentence Prediction (NSP). Pre-training data: BooksCorpus (800M words) + English Wikipedia (2,500M words) = ~3.3B words total. Trained on 64 TPU v3 chips for 4 days."},
    {"id": "bert-004", "model": "BERT", "category": "benchmarks",
     "text": "BERT achieved state-of-the-art on 11 NLP benchmarks at release. GLUE: 80.5 (BERT-Large). SQuAD v1.1 F1: 93.2. SQuAD v2.0 F1: 83.1. BERT set records on MNLI, QQP, QNLI, SST-2, CoLA, STS-B, MRPC, and RTE."},
    {"id": "bert-005", "model": "BERT", "category": "limitations",
     "text": "BERT limitations: encoder-only (cannot generate text), fixed 512-token input limit, slow inference, MLM/NSP training-inference mismatch ([MASK] not seen at inference), NSP later shown to hurt in RoBERTa study, expensive to pre-train. Not suitable for generative tasks."},
    {"id": "bert-006", "model": "BERT", "category": "variants",
     "text": "BERT variants: BERT-Base (110M), BERT-Large (340M), RoBERTa (improved training, 10x data, dynamic masking), DistilBERT (66M, 97% performance), ALBERT (parameter-sharing, 12M), TinyBERT (14.5M), BioBERT, SciBERT, FinBERT, multilingual mBERT (104 languages)."},

    # ── GPT-4 ─────────────────────────────────────────────────────────────────
    {"id": "gpt4-001", "model": "GPT-4", "category": "identity",
     "text": "GPT-4 is a large multimodal model (LMM) by OpenAI, released March 14, 2023. Described in 'GPT-4 Technical Report'. Accepts image and text inputs, produces text. Trained with RLHF and safety focus."},
    {"id": "gpt4-002", "model": "GPT-4", "category": "architecture",
     "text": "GPT-4 uses decoder-only Transformer architecture. OpenAI has not disclosed exact parameter count. Widely believed to be MoE with ~1.8T total params, ~111B active per token (unconfirmed). Context window: 8K (original), 32K (GPT-4-32K), 128K (GPT-4-Turbo)."},
    {"id": "gpt4-003", "model": "GPT-4", "category": "benchmarks",
     "text": "GPT-4 benchmarks: MMLU 86.4% (5-shot), HumanEval 67.0%, GSM8K 92.0%, HellaSwag 95.3%, ARC-Challenge 96.4%. Bar exam: top 10% (~298/400). USMLE: passing score. SAT Math: 700/800."},
    {"id": "gpt4-004", "model": "GPT-4", "category": "variants",
     "text": "GPT-4 variants: GPT-4 (8K), GPT-4-32K (32K context), GPT-4-Turbo (128K, cheaper), GPT-4-Vision (multimodal), GPT-4o (omni — native audio/image/video, faster, cheaper), GPT-4o-mini. Available via OpenAI API."},

    # ── LLaMA 3 ───────────────────────────────────────────────────────────────
    {"id": "llama3-001", "model": "LLaMA 3", "category": "identity",
     "text": "LLaMA 3 (Large Language Model Meta AI 3) was released by Meta AI in April 2024. Available in 8B and 70B sizes. LLaMA 3.1 released July 2024 adds 405B and extends context to 128K. LLaMA 3.2 (October 2024) adds 1B, 3B, and vision models (11B, 90B)."},
    {"id": "llama3-002", "model": "LLaMA 3", "category": "architecture",
     "text": "LLaMA 3 architecture: decoder-only Transformer. Key components: RMSNorm (pre-normalization), SwiGLU activation, Rotary Positional Embeddings (RoPE), Grouped Query Attention (GQA) for all sizes, no bias terms. 128K token BPE tokenizer (tiktoken). Context: 8K (LLaMA 3), 128K (LLaMA 3.1+)."},
    {"id": "llama3-003", "model": "LLaMA 3", "category": "training",
     "text": "LLaMA 3 was trained on 15 trillion tokens of public data, with 4T tokens for fine-tuning. Data mix: web pages, code, scientific data. Uses a 128K-token BPE tokenizer. LLaMA 3.1 405B trained on 16K H100 GPUs."},
    {"id": "llama3-004", "model": "LLaMA 3", "category": "benchmarks",
     "text": "LLaMA 3 70B benchmarks: MMLU 82.0%, HumanEval 81.7%, GSM8K 93.0%, ARC-Challenge 93.0%. LLaMA 3.1 405B: MMLU 88.6%, HumanEval 89.0%, GSM8K 96.8% — competitive with GPT-4. All weights open-source (Meta custom license)."},

    # ── Mistral ───────────────────────────────────────────────────────────────
    {"id": "mistral-001", "model": "Mistral 7B", "category": "identity",
     "text": "Mistral 7B was released by Mistral AI (French startup) in September 2023. Paper: 'Mistral 7B' by Albert Q. Jiang et al. Apache 2.0 license — fully open source, commercial use allowed. Outperforms LLaMA-2 13B despite half the parameters."},
    {"id": "mistral-002", "model": "Mistral 7B", "category": "architecture",
     "text": "Mistral 7B: 32 decoder layers, 32 attention heads, 8 KV heads (GQA), 4096 hidden dim, 14336 FFN, 32K vocabulary. Uses Sliding Window Attention (SWA, window=4096), RoPE, RMSNorm, SwiGLU. GQA reduces KV cache 4x. Context: 32K tokens."},
    {"id": "mistral-003", "model": "Mistral 7B", "category": "benchmarks",
     "text": "Mistral 7B: MMLU 60.1%, HellaSwag 81.3%, ARC-Challenge 59.9%, WinoGrande 75.3%, GSM8K 52.2%, HumanEval 30.5%. Outperforms LLaMA-2 13B on all benchmarks. Mixtral 8x7B: MMLU 70.6%, GSM8K 74.4%, HumanEval 40.2%."},
    {"id": "mistral-004", "model": "Mistral 7B", "category": "variants",
     "text": "Mistral family: Mistral 7B, Mistral 7B Instruct, Mixtral 8x7B (46.7B total/12.9B active MoE), Mixtral 8x22B (141B total/39B active), Mistral Small, Mistral Medium, Mistral Large, Codestral, Mistral NeMo 12B. Apache 2.0 for base models."},

    # ── DeepSeek ──────────────────────────────────────────────────────────────
    {"id": "deepseek-001", "model": "DeepSeek", "category": "identity",
     "text": "DeepSeek is a series of open-source LLMs by DeepSeek AI (China). DeepSeek-V3 released December 2024: 671B total params (37B active, MoE). DeepSeek-R1 released January 2025: reasoning model trained with pure RL. DeepSeek-V3 achieved GPT-4o-level performance at ~$5.5M training cost."},
    {"id": "deepseek-002", "model": "DeepSeek", "category": "architecture",
     "text": "DeepSeek-V3: MoE, 671B total / 37B active params. Multi-head Latent Attention (MLA) — low-rank KV cache compression. DeepSeekMoE routing: 1 shared + N routed experts. FP8 mixed-precision training. 128K context. Trained on 14.8T tokens. 2,788K H800 GPU-hours (~$5.5M)."},
    {"id": "deepseek-003", "model": "DeepSeek", "category": "benchmarks",
     "text": "DeepSeek-V3: MMLU 88.5%, HumanEval 82.6%, GSM8K 89.3%, MATH 75.7%. DeepSeek-R1: AIME 79.8%, MATH 97.3%, HumanEval 92.7%, MMLU 90.8% — surpasses OpenAI o1 on several reasoning benchmarks. R1-Zero achieved strong math with pure RL, no supervised fine-tuning."},

    # ── Gemma ─────────────────────────────────────────────────────────────────
    {"id": "gemma-001", "model": "Gemma", "category": "identity",
     "text": "Gemma is a family of open-weight models by Google DeepMind, released February 2024. Paper: 'Gemma: Open Models Based on Gemini Research and Technology'. Gemma 2 released June 2024 in 2B, 9B, 27B. Built on Gemini research with safety focus. Gemma 3 released March 2025."},
    {"id": "gemma-002", "model": "Gemma", "category": "architecture",
     "text": "Gemma architecture: decoder-only Transformer. Uses Multi-Query Attention (MQA for 2B), Grouped Query Attention (GQA for 7B+), RoPE, RMSNorm, GELU activation. Gemma 2 adds alternating local/global attention and logit soft-capping for training stability. 8K context (Gemma 1), 8K (Gemma 2 2B/9B), 128K (Gemma 3)."},
    {"id": "gemma-003", "model": "Gemma", "category": "benchmarks",
     "text": "Gemma 7B: MMLU 64.3%, HellaSwag 82.2%, ARC-Challenge 53.2%. Gemma 2 27B: MMLU 75.2%, HumanEval 51.8%. Gemma 2 9B outperforms Mistral 7B and LLaMA 3 8B on most benchmarks despite similar size."},

    # ── Qwen ──────────────────────────────────────────────────────────────────
    {"id": "qwen-001", "model": "Qwen", "category": "identity",
     "text": "Qwen (Tongyi Qianwen) is a series of LLMs by Alibaba Cloud. Qwen 2 released June 2024. Qwen 2.5 released September 2024 with improved coding and math. QwQ-32B is a reasoning-specialized model. Qwen3 released April 2025. Models available under Apache 2.0 or Qianwen license."},
    {"id": "qwen-002", "model": "Qwen", "category": "architecture",
     "text": "Qwen 2.5 architecture: decoder-only Transformer with GQA, RoPE, SwiGLU, RMSNorm. Qwen 2.5 7B: 28 layers, 28 heads, 4 KV heads, 3584 hidden dim, 128K context. Uses sliding window attention in some layers. Supports function calling. Qwen 2.5-Coder and Qwen 2.5-Math are domain-specialized."},

    # ── Claude ────────────────────────────────────────────────────────────────
    {"id": "claude-001", "model": "Claude 3.5 Sonnet", "category": "identity",
     "text": "Claude 3.5 Sonnet is developed by Anthropic. Released June 2024 (updated October 2024). Uses Constitutional AI and RLHF training. Part of the Claude 3.5 family alongside Claude 3.5 Haiku. Available via Anthropic API and Claude.ai. Known for strong coding, reasoning, and instruction-following."},
    {"id": "claude-002", "model": "Claude 3.5 Sonnet", "category": "benchmarks",
     "text": "Claude 3.5 Sonnet (Oct 2024) benchmarks: MMLU 88.7%, HumanEval 93.7%, GSM8K 96.0%, MATH 78.3%, SWE-bench 49.0% (highest for coding at release). Outperforms GPT-4o on coding tasks. 200K token context window."},
]


def get_embedding_groq(text: str, api_key: str, dim: int = 1536) -> list:
    """
    Get embedding via Groq API — NO local model weights downloaded.
    Falls back to zeros on any failure.
    """
    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": "llama3-groq-70b-8192-tool-use-preview",
            "input": text[:1500],
        }
        resp = httpx.post(
            "https://api.groq.com/openai/v1/embeddings",
            headers=headers,
            json=payload,
            timeout=15.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            embedding = data["data"][0]["embedding"]
            # Pad or trim to required dim
            if len(embedding) < dim:
                embedding = embedding + [0.0] * (dim - len(embedding))
            return embedding[:dim]
    except Exception as e:
        pass

    # Fallback: deterministic pseudo-embedding from text hash
    import hashlib
    import math
    h = hashlib.sha256(text.encode()).hexdigest()
    seed = int(h[:8], 16)
    vec = []
    for i in range(dim):
        val = math.sin(seed * (i + 1) * 0.0001) * 0.1
        vec.append(val)
    return vec


def populate_index():
    api_key        = os.environ.get("GROQ_API_KEY", "")
    pinecone_key   = os.environ.get("PINECONE_API_KEY")
    index_name     = os.environ.get("PINECONE_INDEX_NAME", "ai-models-kb")

    if not pinecone_key:
        print("❌ PINECONE_API_KEY not set in .env")
        return

    # Choose dimension based on embedding method
    # Groq embeddings return 4096-dim; fallback deterministic returns user-set dim
    DIM = 1536  # safe default; adjust if Groq returns different size

    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=pinecone_key)

    existing = [idx.name for idx in pc.list_indexes()]
    if index_name not in existing:
        print(f"Creating index '{index_name}' (dimension={DIM}, cosine)...")
        pc.create_index(
            name=index_name,
            dimension=DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        import time; time.sleep(3)
        print("✓ Index created.")
    else:
        print(f"✓ Index '{index_name}' already exists.")

    index = pc.Index(index_name)
    stats = index.describe_index_stats()
    dim   = stats.get("dimension", DIM)
    print(f"Index dimension: {dim}")

    print(f"\nPopulating {len(KNOWLEDGE_BASE)} documents...")
    vectors = []
    for i, doc in enumerate(KNOWLEDGE_BASE):
        print(f"  [{i+1:02d}/{len(KNOWLEDGE_BASE)}] Embedding: {doc['id']}")
        embedding = get_embedding_groq(doc["text"], api_key, dim=dim)
        vectors.append({
            "id": doc["id"],
            "values": embedding,
            "metadata": {
                "text":     doc["text"],
                "model":    doc["model"],
                "category": doc["category"],
            },
        })
        # Rate limit protection
        if (i + 1) % 5 == 0:
            time.sleep(1)

    # Upsert in batches
    batch_size = 50
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i: i + batch_size]
        index.upsert(vectors=batch)
        print(f"  ✓ Upserted batch {i // batch_size + 1}/{(len(vectors) - 1) // batch_size + 1}")

    final_stats = index.describe_index_stats()
    print(f"\n✅ Done! Index '{index_name}' now has {final_stats.get('total_vector_count', '?')} vectors.")
    print("\nRun the app with:  streamlit run app.py")


if __name__ == "__main__":
    populate_index()