# 🧠 AI Research Blog Generator v2

A **research-paper quality** AI model blog generator powered by **Qwen-QwQ-32B** via Groq, orchestrated with **LangGraph**, and optionally augmented by **Pinecone** vector retrieval.

---

## What It Does

Enter any AI model name (BERT, GPT-4, LLaMA 3, Mistral, Gemma, DeepSeek, Qwen, etc.) and get a **2000+ word comprehensive technical blog post** covering:

- Abstract & Introduction
- Architecture deep dive (layers, heads, dims, attention type, positional encoding, normalization)
- Mathematical formulations (LaTeX equations)
- Training methodology (data, objective, hardware, alignment)
- Benchmark results (MMLU, HumanEval, GSM8K, etc.) in Markdown tables
- Limitations & failure modes
- Model comparison tables
- Variants & ecosystem
- References & further reading

---

## Architecture

```
User Input (model name)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│                     LangGraph Pipeline                       │
│                                                              │
│  1. Query Expansion  →  Generate 7 targeted search queries  │
│         │                                                    │
│  2. Hybrid Retrieval → Pinecone (optional) +                │
│         │               LLM Knowledge Synthesis             │
│         │                                                    │
│  3. Deep Extraction  → Structure into 12 technical fields   │
│         │                                                    │
│  4. Fact Validation  → Anti-hallucination with smart pass   │
│         │                                                    │
│  5. Blog Generation  → Research-paper quality Markdown      │
│         │                                                    │
│  6. Final Polish     → Formatting & cleanup                 │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
   Rendered Blog (2000+ words, LaTeX math, tables, sections)
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set environment variables

Create a `.env` file:

```env
GROQ_API_KEY=gsk_your_groq_key_here
PINECONE_API_KEY=pcsk_your_pinecone_key_here   # optional
PINECONE_INDEX_NAME=ai-models-kb               # optional
```

**Only `GROQ_API_KEY` is required.** Pinecone is optional — the pipeline works fully without it using the LLM's own knowledge.

### 3. (Optional) Populate Pinecone index

If you have a Pinecone account, run this once to seed the knowledge base:

```bash
python populate_index.py
```

This adds structured knowledge about BERT, GPT-4, LLaMA, Mistral, Gemma, Qwen, DeepSeek, and GPT-3.

### 4. Run the app

```bash
streamlit run app.py
```

---

## Model: Qwen-QwQ-32B

This app uses **Qwen-QwQ-32B** (`qwen-qwq-32b`) served via Groq's ultra-fast inference API. QwQ-32B is Alibaba's reasoning-specialized model, excellent at:

- Complex technical analysis and synthesis
- Mathematical formulation
- Structured, detailed writing
- Following complex multi-section prompts

Get a free Groq API key at: https://console.groq.com

---

## Key Improvements (v2 vs v1)

| Feature | v1 | v2 |
|---|---|---|
| Model | LLaMA 3.1 8B | **Qwen-QwQ-32B** |
| Pinecone failure | Blocks pipeline | **Graceful fallback** |
| Blog depth | ~500 words | **2000+ words** |
| Math formulas | None | **LaTeX equations** |
| Comparison tables | None | **Markdown tables** |
| Architecture detail | Basic | **Layer/head/dim specific** |
| Benchmark data | Sometimes missing | **Dedicated benchmark section** |
| Anti-hallucination | Over-aggressive (blocked valid content) | **Smart — keeps plausible content** |
| Known models | 4 models in KB | **8+ models, 6 categories each** |
| Word count display | None | **Shown after generation** |
| Query visibility | Hidden | **Expandable section** |

---

## File Structure

```
├── app.py              # Streamlit UI
├── pipeline.py         # LangGraph pipeline (6 nodes)
├── populate_index.py   # Pinecone knowledge base seeder
├── requirements.txt    # Python dependencies
├── .env                # API keys (create this)
└── README.md           # This file
```

---

## Supported Models (best results)

The app works for **any AI model** but produces especially detailed output for:

- **Transformers**: BERT, RoBERTa, ALBERT, DistilBERT
- **OpenAI**: GPT-2, GPT-3, GPT-4, GPT-4o, ChatGPT
- **Meta**: LLaMA 1/2/3, Code Llama, Llama Guard
- **Mistral**: Mistral 7B, Mixtral 8x7B, Mistral Large
- **Google**: Gemma, Gemma 2, PaLM 2, Gemini
- **Alibaba**: Qwen, Qwen 2, Qwen 2.5, QwQ-32B
- **DeepSeek**: DeepSeek-V2/V3, DeepSeek-R1
- **Anthropic**: Claude 2, Claude 3, Claude 3.5
- **Others**: Falcon, BLOOM, OPT, T5, GPT-Neo, Phi, Command R

---

## Limitations

- Qwen-QwQ-32B may be slower than smaller models (~30–90s per blog)
- Very obscure or newly released models may have limited LLM knowledge
- Pinecone retrieval requires sentence-transformers installed
- LaTeX rendering in Streamlit requires the `streamlit-katex` extension or is displayed as raw LaTeX