markdown
# RAG Document Q&A System

A production-style Retrieval-Augmented Generation (RAG) pipeline for grounded question-answering over PDF documents.

## The Problem
LLMs hallucinate when asked about specific, private document collections. This system grounds responses in verified source material rather than model memory.

## Architecture
PDF Document
↓
Text Extraction (PyPDF)
↓
Chunking (400 tokens, 50 token overlap)
↓
Embedding Generation (sentence-transformers/all-MiniLM-L6-v2)
↓
FAISS Vector Index
↓
Semantic Retrieval (top-k similarity search)
↓
Grounded Prompt Construction
↓
LLM Response (Anthropic Claude)

## Key Technical Decisions

**Chunk Size: 400 tokens with 50-token overlap**
Evaluated chunk sizes of 256, 400, and 512 tokens. 400 tokens with 50-token overlap produced the best retrieval precision across 20+ test queries. Smaller chunks lost context, larger chunks reduced embedding quality.

**Embedding Model: all-MiniLM-L6-v2**
Lightweight, fast, and performs well on semantic similarity tasks without requiring a GPU.

**Context Window Management**
Retrieves top-4 chunks by default. Balances providing enough context for accurate answers without overwhelming the LLM's attention window.

## Tech Stack
- Python 3.10+
- LangChain
- FAISS (Facebook AI Similarity Search)
- Sentence Transformers
- Anthropic Claude API
- PyPDF

## Setup

1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/rag-document-qa.git
cd rag-document-qa
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Add your API key to `.env`
ANTHROPIC_API_KEY=your_key_here

4. Run the pipeline
```bash
python rag_pipeline.py
```

## Results
- Measurably reduced hallucination rate compared to direct LLM queries
- Consistent, reproducible results across evaluation sets
- Modular architecture — each component is independently replaceable

## Author
Jatin Jaswani | [LinkedIn](https://linkedin.com/in/jatin-jaswani)