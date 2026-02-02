# RRF — Reciprocal Rank Fusion RAG

A Retrieval-Augmented Generation (RAG) system that uses **Reciprocal Rank Fusion (RRF)** to merge multiple ranked search results into a single, high-quality ranking.

## Key Idea

- Documents ranked high across multiple queries get more importance
- Exact score values don't matter — only rank position matters
- RRF combines results from different retrieval strategies (e.g., query expansion) without needing to normalize scores

## How It Works

1. **Query expansion** — Generate multiple search queries from the user's question
2. **Multi-retrieval** — Run similarity search for each query against the vector store
3. **RRF merging** — Fuse ranked lists using Reciprocal Rank Fusion
4. **Answer generation** — Use the top fused documents as context for the LLM

## Project Structure

```
├── main.py          # Simple LangChain chat example
├── indexing.py      # PDF loading, chunking, and Qdrant indexing
├── chat.py          # RAG pipeline with query expansion + RRF
├── docker-compose.yml
└── pyproject.toml
```

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (or pip)
- Docker (for Qdrant)

## Setup

1. **Install dependencies**

   ```bash
   uv sync
   ```

2. **Start Qdrant**

   ```bash
   docker compose up -d
   ```

3. **Configure environment**

   Create a `.env` file with your OpenAI API key:

   ```
   OPENAI_API_KEY=your-api-key
   ```

4. **Index documents**

   Place your PDF in the project root (e.g. `python.pdf`) and run:

   ```bash
   uv run python indexing.py
   ```

## Usage

Run the RAG chat:

```bash
uv run python chat.py
```

Then type your question at the prompt.

## Tech Stack

- **LangChain** — LLM orchestration, document loaders, vector stores
- **OpenAI** — GPT model and embeddings
- **Qdrant** — Vector database
- **PyPDF** — PDF loading
