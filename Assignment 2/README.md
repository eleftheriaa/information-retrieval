# Assignment 2: AI-Enhanced Search Engine

This part adds neural and generative models to the search engine from [Assignment 1](../Assignment%201/), to give more relevant results.

## Pipeline

1. **BM25 retrieval** gets the top 500 documents. We tried 100, but it often missed very relevant results.
2. **Neural reranking** reorders them with the cross-encoder [`mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1), which reads the query and the document together.
3. **Answer generation (RAG)** sends the top reranked document to an LLM. If the answer is not in the document, the model says it does not know.

## Extra features

These are in `backend/src/optional/` and are not needed to run the main system.

- **Query expansion:** an LLM adds related terms, which helps with short or unclear queries.
- **Embedding-based "more like this":** finds similar documents using 384-dimensional vectors and cosine similarity.
- **Snippets:** shows the most relevant paragraph of each document.

## Project structure

```
Assignment 2/
├── backend/
│   ├── core/              # memory monitor, logger, base models
│   ├── entrypoints/
│   │   ├── api/           # app.py, model.py, routes/
│   │   ├── asgi.py
│   │   └── cli.py         # indexing
│   └── src/
│       ├── indexer/       # indexer.py, spimi.py, forward_index.py, tokenizer.py
│       ├── searcher/      # bm25_searcher.py, neural_reranker.py,
│       │                  # relevance_feedback.py, searcher_AI.py
│       ├── rag/           # llm_client.py
│       └── optional/      # query_expansion.py, embedding_searcher.py,
│                          # snippet_extractor.py, embedding_generator.ipynb
├── index_data/            # index and embeddings
├── web/                   # Flutter app
│   ├── assets/
│   └── lib/               # main.dart, constant/, services/, widgets/
├── pyproject.toml
├── setup.sh
└── uv.lock
```

The code follows a Ports and Adapters architecture.

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Git and SQLite
- [Flutter SDK](https://docs.flutter.dev/get-started/install) and Chrome
- A [Groq API key](https://console.groq.com/keys) for RAG and query expansion
- A GPU is optional (faster reranking and embeddings)

## Setup

### Quick start

```bash
chmod +x setup.sh
./setup.sh
```

### Manual setup

```bash
uv sync
uv pip install -e .
uv run pre-commit install   # optional
```

There is no need to activate a virtual environment. Run commands with `uv run`.

### API key

```bash
export GROQ_API_KEY="your_key_here"
```

### Index files

Indexing the full collection takes a long time, so we provide the [ready-made files](https://drive.google.com/drive/folders/1qS6GFtc_Pn0ToRhyhEdiu383dhAgIV8q). Download them into `Assignment 2/index_data/`.

### Embeddings (optional)

"More like this" needs `document_embeddings.npy` and `doc_id_to_embedding_index.json` in `index_data/`. You can download them from the link above, or create them on Kaggle:

1. Create a notebook and upload `forward_index.db` as a dataset.
2. Turn on a GPU (for example P100).
3. Run `backend/src/optional/embedding_generator.ipynb`.
4. Download the two files into `index_data/`.

## Run

Start the API:

```bash
uv run uvicorn backend.entrypoints.asgi:app --reload
```

- Web interface: http://localhost:8000
- API documentation: http://localhost:8000/docs

Start the Flutter app:

```bash
cd web
flutter pub get
flutter config --enable-web   # only once
flutter run -d chrome
```

## Code quality

The code is written to work with `ruff` (linting) and `pyright` (type checking).
