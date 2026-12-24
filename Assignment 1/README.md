# Assignment 1: Classic Search Engine

A complete Information Retrieval system that indexes and searches the Portuguese Wikipedia. It has a FastAPI backend and a Flutter web client.

## Features

- **SPIMI indexing** with a positional inverted index, built with less than 2 GB of memory
- **BM25 ranking** with adjustable parameters (default `k1=1.2`, `b=0.75`)
- **Relevance feedback** to find documents similar to a chosen one
- **Portuguese tokenizer** with lowercasing, stopword removal, stemming and length filtering (NLTK)
- **Web interface** for searching and reading documents
- **Fast search**, under 1 second per query

## Design

| Part | Description |
|---|---|
| Corpus loader | Reads the `.arrow` file with PyArrow, loading only the needed columns |
| Tokenizer | Used by both the indexer and the searcher, with its settings saved next to the index |
| Indexer | Writes partial SPIMI blocks and then merges them |
| Memory limit | `limit_memory.py` stops the program if it goes over 2 GB |
| Storage | JSON files and SQLite |
| Backend | REST API with FastAPI and Uvicorn |
| Frontend | Flutter Web |

## Project structure

```
Assignment 1/
├── backend/
│   ├── core/              # memory monitor, logger, base models
│   ├── entrypoints/
│   │   ├── cli.py         # indexing
│   │   ├── asgi.py        # FastAPI app
│   │   ├── server.py      # Uvicorn setup
│   │   └── routes/        # health check, search, response models
│   ├── src/
│   │   ├── indexer/       # spimi.py, tokenizer.py
│   │   ├── searcher/      # bm25_searcher.py, relevance_feedback.py, demo.py
│   │   └── corpus_loader.py
│   ├── index_data/        # generated index
│   ├── requirements.txt
│   └── pyproject.toml
└── web/                   # Flutter web client
```

## How to run

### 1. Get the corpus

Download [`ptwiki-articles-with-redirects.arrow`](https://www.dropbox.com/scl/fi/5jgmnyb6r6fqz1jheqogn/ptwiki-articles-with-redirects.arrow?rlkey=fp888qbb0v1urffhw5lcqlppd&st=prqkboqd&dl=0) and place it in `Assignment 1/`, next to `backend/`.

### 2. Set up the environment

From the `Assignment 1/` folder:

```bash
python -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
```

### 3. Build the index

```bash
python -m backend.entrypoints.cli
```

### 4. Start the API

```bash
python -m uvicorn backend.entrypoints.asgi:app --reload
```

The API runs at http://127.0.0.1:8000 and its documentation is at http://127.0.0.1:8000/docs.

### 5. Start the web app

In a new terminal:

```bash
cd web
flutter run -d chrome
```

## Index files

| File | Content |
|---|---|
| `blocks/` | Temporary SPIMI blocks |
| `final_index.json` | Inverted index (term → postings) |
| `doc_map.json` | Document IDs and page titles |
| `forward_index.json`, `forward_index.db` | Terms of each document |
| `term_offsets.json` | Byte positions for fast term lookup |
| `term_stats.json` | Term and document frequencies |
| `index_stats.json` | Statistics of the whole collection |
| `tokenizer_config.json` | Tokenizer settings |
| `bm25_params.json` | BM25 `k1` and `b` |
