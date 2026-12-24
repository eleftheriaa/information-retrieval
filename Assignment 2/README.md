# Assignment 2 – AI-Enhanced Information Retrieval System

This project implements an **AI-enhanced Information Retrieval (IR) system** that combines classical retrieval models with modern neural and generative techniques.
The system was developed as part of *Assignment 2* in the course "Information Retrieval and Processing" and focuses on improving search relevance and user experience over a large Portuguese Wikipedia corpus.

---
## Prerequisites

Before running the project, make sure the following tools and requirements are available:

### Backend

Required Tools

	•	Python 3.10+
	
	•	uv (mandatory dependency manager)
	
Install from:

https://docs.astral.sh/uv/getting-started/installation/

	•	Git
	
	•	SQLite (used for the forward index)
	
## Frontend (Flutter Web)

- **Flutter SDK (stable channel)**
  
  Installation guide: https://docs.flutter.dev/get-started/install
  
- **Dart SDK** (comes bundled with Flutter)
  
- **Chrome browser** (required for running Flutter Web)
  
- Enable Flutter web support:
  ```bash
  flutter config --enable-web
  
Optional (Advanced Features)

	•	GPU support (recommended but not required)
	
Used only for:

	•	Embedding generation
	
	•	Neural reranking acceleration
	
	•	Kaggle account
	
Required only if you want to generate document embeddings externally

API Keys (Optional)

To enable RAG and Query Expansion, set one of the following environment variables:

export GROQ_API_KEY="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"
---
## Setup (Whole Project)

## Quick Start (Recommended)

To set up and run the project automatically:


chmod +x setup.sh

./setup.sh

1️⃣ Clone the Repository

git clone 

cd pri_2025_part1

2️⃣ Backend Setup (Python)

Install dependencies

uv sync

You do not need to activate a virtual environment manually.

Always prefix commands with uv run.

Install the project itself as an editable package so internal imports work correctly:

uv pip install -e .

Install pre-commit hooks (recommended)

uv run pre-commit install

---

## Project Structure

The project follows a clean architecture (Ports & Adapters) with a clear separation of concerns.

```text
backend/
├── entrypoints/
│   ├── api/
│   │   ├── app.py            # FastAPI application setup
│   │   ├── model.py          # Request / response schemas
│   │   └── routes/
│   │       ├── search.py     # Search endpoints
│   │       └── healthcheck.py
│   ├── asgi.py               # ASGI server entry point
│   └── dependencies.py       # Dependency injection setup
│
├── searcher/
│   ├── bm25_searcher.py      # BM25 lexical retrieval
│   ├── neural_reranker.py    # Cross-encoder reranking
│   └── relevance_feedback.py
│
├── rag/
│   └── llm_client.py         # Retrieval-Augmented Generation (RAG)
│
├── optional/
│   ├── query_expander.py     # LLM-based query expansion
│   ├── embedding_searcher.py
│   └── snippet_extractor.py
│
├── indexer/
│   ├── tokenizer.py
│   └── transformations.py
│
├── index_data/               # Pre-generated index & embeddings
│   ├── final_index.json
│   ├── forward_index.db
│   ├── document_embeddings.npy
│   └── doc_id_to_embedding_index.json
│
└── web/                       # Static web interface
```

Folder Responsibilities

	•	entrypoints/ – Application entry points (FastAPI, ASGI, DI)
	
	•	searcher/ – Core retrieval logic (BM25, reranking, feedback)
	
	•	rag/ – LLM-based answer generation
	
	•	optional/ – Advanced features (query expansion, embeddings, snippets)
	
	•	index_data/ – Pre-generated indexing artifacts
 ---
 
## Project Overview

The system follows a **multi-stage retrieval pipeline**:

1. **BM25 lexical retrieval** quickly finds documents that contain the query words
2. **Neural reranking** uses a cross-encoder model to rerank documents from bm25 algorithm
3. **Retrieval-Augmented Generation (RAG)** generates natural language answers to the user's query
4. **Query expansion** enriches the query with related terms to increase the number of relevant results
5. **Embedding-based relevance feedback** (“more like this” feature) finds similar documents
6. **Snippet extraction** preview of the most relevant paragraph per document

A **Flutter-based frontend** is used to interact with the backend search API.

---

### Core Components

### BM25 Retrieval

BM25 is used as the **initial retrieval stage**, efficiently searching the full document collection using lexical matching.
Its role is to quickly reduce the search space to a manageable number of candidate documents. Specifically BM25 retrieves the top 500 candidate documents.
This larger candidate set improves the quality of the neural reranking, as retrieving only 100 documents as a threshold was often insufficient to include highly relevant results.

---

### Neural Reranking

The top BM25 results are reranked using a **cross-encoder neural model**:

* Model: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
* The model processes the **query and document together**
* Produces a semantic relevance score
* Applied only to a small candidate set for efficiency

This step significantly improves result quality by capturing semantic relationships that BM25 cannot.

---

### Retrieval-Augmented Generation (RAG)

The RAG component creates a final answer in **natural language** using a Large Language Model (LLM) and the top reranked document.

* Only the most relevant document (ranked by the neural reranker) is used as context
* The document text is inserted directly into the prompt
* If the information is missing, the model explicitly says it does not know

---

### Optional Advanced Retrieval Components

The components described in this section are **optional extensions** of the core retrieval pipeline.
They are implemented in a separate folder named **`optional/`**, while the core components are organized as follows:

* **`searcher/`** → BM25 retrieval and neural reranking
* **`rag/`** → Retrieval-Augmented Generation (LLM-based answer generation)
* **`optional/`** → Query expansion, embedding-based relevance feedback, and semantic snippet extraction

These three optional components are not required to run the main search system, but they provide additional functionality and improved user experience when enabled.



### 1.Query Expansion

Query expansion reformulates the user’s original query by adding semantically related terms.

* Improves recall for short or ambiguous queries
* Helps retrieve documents that may not share exact keywords


### 2.Embedding-Based Relevance Feedback

Document embeddings allow the system to retrieve documents that are semantically similar, even if they use different words.

* Each document is represented as a fixed 384-dimensional vector
* Cosine similarity is used to measure relevance
* Enables “more like this” functionality beyond keyword overlap

#### Prerequisite: Semantic Index Generation (Optional)

This feature relies on **pre-computed document embeddings**, which require significant time and computational resources to generate.
For this reason, the embedding generation step is executed **externally** and is **not required** to run the core system.

The embedding index is generated using a GPU-enabled Kaggle notebook and produces the following files:

* `document_embeddings.npy`
* `doc_id_to_embedding_index.json`

These files must be placed inside the local `index_data/` directory in order to enable the embedding-based features.
#### External Embedding Generation (Kaggle)

To generate the embedding index:

1. Create a new Python notebook on **Kaggle**
2. Upload or attach the `forward_index.db` file as a dataset
3. Copy and run the embedding generation script provided in the project
4. Enable **GPU acceleration** (e.g., P100) in the notebook settings
5. Execute the script to generate the required files

After completion, download the generated files and place them in the local `index_data/` directory.
Otherwise someone can also acces these two files from the google drive link provided below.



### 3.Snippet Extraction

Instead of returning full documents, the system extracts the **most relevant paragraph** from each document.

* Improves readability
* Helps users quickly assess relevance

---

## Required Files (Indexing Artifacts)

Indexing the full Wikipedia collection is **computationally expensive** and **time-consuming**.
Additionally, some large intermediate blocks generated during indexing are not included in the repository.

For this reason, a pre-generated set of required files is provided to avoid running the indexing code part.

🔗 **Google Drive (index & auxiliary files):**
[https://drive.google.com/drive/folders/1qS6GFtc_Pn0ToRhyhEdiu383dhAgIV8q](https://drive.google.com/drive/folders/1qS6GFtc_Pn0ToRhyhEdiu383dhAgIV8q)

**Recommended usage:**
Download these files place them inside the "backend" folder with the name "index_data".

---

## Development Constraints

* **`uv` is mandatory** for dependency management 
* The codebase is written to be compatible with:

  * **ruff** (linting)
  * **pyright** (static type checking)

---

## Key Takeaway

This project demonstrates how traditional IR methods can be effectively combined with **neural ranking and LLM-based generation** to build a modern search engine with significantly improved relevance and usability.

---
## Usage

Running the Search API

Start the FastAPI server:

uv run uvicorn backend.entrypoints.asgi:app --reload

Once running:

	•	Static Web Interface: http://localhost:8000
	
	•	API Docs (Swagger): http://localhost:8000/docs
 
 Frontend Setup (Flutter Web)
 
 The Flutter frontend provides a web-based interface to interact with the Search API.
 
 1️⃣ Navigate to the Flutter directory
 
 cd web
 
 2️⃣ Install Flutter dependencies
 
 flutter pub get
 
 3️⃣ Enable Flutter Web (once)
 
 flutter config --enable-web
 
 4️⃣ Run the Flutter app
 
 flutter run -d chrome
 
 
