[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=20574072&assignment_repo_type=AssignmentRepo)
# PRI 2025 Practical classes
# Searchio: Portuguese Wikipedia Search Engine

A search engine for the Portuguese Wikipedia, built for the *Information Retrieval and Processing* (PRI 2025) course at the University of Aveiro.

The project was built in two parts. We first made a classic search engine from scratch, and then improved it with neural models and a Large Language Model.

| Folder | What it does | Main tools |
|---|---|---|
| [Assignment 1](Assignment%201/) | SPIMI indexing, BM25 ranking, relevance feedback, web interface | Python, PyArrow, NLTK, FastAPI, Flutter |
| [Assignment 2](Assignment%202/) | Neural reranking, answer generation (RAG), query expansion, embeddings, snippets | Python, cross-encoder, Groq, FastAPI, Flutter |

## How it works

```mermaid
flowchart LR
    Q[User query] --> E[Query expansion<br/>optional]
    E --> B[BM25 retrieval]
    B --> R[Neural reranker]
    R --> S[Results and snippets]
    R --> G[Generated answer]
```

This is the Assignment 2 pipeline. Assignment 1 covers the indexing and BM25 steps.

## Getting started

Each folder has its own README with setup and run instructions.

## Authors

- Eleftheria Solomonidi (130364)
- Nihal Fateen (129359)
## Teachers
- José Luís Oliveira - jlo@ua.pt
- Tiago Almeida - tiagomeloalmeida@ua.pt
