# About this Folder "Optional"

This directory contains optional components additional capabilities like **semantic snippets**, **embedding-based feedback** and **query expansion**.
## Prerequisite: Semantic Index Generation

The semantic search features rely on pre-computed document embeddings. This step **must** be executed externally, as it is a time and resource-intensive process.

### Step 1: Run the Embedding Script on Kaggle

1.  **Open Kaggle Notebook:** Create a new Python notebook in Kaggle.
2.  **Upload/Import Database:** Ensure the `forward_index.db` file (or a link to its dataset) is added to the notebook environment as a dataset.
3.  **Run Script:** Copy the code from the `generate_embeddings_kaggle.py` script (or equivalent file) into the notebook.
4.  **Enable GPU:** In the Notebook Settings, set the **Accelerator** to a GPU (e.g. P100) for fast computation.
5.  **Execution:** Run the script. It will generate the following two required index files:
    * `document_embeddings.npy`
    * `doc_id_to_embedding_index.json`

### Step 2: Download and Place Index Files

After the Kaggle script successfully completes, download the two files and place them directly into your local search engine's index folder called "index_data"

## Components in this Folder



### 1. `embedding_searcher.py` (Relevance Feedback)

* **Purpose:** Implements the **"More Like This"** feature, which allows a user to find other documents highly similar to a document they select.
* **Mechanism:** It performs a search using the pre-computed document vectors (`document_embeddings.npy`) to identify the closest documents in the similarity space.
* **Indexing:** The `doc_id_to_embedding_index.json` file is used to accurately map the database's document IDs to their correct position within the large vector index file.

### 2. `snippet_extraction.py` (Semantic Snippet Generation)

* **Purpose:** Generates a concise and highly relevant preview (`snippet`) for documents in the search results.
* **Mechanism (Query Search):** When a user performs a search, this component uses the query to find and extract the most relevant sentences from the full document text, providing a highly targeted preview.
* **Integration:** It requires the `bm25_searcher` to fetch the full document text from the `forward_index.db` before the extraction can occur.

### 3. `query_expansion.py`

* **Purpose:** Implements **Query Expansion** (QE) as an optional feature, allowing the user to augment their search query with semantically related terms for improved retrieval.
* **Mechanism:** It uses a Large Language Model (LLM)—configured for the **Groq API**—to perform **Task-Specific Prompt Expansion**. The LLM takes the user's short query and generates a list of 5-7 highly relevant synonyms and technical concepts.
* **Integration:** The generated terms are appended to the original query, which is then passed to the BM25 searcher. This process increases the number of relevant documents retrieved by bridging the lexical gap.
* **Configuration:** The component reuses the existing configuration (API key, URL, Model) from the central `RAGGenerator` class to ensure consistent LLM settings and simplify deployment.
