# Winder (Raycast Extension)

![Winder Search UI](assets/images/hero.png)

*Hero: The main 'Search' command interface showing diverse results (PDFs, Images, Code) for a query like 'meeting notes' or 'project schema'.*

Semantic desktop search powered by Gemini embeddings + ChromaDB.

It supports text and image query modes across:

- Images
- Audio
- PDF
- Text and docs
- Video
- Code

## Setup

1. Install dependencies:

```bash
npm install
pip install google-genai chromadb pymupdf
```

2. Add your Gemini API key in Raycast Extension Preferences:
- Preference key: `geminiApiKey`
- You can create one at <https://aistudio.google.com>

![Raycast Preferences Setup](assets/images/preferences.png)

*Setup: The Raycast Extension Preferences pane showing the 'Gemini API Key' field.*

3. Start development mode:

```bash
npm run dev
```

Then run the Raycast commands:
- `Index`
- `Search`

### Command Overview

| Indexing Process | Search Results |
| :--- | :--- |
| ![Index Command in Action](assets/images/indexing.png) | ![Search UI with Results](assets/images/search.png) |
| *Index: The 'Index' command running, showing the progress bar and file count (e.g., 'Indexing 42/131 files').* | *Search UI: Results list highlighting the **Green (≥85%)** and **Yellow (60-84%)** confidence indicators.* |

## How It Works


- `Index` scans the configured folder (default: Desktop), computes embeddings, and stores vectors in ChromaDB.
- Incremental indexing skips unchanged files.
- `Search` runs semantic retrieval and returns ranked matches.
- Image search is available from the Search command (`Cmd+I` action).

![Multimodal Search](assets/images/multimodal.png)

*Multimodal: The 'Search' command after pressing `Cmd+I` to toggle image query mode, showing an image search result.*

## Data Storage


- Chroma DB: `~/.desktop_search_db/`
- Index state: `~/.desktop_search_db/index_state.json`
- Error log: `~/.desktop_search_db/error_log.txt`

## Performance

Winder uses a two-phase hybrid search approach to deliver instant feedback while computing deep semantic matches in the background.

1. **Phase 1: Instant Local Keyword Search**
   * Uses an in-memory cache of the index state (`index_state.json`).
   * Performs BM25 lexical scoring, filename priority matching, path-segment scoring, and bigram fuzzy matching entirely in Node.js.
   * **Latency:** ~1-5ms (appears instantly on every keystroke).

2. **Phase 2: Semantic Search & Fusion**
   * Computes Gemini embeddings for the query and queries ChromaDB.
   * Merges results with the keyword candidates using Reciprocal Rank Fusion (RRF).
   * Semantic search is debounced to avoid hammering the Python process or API.

### Latency Benchmark (131 indexed files)

Measured across 3 queries × 3 runs (`assets/benchmark.py` → [`benchmark_results.json`](benchmark_results.json)):

| Search Mode | Avg Latency | Description |
| :--- | :--- | :--- |
| **Keyword (Cached)** | **~3.2 ms** | In-memory token/bigram search |
| **Keyword (Cold)** | ~12.1 ms | Read + parse JSON, then token search |
| **Semantic** | ~1371 ms | Gemini API call + ChromaDB retrieval |
| **Hybrid (Merged)** | ~1089 ms | Full pipeline with RRF merge |

### Retrieval Quality Benchmark (50 queries, 39 indexed files)

Evaluated over 50 diverse queries spanning exact filenames, concept lookups, poetic/semantic-only queries, hybrid queries, and broad topics (`tests/benchmark_retrieval.py` + `tests/query_dataset.json` → [`benchmark_retrieval_results.json`](benchmark_retrieval_results.json)):

| Mode | Recall@10 | MRR | Avg Latency | API Calls |
| :--- | :---: | :---: | :---: | :---: |
| **BM25 (Local Keyword)** | 0.836 (83.6%) | 0.789 | **12.9 ms** | **0** |
| **Hybrid RRF (BM25 + Gemini)** | **0.963 (96.3%)** | **0.887** | 1815.9 ms | 50 |

- **80.0% API calls avoidable (40/50 queries):** Local BM25 achieves 100% Recall@10 on 40 out of 50 queries with zero network latency or API cost.
- **+12.7% Recall@10 & +9.8% MRR with Hybrid RRF:** Fusing Gemini embeddings with BM25 lifts `semantic_only` and `algorithm_concept` Recall@10 to **1.000**.

#### Breakdown by Query Category

| Category | Queries | BM25 Recall@10 | BM25 MRR | Hybrid RRF Recall@10 | Hybrid RRF MRR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exact_filename` | 9 | 1.000 | 0.944 | 1.000 | 0.944 |
| `algorithm_concept` | 5 | 0.800 | 0.800 | **1.000** | **1.000** |
| `semantic_only` | 22 | 0.788 | 0.725 | **1.000** | **0.864** |
| `hybrid` | 8 | **0.958** | **0.938** | 0.896 | 0.875 |
| `broad_topic` | 6 | 0.635 | 0.583 | **0.831** | **0.806** |
| **Overall** | **50** | **0.836** | **0.789** | **0.963** | **0.887** |

### Running Benchmarks

```bash
# Latency benchmark
python assets/benchmark.py

# Retrieval quality benchmark (set GEMINI_API_KEY for hybrid/semantic evaluation)
python tests/benchmark_retrieval.py
```

## Notes

- Audio/video/image content is embedded via Gemini multimodal endpoints.
- PDF indexing uses PyMuPDF text extraction when available.
- UI results are filtered to show only confident matches (score >= 50%) and color-coded: **Green (≥85%)**, **Yellow (60-84%)**, **Gray (50-59%)**.
