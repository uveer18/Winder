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
```

2. Add your Gemini API key in Raycast Extension Preferences:
- Preference key: `geminiApiKey`
- You can create one at <https://aistudio.google.com>

![Raycast Preferences Setup](assets/images/preferences.png)

*Setup: The Raycast Extension Preferences pane showing the 'Gemini API Key' field (use a dummy key for the screenshot).*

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

### Benchmark Results (131 indexed files)

| Search Mode | Avg Latency | Description |
| :--- | :--- | :--- |
| **Keyword (Cached)** | **~3.2 ms** | In-memory token/bigram search |
| **Keyword (Cold)** | ~12.1 ms | Read + parse JSON, then token search |
| **Semantic** | ~1370 ms | Gemini API call + ChromaDB retrieval |
| **Hybrid (Merged)** | ~1089 ms | Full pipeline with RRF merge |

## Notes

- Audio/video/image content is embedded via Gemini multimodal endpoints.
- PDF indexing uses PyMuPDF text extraction when available.
- UI results are filtered to show only confident matches (score >= 50%) and color-coded: **Green (≥85%)**, **Yellow (60-84%)**, **Gray (50-59%)**.
