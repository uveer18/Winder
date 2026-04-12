# Winder (Raycast Extension)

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

3. Start development mode:

```bash
npm run dev
```

Then run the Raycast commands:
- `Index`
- `Search`

## How It Works

- `Index` scans the configured folder (default: Desktop), computes embeddings, and stores vectors in ChromaDB.
- Incremental indexing skips unchanged files.
- `Search` runs semantic retrieval and returns ranked matches.
- Image search is available from the Search command (`Cmd+I` action).

## Data Storage

- Chroma DB: `~/.desktop_search_db/`
- Index state: `~/.desktop_search_db/index_state.json`
- Error log: `~/.desktop_search_db/error_log.txt`

## Notes

- Audio/video/image content is embedded via Gemini multimodal endpoints.
- PDF indexing uses PyMuPDF text extraction when available.
- Scores are cosine-similarity based and normalized for UI display.
