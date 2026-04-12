# Desktop Search â€” Raycast Extension

Semantic search over your Desktop folder using **Google Gemini `gemini-embedding-2-preview`** multimodal embeddings and **ChromaDB**.

Search by **text** or **image** across images, PDFs, text/docs, videos, and `.py`/`.cpp` code files.

---

## Setup

### 1. Install dependencies

```bash
cd raycast-desktop-search
npm install
```

### 2. Add your Gemini API key

Get one free at [aistudio.google.com](https://aistudio.google.com), then open Raycast â†’ Extension Preferences â†’ Desktop Search â†’ paste your key.

### 3. Load in development mode

```bash
npm run dev
```

Open Raycast and search for **"Index Desktop"** or **"Search Desktop"**.

---

## Commands

### `Search Desktop`
- Type a query and press **â†µ** to search
- Use the **type filter dropdown** (top-right) to filter by image / pdf / text / video / code
- Press **âŒ˜I** to switch to image search
- Double-click any result to open the file

### `Index Desktop`
- Press **â†µ** to index (incremental â€” only new/changed files are re-embedded)
- Press **âŒ˜â‡§R** to force re-index everything from scratch
- Live progress bar shown during indexing

---

## Preferences

| Preference | Description |
|---|---|
| **Gemini API Key** | Required. From [aistudio.google.com](https://aistudio.google.com) |
| **Desktop Folder Path** | Optional. Defaults to `~/Desktop` |

---

## File Types Supported

| Type  | Extensions |
|-------|-----------|
| Image | .jpg .jpeg .png .gif .bmp .webp .tiff |
| PDF   | .pdf |
| Text  | .txt .md .rtf .csv .json .xml .html .docx |
| Video | .mp4 .mov .avi .mkv .webm .wmv |
| Code  | .py .cpp |

---

## Where data is stored

- ChromaDB index: `~/.desktop_search_db/chroma/`
- Index state (file hashes): `~/.desktop_search_db/index_state.json`

---

## Notes

- **Videos** are uploaded to Google's Files API for embedding (needs internet)
- **PDF text extraction** requires `pdf-parse` (included in dependencies)
- Embeddings use **cosine similarity** â€” higher % = more relevant
- The index persists between Raycast restarts
