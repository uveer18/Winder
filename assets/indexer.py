"""
Desktop Search Indexer
Indexes files from the Desktop folder into ChromaDB using gemini-embedding-2-preview (768-dim)
Supports: Images, PDFs, Text/Docs, Videos, .py, .cpp files
"""

import os
import sys
import json
import base64
import hashlib
import mimetypes
import time
from pathlib import Path
from datetime import datetime
from typing import Optional
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- Dependency check ---
try:
    import chromadb
    from google import genai
    from google.genai import types as genai_types
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install google-genai chromadb")
    sys.exit(1)

try:
    import fitz  # PyMuPDF for PDFs
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    print("[WARN] PyMuPDF not found. PDF text extraction disabled. Run: pip install pymupdf")

# ── Configuration ──────────────────────────────────────────────────────────────

CHROMA_DB_PATH = Path.home() / ".desktop_search_db"
COLLECTION_NAME = "desktop_files"
GEMINI_MODEL = "gemini-embedding-2-preview"
INDEX_STATE_FILE = CHROMA_DB_PATH / "index_state.json"

SUPPORTED_EXTENSIONS = {
    "image":  {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".svg", ".ico"},
    "audio":  {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".opus"},
    "pdf":    {".pdf"},
    "text":   {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".xml", ".html", ".htm",
               ".rtf", ".doc", ".docx", ".log", ".ini", ".cfg", ".toml", ".env"},
    "video":  {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv"},
    "code":   {".py", ".cpp", ".c", ".h", ".hpp", ".js", ".ts", ".jsx", ".tsx",
               ".go", ".rs", ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd",
               ".java", ".kt", ".swift", ".rb", ".php", ".lua", ".r",
               ".css", ".scss", ".less", ".sql", ".graphql", ".proto",
               ".dockerfile", ".makefile", ".cmake"},
}

ALL_EXTENSIONS = set().union(*SUPPORTED_EXTENSIONS.values())

IGNORED_DIRS = {
    "node_modules", "__pycache__", ".git", ".svn", ".hg",
    "env", "venv", ".venv", ".env",
    ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "dist", "build", "out", ".next", ".nuxt",
    ".idea", ".vscode", ".vs",
    "vendor", "bower_components",
    ".desktop_search_db", ".cache", "tmp", ".tmp",
}

IGNORED_EXTENSIONS = {".pyc", ".pyo", ".o", ".obj", ".dll", ".so", ".dylib", ".exe"}

def _is_ignored(path: Path) -> bool:
    """Check if a file should be skipped based on its path."""
    parts = set(path.parts)
    if parts & IGNORED_DIRS:
        return True
    if path.suffix.lower() in IGNORED_EXTENSIONS:
        return True
    return False

# ── Helpers ────────────────────────────────────────────────────────────────────

def file_hash(path: Path) -> str:
    """SHA256 of file content for change detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_index_state() -> dict:
    if INDEX_STATE_FILE.exists():
        with open(INDEX_STATE_FILE) as f:
            return json.load(f)
    return {}


def save_index_state(state: dict):
    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
    with open(INDEX_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def get_file_type(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    for ftype, exts in SUPPORTED_EXTENSIONS.items():
        if ext in exts:
            return ftype
    return None


def encode_file_base64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_pdf_text(path: Path) -> str:
    if not PDF_SUPPORT:
        return f"[PDF: {path.name} — install pymupdf for text extraction]"
    try:
        doc = fitz.open(str(path))
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text[:8000] if text else f"[PDF: {path.name} — no text extracted]"
    except Exception as e:
        return f"[PDF: {path.name} — error: {e}]"


def read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:8000]
    except Exception as e:
        return f"[Error reading {path.name}: {e}]"

# ── Gemini Embedding ───────────────────────────────────────────────────────────

def get_embedding(client: genai.Client, path: Path, file_type: str, retries: int = 3) -> Optional[list[float]]:
    """Get embedding from Gemini for a file with retry logic for 429 Rate Limits."""
    for attempt in range(retries):
        try:
            if file_type == "text" or file_type == "code":
                content = read_text_file(path)
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=content,
                    config=genai_types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=768
                    )
                )

            elif file_type == "pdf":
                with open(path, "rb") as f:
                    pdf_bytes = f.read()
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=genai_types.Content(
                        parts=[genai_types.Part(inline_data=genai_types.Blob(
                            mime_type="application/pdf", data=pdf_bytes
                        ))]
                    ),
                    config=genai_types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=768
                    )
                )

            elif file_type == "image":
                mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
                with open(path, "rb") as f:
                    image_bytes = f.read()
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=genai_types.Content(
                        parts=[genai_types.Part(inline_data=genai_types.Blob(
                            mime_type=mime, data=image_bytes
                        ))]
                    ),
                    config=genai_types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=768
                    )
                )

            elif file_type == "audio":
                mime = mimetypes.guess_type(str(path))[0] or "audio/mpeg"
                with open(path, "rb") as f:
                    audio_bytes = f.read()
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=genai_types.Content(
                        parts=[genai_types.Part(inline_data=genai_types.Blob(
                            mime_type=mime, data=audio_bytes
                        ))]
                    ),
                    config=genai_types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=768
                    )
                )

            elif file_type == "video":
                mime = mimetypes.guess_type(str(path))[0] or "video/mp4"
                with open(path, "rb") as f:
                    video_bytes = f.read()
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=genai_types.Content(
                        parts=[genai_types.Part(inline_data=genai_types.Blob(
                            mime_type=mime, data=video_bytes
                        ))]
                    ),
                    config=genai_types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=768
                    )
                )
            else:
                return None

            return response.embeddings[0].values

        except Exception as e:
            error_str = str(e)
            if "429" in error_str and attempt < retries - 1:
                print(f"    [WARN] Rate limit hit for {path.name}. Retrying in 33 seconds...")
                time.sleep(33)
                continue
            
            print(f"    [ERROR] Embedding failed for {path.name}: {e}")
            with open(CHROMA_DB_PATH / "error_log.txt", "a") as f:
                f.write(f"[{datetime.now().isoformat()}] get_embedding failed for {path.name}: {repr(e)}\n")
            return None

# ── Indexer ────────────────────────────────────────────────────────────────────

def index_desktop(target_path: str, force_reindex: bool = False):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set the GEMINI_API_KEY environment variable.")
        sys.exit(1)

    scan_path = Path(target_path)
    if not scan_path.exists():
        print(f"ERROR: Target folder not found at {scan_path}")
        sys.exit(1)

    print(f"Scanning: {scan_path}")

    # Init clients
    gemini_client = genai.Client(api_key=api_key)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

    # Get or create collection (no embedding_function — we supply embeddings directly)
    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        collection = chroma_client.create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    index_state = load_index_state() if not force_reindex else {}

    # Gather all supported files (recursive), skipping ignored dirs/extensions
    all_files = [
        p for p in scan_path.rglob("*")
        if p.is_file() and p.suffix.lower() in ALL_EXTENSIONS and not _is_ignored(p)
    ]

    print(f"Found {len(all_files)} supported files")

    # Separate files into: to-process vs already-indexed
    to_process = []
    skipped = 0
    skipped_files = []

    for p in all_files:
        str_path = str(p)
        ftype = get_file_type(p)
        if not ftype:
            continue
        current_hash = file_hash(p)
        if str_path in index_state and index_state[str_path]["hash"] == current_hash:
            skipped += 1
            skipped_files.append(str(p))
        else:
            to_process.append((p, ftype, current_hash))

    print(f"To embed: {len(to_process)}")
    print(f"Skipped: {skipped} (unchanged)")
    sys.stdout.flush()

    indexed = 0
    failed = 0
    indexed_files = []
    failed_files = []
    lock = threading.Lock()
    processed = 0
    total_to_process = len(to_process)

    def process_file(path: Path, ftype: str, current_hash: str) -> bool:
        """Embed and upsert a single file. Returns True on success."""
        nonlocal indexed, failed, processed

        print(f"  Indexing [{ftype}] {path.name}", flush=True)

        embedding = get_embedding(gemini_client, path, ftype)
        if embedding is None:
            with lock:
                failed += 1
                failed_files.append(str(path))
                processed += 1
            return False

        str_path = str(path)
        doc_id = hashlib.md5(str_path.encode()).hexdigest()
        metadata = {
            "file_path": str_path,
            "file_name": path.name,
            "file_type": ftype,
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
            "indexed_at": datetime.now().isoformat(),
        }

        with lock:
            collection.upsert(
                ids=[doc_id],
                embeddings=[embedding],
                metadatas=[metadata],
                documents=[path.name],
            )
            index_state[str_path] = {"hash": current_hash, "id": doc_id}
            indexed += 1
            indexed_files.append(str(path))
            processed += 1

        return True

    # Process all files concurrently (5 workers to respect API limits)
    CONCURRENCY = 5
    if to_process:
        print(f"\n-- Embedding {len(to_process)} files ({CONCURRENCY} concurrent) --", flush=True)
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            futures = {
                pool.submit(process_file, p, ft, h): str(p)
                for p, ft, h in to_process
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    fpath = futures[future]
                    print(f"    [ERROR] Unexpected error for {fpath}: {e}", flush=True)
                    with open("error_log.txt", "a") as f:
                        f.write(f"[{datetime.now().isoformat()}] {fpath}: {repr(e)}\n")
                    with lock:
                        failed += 1
                        failed_files.append(fpath)
                        processed += 1

    save_index_state(index_state)

    print(f"\nIndexing complete.")
    print(f"   Indexed : {indexed}")
    print(f"   Skipped : {skipped} (unchanged)")
    print(f"   Failed  : {failed}")
    print(f"   Total   : {collection.count()}")
    if indexed_files:
        print(f"\n   Indexed files:")
        for fname in indexed_files:
            print(f"     + {fname}")
    if skipped_files:
        print(f"\n   Skipped files (unchanged):")
        for fname in skipped_files:
            print(f"     = {fname}")
    if failed_files:
        print(f"\n   Failed files:")
        for fname in failed_files:
            print(f"     x {fname}")


def search(query_text: str = None, query_image_path: str = None, top_k: int = 15, file_type: str = "all"):
    """Search the index with Hybrid (Semantic + Keyword) boosting and filtering."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: Set the GEMINI_API_KEY environment variable.")
        sys.exit(1)

    gemini_client = genai.Client(api_key=api_key)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        print("No index found. Run: python indexer.py index")
        return []

    # Build query embedding
    try:
        if query_text:
            response = gemini_client.models.embed_content(
                model=GEMINI_MODEL,
                contents=query_text,
                config=genai_types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=768
                )
            )
        elif query_image_path:
            path = Path(query_image_path)
            mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
            b64 = encode_file_base64(path)
            part = genai_types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime)
            response = gemini_client.models.embed_content(
                model=GEMINI_MODEL,
                contents=part,
                config=genai_types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=768
                )
            )
        else:
            return []

        query_embedding = response.embeddings[0].values

    except Exception as e:
        print(f"Error generating query embedding: {e}")
        return []

    # Build filters
    where_clause = {}
    if file_type and file_type != "all":
        where_clause["file_type"] = file_type

    # 1. KEYWORD SCAN: Guaranteed discovery of filename matches
    keyword_hits = []
    state = load_index_state()
    q_lower = query_text.lower() if query_text else ""
    
    if q_lower:
        for path_str, data in state.items():
            p = Path(path_str)
            fname_lower = p.name.lower()
            if q_lower in fname_lower:
                # Basic metadata for candidate
                # Note: ftype check for filter
                ft = get_file_type(p)
                if file_type != "all" and ft != file_type:
                    continue
                    
                keyword_hits.append({
                    "id": data["id"],
                    "file_name": p.name,
                    "file_path": path_str,
                    "file_type": ft or "text",
                    "score": 100.0, # Massive initial score for keyword match
                    "modified": datetime.fromtimestamp(p.stat().st_mtime).isoformat() if p.exists() else "",
                    "size_bytes": p.stat().st_size if p.exists() else 0,
                })

    # 2. SEMANTIC SEARCH: Contextual discovery
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(100, collection.count()),
        where=where_clause if where_clause else None,
        include=["metadatas", "distances"],
    )

    # 3. MERGE & RE-RANK
    final_hits = {} # Map path -> hit
    
    # Add keyword hits first
    for kh in keyword_hits:
        final_hits[kh["file_path"]] = kh

    # Add semantic hits (or update if already found)
    if results["metadatas"] and results["metadatas"][0]:
        for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
            path = meta["file_path"]
            ftype = meta["file_type"]
            semantic_score = 1.0 - dist
            
            # CATEGORY PRIORITY: Ensure images/videos always appear above code/text
            # when they have a semantic match.
            priority_score = semantic_score
            if ftype in ["image", "video"]:
                priority_score += 10.0 # Push to top of "All Types"

            if path in final_hits:
                # Filename match AND semantic match: best of both worlds
                final_hits[path]["score"] = 20.0 + semantic_score # Filename match is highest priority
            else:
                final_hits[path] = {
                    "file_name": meta["file_name"],
                    "file_path": path,
                    "file_type": ftype,
                    "score": priority_score,
                    "modified": meta.get("modified", ""),
                    "size_bytes": meta.get("size_bytes", 0),
                }

    # Final sort and trim
    sorted_hits = sorted(final_hits.values(), key=lambda x: x["score"], reverse=True)
    
    # Format scores for UI
    for h in sorted_hits:
        h["score"] = round(min(h["score"], 1.0), 4)
        if "id" in h: del h["id"]

    return sorted_hits[:top_k]


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Desktop Search — powered by Gemini + ChromaDB")
    subparsers = parser.add_subparsers(dest="command")

    # Detect default Desktop path (handle OneDrive-synced desktops)
    _default_desktop = Path.home() / "Desktop"
    if not _default_desktop.exists():
        _onedrive = Path.home() / "OneDrive" / "Desktop"
        if _onedrive.exists():
            _default_desktop = _onedrive

    # index command
    idx_parser = subparsers.add_parser("index", help="Index a folder")
    idx_parser.add_argument("--force", action="store_true", help="Force re-index all files")
    idx_parser.add_argument("--path", type=str, default=str(_default_desktop), help="Path to index")

    # search command
    srch_parser = subparsers.add_parser("search", help="Search indexed files")
    srch_parser.add_argument("--text", type=str, help="Text query")
    srch_parser.add_argument("--image", type=str, help="Path to query image")
    srch_parser.add_argument("--top", type=int, default=10, help="Number of results (default: 10)")
    srch_parser.add_argument("--json", action="store_true", help="Output results as JSON")
    srch_parser.add_argument("--type", type=str, default="all", help="File type filter (image, pdf, etc.)")

    args = parser.parse_args()

    if args.command == "index":
        index_desktop(target_path=args.path, force_reindex=args.force)

    elif args.command == "search":
        if not args.text and not args.image:
            print("Provide --text 'query' or --image path/to/image.jpg")
            sys.exit(1)
        results = search(query_text=args.text, query_image_path=args.image, top_k=args.top, file_type=args.type)

        if args.json:
            # JSON mode for Raycast extension
            print(json.dumps(results))
        elif not results:
            print("No results found.")
        else:
            print(f"\nTop {len(results)} results:\n")
            for i, r in enumerate(results, 1):
                size_kb = r["size_bytes"] // 1024
                print(f"  {i:2}. [{r['file_type']:5}] {r['file_name']}")
                print(f"       Score: {r['score']}  |  Size: {size_kb} KB  |  Modified: {r['modified'][:10]}")
                print(f"       Path: {r['file_path']}\n")

    else:
        parser.print_help()
