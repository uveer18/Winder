"""
Winder Desktop Search Indexer
Indexes files into ChromaDB with Gemini embeddings.
"""

import hashlib
import json
import mimetypes
import os
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


# --- Dependency check ---
try:
    import chromadb
    from google import genai
    from google.genai import types as genai_types
except ImportError as exc:
    eprint(f"Missing dependency: {exc}")
    eprint("Run: pip install google-genai chromadb")
    sys.exit(1)

try:
    import fitz  # PyMuPDF for fast PDF text extraction

    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    eprint("[WARN] PyMuPDF not found. PDF text extraction disabled. Run: pip install pymupdf")


# --- Configuration ---
CHROMA_DB_PATH = Path.home() / ".desktop_search_db"
COLLECTION_NAME = "desktop_files"
GEMINI_MODEL = "gemini-embedding-2-preview"
INDEX_STATE_FILE = CHROMA_DB_PATH / "index_state.json"
ERROR_LOG_FILE = CHROMA_DB_PATH / "error_log.txt"

SUPPORTED_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".svg", ".ico"},
    "audio": {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".opus"},
    "pdf": {".pdf"},
    "text": {
        ".txt",
        ".md",
        ".csv",
        ".json",
        ".yaml",
        ".yml",
        ".xml",
        ".html",
        ".htm",
        ".rtf",
        ".doc",
        ".docx",
        ".log",
        ".ini",
        ".cfg",
        ".toml",
        ".env",
    },
    "video": {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv"},
    "code": {
        ".py",
        ".cpp",
        ".c",
        ".h",
        ".hpp",
        ".js",
        ".ts",
        ".jsx",
        ".tsx",
        ".go",
        ".rs",
        ".sh",
        ".bash",
        ".zsh",
        ".ps1",
        ".bat",
        ".cmd",
        ".java",
        ".kt",
        ".swift",
        ".rb",
        ".php",
        ".lua",
        ".r",
        ".css",
        ".scss",
        ".less",
        ".sql",
        ".graphql",
        ".proto",
        ".dockerfile",
        ".makefile",
        ".cmake",
    },
}

ALL_EXTENSIONS = set().union(*SUPPORTED_EXTENSIONS.values())

IGNORED_DIRS = {
    "node_modules",
    "__pycache__",
    ".git",
    ".svn",
    ".hg",
    "env",
    "venv",
    ".venv",
    ".env",
    ".tox",
    ".nox",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    "out",
    ".next",
    ".nuxt",
    ".idea",
    ".vscode",
    ".vs",
    "vendor",
    "bower_components",
    ".desktop_search_db",
    ".cache",
    "tmp",
    ".tmp",
}

IGNORED_EXTENSIONS = {".pyc", ".pyo", ".o", ".obj", ".dll", ".so", ".dylib", ".exe"}

CONCURRENCY = 5
UPSERT_BATCH_SIZE = 20
TEXT_SNIPPET_LIMIT = 8000
BM25_TOP_MULTIPLIER = 8

FILE_TYPE_INDEX_PRIORITY = {
    "text": 0,
    "code": 0,
    "pdf": 1,
    "image": 2,
    "audio": 3,
    "video": 4,
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def log_exception(context: str, exc: Exception):
    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat()
    with open(ERROR_LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(f"[{timestamp}] {context}: {repr(exc)}\n")
    eprint(f"[ERROR] {context}: {exc}")


def _is_ignored(path: Path) -> bool:
    parts = set(path.parts)
    if parts & IGNORED_DIRS:
        return True
    if path.suffix.lower() in IGNORED_EXTENSIONS:
        return True
    return False


def make_doc_id(file_path: str) -> str:
    return hashlib.md5(file_path.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_index_state() -> dict[str, Any]:
    if not INDEX_STATE_FILE.exists():
        return {}
    try:
        with open(INDEX_STATE_FILE, "r", encoding="utf-8") as file_handle:
            state = json.load(file_handle)
            return state if isinstance(state, dict) else {}
    except Exception as exc:
        log_exception("Failed to load index state", exc)
        return {}


def save_index_state(state: dict[str, Any]):
    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
    with open(INDEX_STATE_FILE, "w", encoding="utf-8") as file_handle:
        json.dump(state, file_handle, indent=2)


def get_file_type(path: Path) -> Optional[str]:
    ext = path.suffix.lower()
    for file_type, exts in SUPPORTED_EXTENSIONS.items():
        if ext in exts:
            return file_type
    return None


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:TEXT_SNIPPET_LIMIT]
    except Exception as exc:
        return f"[Error reading {path.name}: {exc}]"


def extract_pdf_text(path: Path) -> str:
    if not PDF_SUPPORT:
        return ""
    try:
        doc = fitz.open(str(path))
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text[:TEXT_SNIPPET_LIMIT]
    except Exception as exc:
        log_exception(f"PDF extraction failed for {path}", exc)
        return ""


def build_search_document(path: Path, file_type: str) -> str:
    path_terms = " ".join(path.with_suffix("").parts[-4:])
    base = f"{path.name} {path.stem} {path.suffix.lower()} {path_terms}"

    if file_type in {"text", "code"}:
        return f"{base}\n{read_text_file(path)}"
    if file_type == "pdf":
        pdf_text = extract_pdf_text(path)
        return f"{base}\n{pdf_text}" if pdf_text else base
    return base


def prioritize_files_for_indexing(
    items: list[tuple[Path, str, str, int, int, str]],
) -> list[tuple[Path, str, str, int, int, str]]:
    return sorted(
        items,
        key=lambda item: (
            FILE_TYPE_INDEX_PRIORITY.get(item[1], 9),
            item[3],
            str(item[0]).lower(),
        ),
    )


def filename_priority(query_text: str, file_name: str) -> float:
    query_tokens = tokenize(query_text)
    if not query_tokens:
        return 0.0

    name_lower = file_name.lower()
    stem_lower = Path(file_name).stem.lower()
    normalized_query = " ".join(query_tokens)
    name_tokens = set(tokenize(stem_lower))

    if stem_lower == normalized_query or name_lower == query_text.strip().lower():
        return 1.0
    if stem_lower.startswith(normalized_query) or name_lower.startswith(normalized_query):
        return 0.86
    if all(token in name_tokens or token in stem_lower for token in query_tokens):
        return 0.74
    if normalized_query in stem_lower or normalized_query in name_lower:
        return 0.62
    overlap = sum(1 for token in query_tokens if token in name_tokens or token in stem_lower)
    return overlap / len(query_tokens) * 0.48


def bm25_scores(query_text: str, docs: list[dict[str, Any]]) -> dict[str, float]:
    query_tokens = tokenize(query_text)
    if not query_tokens or not docs:
        return {}

    tokenized_docs: list[list[str]] = []
    doc_freq: dict[str, int] = {}
    for doc in docs:
        text = f"{doc.get('file_name', '')} {doc.get('search_document', '')}"
        tokens = tokenize(text)
        tokenized_docs.append(tokens)
        for token in set(tokens):
            doc_freq[token] = doc_freq.get(token, 0) + 1

    total_docs = len(docs)
    avg_len = sum(len(tokens) for tokens in tokenized_docs) / max(total_docs, 1)
    avg_len = max(avg_len, 1.0)
    k1 = 1.2
    b = 0.75
    scores: dict[str, float] = {}

    for doc, tokens in zip(docs, tokenized_docs):
        if not tokens:
            continue
        token_counts: dict[str, int] = {}
        for token in tokens:
            token_counts[token] = token_counts.get(token, 0) + 1

        score = 0.0
        doc_len = len(tokens)
        for token in query_tokens:
            freq = token_counts.get(token, 0)
            if freq == 0:
                continue
            df = doc_freq.get(token, 0)
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1 - b + b * doc_len / avg_len)
            score += idf * (freq * (k1 + 1)) / denom

        path = doc.get("file_path")
        if path and score > 0:
            scores[path] = score

    return scores


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    max_score = max(scores.values())
    if max_score <= 0:
        return {key: 0.0 for key in scores}
    return {key: value / max_score for key, value in scores.items()}


def rank_hybrid_results(
    query_text: str,
    docs: list[dict[str, Any]],
    top_k: int = 15,
) -> list[dict[str, Any]]:
    if not docs:
        return []

    bm25_normalized = _normalize_scores(bm25_scores(query_text, docs))
    ranked: list[dict[str, Any]] = []

    for doc in docs:
        path = doc.get("file_path")
        if not path:
            continue

        semantic_score = max(
            0.0,
            min(1.0, float(doc.get("semantic_score", 0.0) or 0.0)),
        )
        lexical_score = bm25_normalized.get(path, 0.0)
        priority_score = filename_priority(query_text, doc.get("file_name", Path(path).name))

        if query_text:
            score = semantic_score * 0.5 + lexical_score * 0.4 + priority_score * 0.1
        else:
            score = semantic_score

        if score <= 0:
            continue

        result = dict(doc)
        result["score"] = round(min(score, 1.0), 4)
        ranked.append(result)

    ranked.sort(
        key=lambda hit: (
            hit["score"],
            filename_priority(query_text, hit.get("file_name", "")),
            hit.get("semantic_score", 0.0),
            hit.get("modified", ""),
        ),
        reverse=True,
    )
    return ranked[:top_k]


def docs_from_index_state(file_type: str = "all") -> list[dict[str, Any]]:
    state = load_index_state()
    docs: list[dict[str, Any]] = []

    for path_str, entry in state.items():
        path_obj = Path(path_str)
        if not path_obj.exists():
            continue

        entry = entry if isinstance(entry, dict) else {}
        metadata = entry.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        detected_type = metadata.get("file_type") or get_file_type(path_obj) or "text"
        if file_type != "all" and detected_type != file_type:
            continue

        try:
            stats = path_obj.stat()
            modified = metadata.get("modified") or datetime.fromtimestamp(stats.st_mtime).isoformat()
            size_bytes = metadata.get("size_bytes", stats.st_size)
        except Exception:
            modified = metadata.get("modified", "")
            size_bytes = metadata.get("size_bytes", 0)

        docs.append(
            {
                "file_name": metadata.get("file_name", path_obj.name),
                "file_path": path_str,
                "file_type": detected_type,
                "modified": modified,
                "size_bytes": size_bytes,
                "search_document": entry.get("search_document") or metadata.get("file_name", path_obj.name),
            }
        )

    return docs


def filter_lexical_candidates(query_text: str, docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    query_tokens = set(tokenize(query_text))
    if not query_tokens:
        return []

    filtered = []
    for doc in docs:
        text = f"{doc.get('file_name', '')} {doc.get('search_document', '')}".lower()
        if any(token in text for token in query_tokens):
            filtered.append(doc)
    return filtered


def merge_search_candidates(*candidate_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for group in candidate_groups:
        for candidate in group:
            path = candidate.get("file_path")
            if not path:
                continue
            existing = merged.get(path, {})
            merged[path] = {
                **existing,
                **candidate,
                "semantic_score": max(
                    float(existing.get("semantic_score", 0.0) or 0.0),
                    float(candidate.get("semantic_score", 0.0) or 0.0),
                ),
            }
    return list(merged.values())


def get_or_create_collection(chroma_client):
    try:
        return chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        return chroma_client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def recreate_collection(chroma_client):
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    return chroma_client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def remove_stale_docs(collection, index_state: dict[str, Any], current_paths: set[str], target_path: Path) -> int:
    target_path_abs = target_path.resolve()
    stale_paths = []
    for path_str in list(index_state.keys()):
        try:
            path_obj = Path(path_str).resolve()
            resolved_path_str = str(path_obj)
            # Only consider it stale if it's within the current scan directory
            # but wasn't found in the current file list.
            if path_obj.is_relative_to(target_path_abs) and resolved_path_str not in current_paths:
                stale_paths.append(path_str)
        except Exception:
            # If path is invalid or can't be resolved, we skip it to be safe
            continue

    if not stale_paths:
        return 0

    stale_ids = []
    for path in stale_paths:
        stale_id = index_state.get(path, {}).get("id")
        if stale_id:
            stale_ids.append(stale_id)

    if stale_ids:
        for i in range(0, len(stale_ids), 500):
            batch = stale_ids[i : i + 500]
            try:
                collection.delete(ids=batch)
            except Exception as exc:
                log_exception("Failed deleting stale Chroma docs", exc)
                break

    for path in stale_paths:
        index_state.pop(path, None)

    return len(stale_paths)


def get_embedding(
    client: genai.Client,
    path: Path,
    file_type: str,
    document_text: Optional[str] = None,
    retries: int = 3,
) -> Optional[list[float]]:
    for attempt in range(retries):
        try:
            if file_type in {"text", "code"}:
                content = document_text or read_text_file(path)
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=content,
                    config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768),
                )
            elif file_type == "pdf":
                text = document_text or extract_pdf_text(path)
                if text:
                    response = client.models.embed_content(
                        model=GEMINI_MODEL,
                        contents=text,
                        config=genai_types.EmbedContentConfig(
                            task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768
                        ),
                    )
                else:
                    with open(path, "rb") as file_handle:
                        pdf_bytes = file_handle.read()
                    response = client.models.embed_content(
                        model=GEMINI_MODEL,
                        contents=genai_types.Content(
                            parts=[
                                genai_types.Part(
                                    inline_data=genai_types.Blob(mime_type="application/pdf", data=pdf_bytes)
                                )
                            ]
                        ),
                        config=genai_types.EmbedContentConfig(
                            task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768
                        ),
                    )
            elif file_type == "image":
                mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
                with open(path, "rb") as file_handle:
                    image_bytes = file_handle.read()
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=genai_types.Content(
                        parts=[genai_types.Part(inline_data=genai_types.Blob(mime_type=mime, data=image_bytes))]
                    ),
                    config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768),
                )
            elif file_type == "audio":
                mime = mimetypes.guess_type(str(path))[0] or "audio/mpeg"
                with open(path, "rb") as file_handle:
                    audio_bytes = file_handle.read()
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=genai_types.Content(
                        parts=[genai_types.Part(inline_data=genai_types.Blob(mime_type=mime, data=audio_bytes))]
                    ),
                    config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768),
                )
            elif file_type == "video":
                mime = mimetypes.guess_type(str(path))[0] or "video/mp4"
                with open(path, "rb") as file_handle:
                    video_bytes = file_handle.read()
                response = client.models.embed_content(
                    model=GEMINI_MODEL,
                    contents=genai_types.Content(
                        parts=[genai_types.Part(inline_data=genai_types.Blob(mime_type=mime, data=video_bytes))]
                    ),
                    config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768),
                )
            else:
                return None

            return response.embeddings[0].values
        except Exception as exc:
            if "429" in str(exc) and attempt < retries - 1:
                eprint(f"[WARN] Rate limit hit for {path.name}; retrying in 33 seconds...")
                time.sleep(33)
                continue
            log_exception(f"Embedding failed for {path}", exc)
            return None

    return None


def index_desktop(target_path: str, force_reindex: bool = False):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        eprint("ERROR: Set the GEMINI_API_KEY environment variable.")
        sys.exit(1)

    scan_path = Path(target_path)
    if not scan_path.exists():
        eprint(f"ERROR: Target folder not found at {scan_path}")
        sys.exit(1)

    print(f"Scanning: {scan_path}")

    gemini_client = genai.Client(api_key=api_key)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

    if force_reindex:
        collection = recreate_collection(chroma_client)
        index_state: dict[str, Any] = {}
    else:
        collection = get_or_create_collection(chroma_client)
        index_state = load_index_state()

    all_files = [p for p in scan_path.rglob("*") if p.is_file() and p.suffix.lower() in ALL_EXTENSIONS and not _is_ignored(p)]
    current_paths = {str(p.resolve()) for p in all_files}
    stale_removed = remove_stale_docs(collection, index_state, current_paths, scan_path)

    print(f"Found {len(all_files)} supported files")
    if stale_removed:
        print(f"Removed {stale_removed} stale entries")

    to_process: list[tuple[Path, str, str, int, int, str]] = []
    skipped = 0
    skipped_files: list[str] = []
    failed = 0
    failed_files: list[str] = []

    for path in all_files:
        path_str = str(path)
        file_type = get_file_type(path)
        if not file_type:
            continue

        try:
            stats = path.stat()
        except Exception as exc:
            failed += 1
            failed_files.append(path_str)
            log_exception(f"Failed to stat {path}", exc)
            continue

        prev = index_state.get(path_str, {})
        prev_mtime_ns = prev.get("mtime_ns")
        prev_size = prev.get("size")
        if prev_mtime_ns == stats.st_mtime_ns and prev_size == stats.st_size and prev.get("id"):
            skipped += 1
            skipped_files.append(path_str)
            continue

        try:
            current_hash = file_hash(path)
        except Exception as exc:
            failed += 1
            failed_files.append(path_str)
            log_exception(f"Failed to hash {path}", exc)
            continue

        if prev.get("hash") == current_hash:
            skipped += 1
            skipped_files.append(path_str)
            index_state[path_str] = {
                "id": prev.get("id", make_doc_id(path_str)),
                "hash": current_hash,
                "size": stats.st_size,
                "mtime_ns": stats.st_mtime_ns,
                "metadata": prev.get("metadata", {}),
                "search_document": prev.get("search_document", path.name),
            }
            continue

        to_process.append(
            (
                path,
                file_type,
                current_hash,
                stats.st_size,
                stats.st_mtime_ns,
                datetime.fromtimestamp(stats.st_mtime).isoformat(),
            )
        )

    to_process = prioritize_files_for_indexing(to_process)

    print(f"To embed: {len(to_process)}")
    print(f"Skipped: {skipped} (unchanged)")
    sys.stdout.flush()

    indexed = 0
    indexed_files: list[str] = []
    pending: list[dict[str, Any]] = []

    def process_file(item: tuple[Path, str, str, int, int, str]) -> dict[str, Any]:
        path, file_type, current_hash, size_bytes, mtime_ns, modified = item
        print(f"  Indexing [{file_type}] {path.name}", flush=True)

        search_document = build_search_document(path, file_type)
        embedding = get_embedding(gemini_client, path, file_type, search_document)
        if embedding is None:
            return {"ok": False, "path": str(path)}

        path_str = str(path)
        metadata = {
            "file_path": path_str,
            "file_name": path.name,
            "file_type": file_type,
            "extension": path.suffix.lower(),
            "size_bytes": size_bytes,
            "modified": modified,
            "indexed_at": datetime.now().isoformat(),
        }

        return {
            "ok": True,
            "id": make_doc_id(path_str),
            "file_path": path_str,
            "hash": current_hash,
            "size": size_bytes,
            "mtime_ns": mtime_ns,
            "embedding": embedding,
            "metadata": metadata,
            "document": search_document,
        }

    def flush_pending():
        nonlocal indexed, failed, pending
        if not pending:
            return

        try:
            collection.upsert(
                ids=[item["id"] for item in pending],
                embeddings=[item["embedding"] for item in pending],
                metadatas=[item["metadata"] for item in pending],
                documents=[item["document"] for item in pending],
            )
            for item in pending:
                index_state[item["file_path"]] = {
                    "id": item["id"],
                    "hash": item["hash"],
                    "size": item["size"],
                    "mtime_ns": item["mtime_ns"],
                    "metadata": item["metadata"],
                    "search_document": item["document"],
                }
                indexed += 1
                indexed_files.append(item["file_path"])
        except Exception as exc:
            log_exception("Failed Chroma upsert batch", exc)
            failed += len(pending)
            failed_files.extend(item["file_path"] for item in pending)
        finally:
            pending = []

    if to_process:
        print(f"\n-- Embedding {len(to_process)} files ({CONCURRENCY} concurrent) --", flush=True)
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            futures = {pool.submit(process_file, item): str(item[0]) for item in to_process}
            for future in as_completed(futures):
                source_path = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    failed += 1
                    failed_files.append(source_path)
                    log_exception(f"Unexpected worker error for {source_path}", exc)
                    continue

                if not result.get("ok"):
                    failed += 1
                    failed_files.append(result.get("path", source_path))
                    continue

                pending.append(result)
                if len(pending) >= UPSERT_BATCH_SIZE:
                    flush_pending()

        flush_pending()

    save_index_state(index_state)

    print("\nIndexing complete.")
    print(f"   Indexed : {indexed}")
    print(f"   Skipped : {skipped} (unchanged)")
    print(f"   Failed  : {failed}")
    print(f"   Total   : {collection.count()}")

    if indexed_files:
        print("\n   Indexed files:")
        for file_name in indexed_files:
            print(f"     + {file_name}")
    if skipped_files:
        print("\n   Skipped files (unchanged):")
        for file_name in skipped_files:
            print(f"     = {file_name}")
    if failed_files:
        print("\n   Failed files:")
        for file_name in failed_files:
            print(f"     x {file_name}")


def search(query_text: str = None, query_image_path: str = None, top_k: int = 15, file_type: str = "all"):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        eprint("ERROR: Set the GEMINI_API_KEY environment variable.")
        sys.exit(1)

    gemini_client = genai.Client(api_key=api_key)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        eprint("No index found. Run: python indexer.py index")
        return []

    collection_count = collection.count()
    if collection_count == 0:
        return []

    try:
        if query_text:
            response = gemini_client.models.embed_content(
                model=GEMINI_MODEL,
                contents=query_text,
                config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=768),
            )
        elif query_image_path:
            query_path = Path(query_image_path)
            if not query_path.exists():
                eprint(f"Query image not found: {query_path}")
                return []
            mime = mimetypes.guess_type(str(query_path))[0] or "image/jpeg"
            with open(query_path, "rb") as file_handle:
                image_bytes = file_handle.read()
            part = genai_types.Part.from_bytes(data=image_bytes, mime_type=mime)
            response = gemini_client.models.embed_content(
                model=GEMINI_MODEL,
                contents=part,
                config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=768),
            )
        else:
            return []
    except Exception as exc:
        eprint(f"Error generating query embedding: {exc}")
        return []

    query_embedding = response.embeddings[0].values
    where_clause = {"file_type": file_type} if file_type and file_type != "all" else None
    n_results = min(collection_count, max(top_k * 4, 40))

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["metadatas", "distances", "documents"],
        )
    except Exception as exc:
        eprint(f"Search query failed: {exc}")
        return []

    metadatas = results.get("metadatas") or []
    distances = results.get("distances") or []
    documents = results.get("documents") or []
    metadata_rows = metadatas[0] if metadatas else []
    distance_rows = distances[0] if distances else []
    document_rows = documents[0] if documents else []

    semantic_candidates: list[dict[str, Any]] = []
    for index, (meta, dist) in enumerate(zip(metadata_rows, distance_rows)):
        if not meta:
            continue
        path = meta.get("file_path")
        if not path:
            continue
        if not Path(path).exists():
            continue

        file_name = meta.get("file_name", Path(path).name)
        current_type = meta.get("file_type", "text")
        semantic_score = max(0.0, min(1.0, 1.0 - float(dist)))
        semantic_candidates.append(
            {
            "file_name": file_name,
            "file_path": path,
            "file_type": current_type,
            "semantic_score": semantic_score,
            "modified": meta.get("modified", ""),
            "size_bytes": meta.get("size_bytes", 0),
            "search_document": document_rows[index] if index < len(document_rows) else file_name,
            }
        )

    if query_text:
        lexical_docs = filter_lexical_candidates(query_text, docs_from_index_state(file_type))
        bm25_candidates = rank_hybrid_results(
            query_text,
            lexical_docs,
            top_k=max(top_k * BM25_TOP_MULTIPLIER, 40),
        )
        merged_candidates = merge_search_candidates(semantic_candidates, bm25_candidates)
        return rank_hybrid_results(query_text, merged_candidates, top_k=top_k)

    return rank_hybrid_results("", semantic_candidates, top_k=top_k)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Winder desktop search indexer")
    subparsers = parser.add_subparsers(dest="command")

    default_desktop = Path.home() / "Desktop"
    if not default_desktop.exists():
        onedrive_desktop = Path.home() / "OneDrive" / "Desktop"
        if onedrive_desktop.exists():
            default_desktop = onedrive_desktop

    index_parser = subparsers.add_parser("index", help="Index a folder")
    index_parser.add_argument("--force", action="store_true", help="Force re-index all files")
    index_parser.add_argument("--path", type=str, default=str(default_desktop), help="Path to index")

    search_parser = subparsers.add_parser("search", help="Search indexed files")
    search_parser.add_argument("--text", type=str, help="Text query")
    search_parser.add_argument("--image", type=str, help="Path to query image")
    search_parser.add_argument("--top", type=int, default=10, help="Number of results")
    search_parser.add_argument("--json", action="store_true", help="Output results as JSON")
    search_parser.add_argument("--type", type=str, default="all", help="File type filter")

    args = parser.parse_args()

    if args.command == "index":
        index_desktop(target_path=args.path, force_reindex=args.force)
    elif args.command == "search":
        if not args.text and not args.image:
            eprint("Provide --text 'query' or --image path/to/image.jpg")
            sys.exit(1)

        results = search(query_text=args.text, query_image_path=args.image, top_k=args.top, file_type=args.type)
        if args.json:
            print(json.dumps(results, ensure_ascii=False))
        elif not results:
            print("No results found.")
        else:
            print(f"\nTop {len(results)} results:\n")
            for idx, result in enumerate(results, start=1):
                size_kb = int(result.get("size_bytes", 0)) // 1024
                print(f"  {idx:2}. [{result['file_type']:5}] {result['file_name']}")
                print(
                    f"       Score: {result['score']}  |  Size: {size_kb} KB  |  Modified: {result['modified'][:10]}"
                )
                print(f"       Path: {result['file_path']}\n")
    else:
        parser.print_help()
