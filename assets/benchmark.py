"""
Winder Search Benchmark
Tests keyword, semantic, and hybrid search performance.
Run: python assets/benchmark.py
Requires: GEMINI_API_KEY environment variable for semantic tests.
"""

import json
import os
import sys
import time
from pathlib import Path

# Add parent dir so we can import indexer
sys.path.insert(0, str(Path(__file__).parent))

from indexer import (
    load_index_state,
    docs_from_index_state,
    filter_lexical_candidates,
    rank_hybrid_results,
    bm25_scores,
    search,
    tokenize,
    CHROMA_DB_PATH,
    INDEX_STATE_FILE,
)

QUERIES = ["saab", "footer component", "readme"]
RUNS = 3
TOP_K = 30


def benchmark_keyword(query: str, runs: int = RUNS) -> dict:
    """Benchmark keyword-only (BM25) search — no API call."""
    times = []
    result_count = 0
    for _ in range(runs):
        start = time.perf_counter()
        all_docs = docs_from_index_state("all")
        candidates = filter_lexical_candidates(query, all_docs)
        results = rank_hybrid_results(query, candidates, top_k=TOP_K)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
        result_count = len(results)
    return {
        "avg_ms": round(sum(times) / len(times), 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "results": result_count,
    }


def benchmark_semantic(query: str, runs: int = RUNS) -> dict:
    """Benchmark semantic-only search — requires API key + ChromaDB."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return {"avg_ms": -1, "min_ms": -1, "max_ms": -1, "results": 0, "error": "NO_API_KEY"}

    times = []
    result_count = 0
    for _ in range(runs):
        start = time.perf_counter()
        results = search(query_text=query, top_k=TOP_K, file_type="all")
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
        result_count = len(results)
    return {
        "avg_ms": round(sum(times) / len(times), 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "results": result_count,
    }


def benchmark_node_keyword(query: str, runs: int = RUNS) -> dict:
    """
    Simulate the Node.js keyword search by reading index_state.json
    and running BM25 scoring in Python (same algorithm as core.ts).
    This measures the raw computation time without process startup.
    """
    times = []
    result_count = 0

    # Pre-load once to measure just the search time (mirrors cached behavior)
    state = load_index_state()

    for _ in range(runs):
        start = time.perf_counter()

        query_tokens = tokenize(query.lower())
        if not query_tokens:
            times.append(0)
            continue

        # Build candidates (same as core.ts keywordSearchLocal)
        candidates = []
        for path_str, entry in state.items():
            if not isinstance(entry, dict):
                continue
            meta = entry.get("metadata", {}) or {}
            file_name = meta.get("file_name", Path(path_str).name)
            search_doc = entry.get("search_document", file_name)
            text = f"{file_name} {search_doc}".lower()

            if not any(t in text for t in query_tokens):
                continue

            candidates.append({
                "file_name": file_name,
                "file_path": path_str,
                "file_type": meta.get("file_type", "text"),
                "modified": meta.get("modified", ""),
                "size_bytes": meta.get("size_bytes", 0),
                "search_document": search_doc,
            })

        # Score with BM25
        results = rank_hybrid_results(query, candidates, top_k=TOP_K)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
        result_count = len(results)

    return {
        "avg_ms": round(sum(times) / len(times), 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
        "results": result_count,
    }


def main():
    # Check index exists
    if not INDEX_STATE_FILE.exists():
        print("ERROR: No index found. Run indexer first.")
        sys.exit(1)

    state = load_index_state()
    doc_count = len(state)
    db_size_kb = INDEX_STATE_FILE.stat().st_size // 1024

    print("=" * 64)
    print(f"  Winder Search Benchmark")
    print(f"  Index: {doc_count} files, {db_size_kb} KB state file")
    print(f"  Runs per query: {RUNS}")
    print("=" * 64)

    all_results = {}

    for query in QUERIES:
        print(f"\n  Query: \"{query}\"")
        print("-" * 48)

        # 1. Keyword (cached, simulates Node.js)
        kw = benchmark_node_keyword(query)
        print(f"  Keyword (cached):   {kw['avg_ms']:>8.2f} ms avg  ({kw['results']} results)")

        # 2. Keyword (cold, reads JSON)
        kw_cold = benchmark_keyword(query)
        print(f"  Keyword (cold):     {kw_cold['avg_ms']:>8.2f} ms avg  ({kw_cold['results']} results)")

        # 3. Semantic
        sem = benchmark_semantic(query)
        if sem.get("error"):
            print(f"  Semantic:           SKIPPED (no GEMINI_API_KEY)")
        else:
            print(f"  Semantic:           {sem['avg_ms']:>8.2f} ms avg  ({sem['results']} results)")

        # 4. Combined (full hybrid)
        if not sem.get("error"):
            combo_times = []
            combo_count = 0
            for _ in range(RUNS):
                start = time.perf_counter()
                results = search(query_text=query, top_k=TOP_K, file_type="all")
                elapsed = (time.perf_counter() - start) * 1000
                combo_times.append(elapsed)
                combo_count = len(results)
            combo = {
                "avg_ms": round(sum(combo_times) / len(combo_times), 2),
                "min_ms": round(min(combo_times), 2),
                "max_ms": round(max(combo_times), 2),
                "results": combo_count,
            }
            print(f"  Hybrid (kw+sem):    {combo['avg_ms']:>8.2f} ms avg  ({combo['results']} results)")
        else:
            combo = None

        all_results[query] = {
            "keyword_cached": kw,
            "keyword_cold": kw_cold,
            "semantic": sem if not sem.get("error") else None,
            "hybrid": combo,
        }

    # Print summary table
    print("\n" + "=" * 64)
    print("  Summary (avg ms)")
    print(f"  {'Query':<20} {'KW(cached)':>10} {'KW(cold)':>10} {'Semantic':>10} {'Hybrid':>10}")
    print("-" * 64)
    for query, r in all_results.items():
        kw_c = f"{r['keyword_cached']['avg_ms']:.1f}"
        kw_f = f"{r['keyword_cold']['avg_ms']:.1f}"
        sem = f"{r['semantic']['avg_ms']:.1f}" if r['semantic'] else "N/A"
        hyb = f"{r['hybrid']['avg_ms']:.1f}" if r['hybrid'] else "N/A"
        print(f"  {query:<20} {kw_c:>10} {kw_f:>10} {sem:>10} {hyb:>10}")
    print("=" * 64)

    # Output JSON for README consumption
    output = {
        "doc_count": doc_count,
        "db_size_kb": db_size_kb,
        "runs_per_query": RUNS,
        "queries": all_results,
    }
    out_path = Path(__file__).parent.parent / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to: {out_path}")


if __name__ == "__main__":
    main()
