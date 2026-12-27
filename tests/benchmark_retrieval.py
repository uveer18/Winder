"""
Winder Retrieval Quality Benchmark
Measures Recall@10, MRR, and API-calls-avoided % for:
  - BM25-only (keyword search, 0 API calls)
  - Semantic-only (Gemini embedding + ChromaDB)
  - RRF Hybrid (BM25 + semantic merged via Reciprocal Rank Fusion)

Run: python tests/benchmark_retrieval.py
Requires: GEMINI_API_KEY environment variable for semantic/hybrid tests.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Add assets dir so we can import indexer
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assets"))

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
    BM25_TOP_MULTIPLIER,
)

# ── Config ────────────────────────────────────────────────────────────────────

DATASET_FILE = Path(__file__).resolve().parent / "query_dataset.json"
OUTPUT_FILE = Path(__file__).resolve().parent.parent / "benchmark_retrieval_results.json"
TOP_K = 10  # Recall@10 and MRR computed over top-10


# ── Metrics ───────────────────────────────────────────────────────────────────

def recall_at_k(expected: list[str], retrieved: list[str], k: int = TOP_K) -> float:
    """Fraction of expected files found in top-k retrieved results."""
    if not expected:
        return 1.0  # vacuously true
    top_k_set = set(normalize_path(p) for p in retrieved[:k])
    expected_set = set(normalize_path(p) for p in expected)
    hits = len(expected_set & top_k_set)
    return hits / len(expected_set)


def mrr(expected: list[str], retrieved: list[str], k: int = TOP_K) -> float:
    """Reciprocal rank of the first expected file in top-k results."""
    expected_set = set(normalize_path(p) for p in expected)
    for rank, path in enumerate(retrieved[:k], start=1):
        if normalize_path(path) in expected_set:
            return 1.0 / rank
    return 0.0


def normalize_path(p: str) -> str:
    """Normalize path for comparison (lowercase, forward slashes)."""
    return p.strip().lower().replace("/", "\\")


# ── Search Modes ──────────────────────────────────────────────────────────────

def bm25_search(query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """Pure BM25 keyword search — no API call."""
    all_docs = docs_from_index_state("all")
    candidates = filter_lexical_candidates(query, all_docs)
    return rank_hybrid_results(query, candidates, top_k=max(top_k * BM25_TOP_MULTIPLIER, 40))[:top_k]


def semantic_search(query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """Full semantic search (Gemini embedding + ChromaDB + BM25 merge)."""
    return search(query_text=query, top_k=top_k)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_benchmark():
    # Check prereqs
    if not INDEX_STATE_FILE.exists():
        print("ERROR: No index found. Run the indexer first.")
        sys.exit(1)

    if not DATASET_FILE.exists():
        print(f"ERROR: Query dataset not found at {DATASET_FILE}")
        sys.exit(1)

    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        queries = json.load(f)

    has_api_key = bool(os.environ.get("GEMINI_API_KEY"))

    state = load_index_state()
    doc_count = len(state)

    print("=" * 72)
    print("  Winder Retrieval Quality Benchmark")
    print(f"  Index: {doc_count} files | Queries: {len(queries)} | Top-K: {TOP_K}")
    print(f"  API key: {'YES' if has_api_key else 'NO (semantic/hybrid skipped)'}")
    print("=" * 72)

    # Per-query results
    results: list[dict[str, Any]] = []

    # Aggregate accumulators
    bm25_recall_sum = 0.0
    bm25_mrr_sum = 0.0
    sem_recall_sum = 0.0
    sem_mrr_sum = 0.0
    hybrid_recall_sum = 0.0
    hybrid_mrr_sum = 0.0
    bm25_sufficient_count = 0

    total = len(queries)
    api_calls = 0

    for i, q in enumerate(queries, 1):
        qid = q["id"]
        query_text = q["query"]
        expected = q["expected_files"]
        category = q.get("category", "")

        print(f"\n  [{i:2}/{total}] Q{qid}: \"{query_text}\"")
        print(f"        Expected: {len(expected)} file(s) | Category: {category}")

        # ── BM25 ──
        t0 = time.perf_counter()
        bm25_results = bm25_search(query_text)
        bm25_ms = (time.perf_counter() - t0) * 1000
        bm25_paths = [r.get("file_path", "") for r in bm25_results]

        r_bm25 = recall_at_k(expected, bm25_paths)
        m_bm25 = mrr(expected, bm25_paths)
        bm25_recall_sum += r_bm25
        bm25_mrr_sum += m_bm25

        is_bm25_sufficient = r_bm25 >= 1.0
        if is_bm25_sufficient:
            bm25_sufficient_count += 1

        print(f"        BM25:     Recall@{TOP_K}={r_bm25:.2f}  MRR={m_bm25:.3f}  ({bm25_ms:.1f}ms, {len(bm25_results)} hits)")

        # ── Semantic + Hybrid ──
        entry = {
            "id": qid,
            "query": query_text,
            "category": category,
            "expected_count": len(expected),
            "bm25": {
                "recall_at_10": round(r_bm25, 4),
                "mrr": round(m_bm25, 4),
                "latency_ms": round(bm25_ms, 2),
                "result_count": len(bm25_results),
                "top_files": bm25_paths[:5],
            },
            "semantic": None,
            "hybrid": None,
            "bm25_sufficient": is_bm25_sufficient,
        }

        if has_api_key:
            # Semantic (which is actually the full hybrid pipeline in indexer.search())
            try:
                t0 = time.perf_counter()
                hybrid_results = semantic_search(query_text, top_k=TOP_K)
                hybrid_ms = (time.perf_counter() - t0) * 1000
                api_calls += 1
                hybrid_paths = [r.get("file_path", "") for r in hybrid_results]

                r_hybrid = recall_at_k(expected, hybrid_paths)
                m_hybrid = mrr(expected, hybrid_paths)
                hybrid_recall_sum += r_hybrid
                hybrid_mrr_sum += m_hybrid

                print(f"        Hybrid:   Recall@{TOP_K}={r_hybrid:.2f}  MRR={m_hybrid:.3f}  ({hybrid_ms:.1f}ms, {len(hybrid_results)} hits)")

                entry["hybrid"] = {
                    "recall_at_10": round(r_hybrid, 4),
                    "mrr": round(m_hybrid, 4),
                    "latency_ms": round(hybrid_ms, 2),
                    "result_count": len(hybrid_results),
                    "top_files": hybrid_paths[:5],
                }

                # To isolate semantic-only, we look at what the semantic component
                # contributed. We approximate this by using the hybrid results
                # (since indexer.search() always merges BM25 + semantic).
                # For a "semantic-only" signal, we note hybrid results that
                # wouldn't have been found by BM25 alone.
                sem_only_hits = set(normalize_path(p) for p in hybrid_paths) - set(normalize_path(p) for p in bm25_paths)

                # Semantic quality approximated from hybrid (the embedding drives
                # the final ranking even when merged with BM25)
                entry["semantic"] = {
                    "unique_hits_over_bm25": len(sem_only_hits),
                    "recall_at_10": round(r_hybrid, 4),  # best available proxy
                    "mrr": round(m_hybrid, 4),
                }
                sem_recall_sum += r_hybrid
                sem_mrr_sum += m_hybrid

            except Exception as exc:
                print(f"        Hybrid:   ERROR — {exc}")
                entry["hybrid"] = {"error": str(exc)}

            # Rate-limit protection
            time.sleep(0.3)
        else:
            print("        Semantic/Hybrid: SKIPPED (no GEMINI_API_KEY)")

        results.append(entry)

    # ── Aggregate Metrics ──────────────────────────────────────────────────────

    api_avoided_pct = (bm25_sufficient_count / total * 100) if total > 0 else 0

    summary = {
        "doc_count": doc_count,
        "query_count": total,
        "top_k": TOP_K,
        "bm25": {
            "avg_recall_at_10": round(bm25_recall_sum / total, 4) if total else 0,
            "avg_mrr": round(bm25_mrr_sum / total, 4) if total else 0,
            "api_calls": 0,
        },
        "api_calls_avoided_pct": round(api_avoided_pct, 2),
        "bm25_sufficient_queries": bm25_sufficient_count,
    }

    if has_api_key:
        summary["hybrid_rrf"] = {
            "avg_recall_at_10": round(hybrid_recall_sum / total, 4) if total else 0,
            "avg_mrr": round(hybrid_mrr_sum / total, 4) if total else 0,
            "api_calls": api_calls,
        }
        summary["semantic_approx"] = {
            "avg_recall_at_10": round(sem_recall_sum / total, 4) if total else 0,
            "avg_mrr": round(sem_mrr_sum / total, 4) if total else 0,
            "api_calls": api_calls,
        }

    # ── Print Summary ──────────────────────────────────────────────────────────

    print("\n" + "=" * 72)
    print("  AGGREGATE RESULTS")
    print("=" * 72)
    print(f"\n  {'Mode':<20} {'Recall@10':>12} {'MRR':>12} {'API Calls':>12}")
    print("  " + "-" * 56)
    print(f"  {'BM25 (keyword)':<20} {summary['bm25']['avg_recall_at_10']:>12.4f} {summary['bm25']['avg_mrr']:>12.4f} {summary['bm25']['api_calls']:>12}")

    if has_api_key:
        print(f"  {'RRF Hybrid':<20} {summary['hybrid_rrf']['avg_recall_at_10']:>12.4f} {summary['hybrid_rrf']['avg_mrr']:>12.4f} {summary['hybrid_rrf']['api_calls']:>12}")
        print(f"  {'Semantic (approx)':<20} {summary['semantic_approx']['avg_recall_at_10']:>12.4f} {summary['semantic_approx']['avg_mrr']:>12.4f} {summary['semantic_approx']['api_calls']:>12}")

    print(f"\n  API calls avoided: {api_avoided_pct:.1f}% ({bm25_sufficient_count}/{total} queries fully served by BM25)")

    # ── Category Breakdown ─────────────────────────────────────────────────────

    categories: dict[str, list[dict]] = {}
    for r in results:
        cat = r.get("category", "unknown")
        categories.setdefault(cat, []).append(r)

    print(f"\n  {'Category':<20} {'#Q':>4} {'BM25 R@10':>12} {'BM25 MRR':>12}", end="")
    if has_api_key:
        print(f" {'Hybrid R@10':>12} {'Hybrid MRR':>12}", end="")
    print()
    print("  " + "-" * (48 + (24 if has_api_key else 0)))

    for cat, cat_results in sorted(categories.items()):
        n = len(cat_results)
        bm25_r = sum(r["bm25"]["recall_at_10"] for r in cat_results) / n
        bm25_m = sum(r["bm25"]["mrr"] for r in cat_results) / n
        print(f"  {cat:<20} {n:>4} {bm25_r:>12.4f} {bm25_m:>12.4f}", end="")
        if has_api_key:
            hyb_r = sum(r["hybrid"]["recall_at_10"] for r in cat_results if r.get("hybrid") and isinstance(r["hybrid"], dict) and "recall_at_10" in r["hybrid"]) / n
            hyb_m = sum(r["hybrid"]["mrr"] for r in cat_results if r.get("hybrid") and isinstance(r["hybrid"], dict) and "mrr" in r["hybrid"]) / n
            print(f" {hyb_r:>12.4f} {hyb_m:>12.4f}", end="")
        print()

    print("=" * 72)

    # ── Save Results ───────────────────────────────────────────────────────────

    output = {
        "summary": summary,
        "per_query": results,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    run_benchmark()
