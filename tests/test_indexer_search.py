import importlib.util
import sys
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INDEXER_PATH = ROOT / "assets" / "indexer.py"


class _FakeCollection:
    pass


def load_indexer():
    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = object

    google = types.ModuleType("google")
    genai = types.ModuleType("google.genai")
    genai.Client = object
    genai_types = types.SimpleNamespace(
        EmbedContentConfig=object,
        Content=object,
        Part=object,
        Blob=object,
    )
    genai.types = genai_types
    google.genai = genai

    sys.modules.setdefault("chromadb", chromadb)
    sys.modules.setdefault("google", google)
    sys.modules.setdefault("google.genai", genai)

    spec = importlib.util.spec_from_file_location("winder_indexer_under_test", INDEXER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class HybridSearchTests(unittest.TestCase):
    def setUp(self):
        self.indexer = load_indexer()

    def test_bm25_ranks_exact_filename_match_over_semantic_only_hit(self):
        docs = [
            {
                "file_path": "/desktop/project-plan.md",
                "file_name": "project-plan.md",
                "file_type": "text",
                "search_document": "project plan roadmap milestones",
                "semantic_score": 0.62,
            },
            {
                "file_path": "/desktop/random-photo.jpg",
                "file_name": "random-photo.jpg",
                "file_type": "image",
                "search_document": "vacation beach image",
                "semantic_score": 0.91,
            },
        ]

        ranked = self.indexer.rank_hybrid_results("project plan", docs, top_k=2)

        self.assertEqual(ranked[0]["file_name"], "project-plan.md")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def test_hybrid_keeps_bm25_only_candidates_when_semantic_misses_them(self):
        docs = [
            {
                "file_path": "/desktop/tax-notes.txt",
                "file_name": "tax-notes.txt",
                "file_type": "text",
                "search_document": "tax refund invoices deductions",
            },
            {
                "file_path": "/desktop/other.txt",
                "file_name": "other.txt",
                "file_type": "text",
                "search_document": "meeting agenda",
                "semantic_score": 0.74,
            },
        ]

        ranked = self.indexer.rank_hybrid_results("tax refund", docs, top_k=2)

        self.assertEqual(ranked[0]["file_name"], "tax-notes.txt")


class FilePriorityTests(unittest.TestCase):
    def setUp(self):
        self.indexer = load_indexer()

    def test_index_priority_prefers_fast_textual_files_then_pdfs_then_heavy_media(self):
        files = [
            (Path("clip.mp4"), "video", "h3", 100_000_000, 100, "2026-01-01T00:00:00"),
            (Path("photo.png"), "image", "h4", 5_000_000, 100, "2026-01-01T00:00:00"),
            (Path("notes.md"), "text", "h1", 2_000, 100, "2026-01-01T00:00:00"),
            (Path("paper.pdf"), "pdf", "h2", 500_000, 100, "2026-01-01T00:00:00"),
            (Path("main.ts"), "code", "h5", 4_000, 100, "2026-01-01T00:00:00"),
        ]

        ordered = self.indexer.prioritize_files_for_indexing(files)

        self.assertEqual([item[0].name for item in ordered], ["notes.md", "main.ts", "paper.pdf", "photo.png", "clip.mp4"])


if __name__ == "__main__":
    unittest.main()
