"""Unit tests for RAG ranking, FTS query construction, and safety prompt tags."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

RAG_DIR = Path(__file__).resolve().parents[1]


def _load_ask_module():
    # Allow running tests with stdlib python3 even when fastembed/sqlite_vec are only in rag-pkg/.venv.
    injected = []
    for mod_name in ("sqlite_vec", "fastembed"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = MagicMock()
            injected.append(mod_name)
    try:
        spec = importlib.util.spec_from_file_location("pocket_crockett_rag_ask", RAG_DIR / "ask.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for mod_name in injected:
            sys.modules.pop(mod_name, None)


ask = _load_ask_module()


class RagRankingTests(unittest.TestCase):
    def test_bounded_trust_preference_does_not_bury_relevant_low_trust_topics(self) -> None:
        rows = [
            {
                "chunk_id": "forge_1",
                "source_id": "gutenberg_forge_work",
                "trust_tier": "low",
                "distance": 0.52,
            },
            {
                "chunk_id": "army_irrelevant",
                "source_id": "us_army_fm_21_76",
                "trust_tier": "high",
                "distance": 0.95,
            },
        ]
        ranked = ask.rank_hits(rows, k=2, prefer_high_trust=True)
        self.assertEqual([r["chunk_id"] for r in ranked], ["forge_1", "army_irrelevant"])

    def test_high_trust_wins_close_match_over_low_trust(self) -> None:
        rows = [
            {
                "chunk_id": "low_1",
                "source_id": "gutenberg_manual_gardening",
                "trust_tier": "low",
                "distance": 0.60,
            },
            {
                "chunk_id": "high_1",
                "source_id": "usda_nrcs_community_garden_guide",
                "trust_tier": "high",
                "distance": 0.63,
            },
        ]
        ranked = ask.rank_hits(rows, k=2, prefer_high_trust=True, low_trust_penalty=0.05)
        self.assertEqual([r["chunk_id"] for r in ranked], ["high_1", "low_1"])

    def test_low_trust_per_source_cap_prevents_book_dominance(self) -> None:
        rows = [
            {"chunk_id": "leather_1", "source_id": "gutenberg_leather", "trust_tier": "low", "distance": 0.50},
            {"chunk_id": "leather_2", "source_id": "gutenberg_leather", "trust_tier": "low", "distance": 0.51},
            {"chunk_id": "leather_3", "source_id": "gutenberg_leather", "trust_tier": "low", "distance": 0.52},
            {"chunk_id": "leather_4", "source_id": "gutenberg_leather", "trust_tier": "low", "distance": 0.53},
            {"chunk_id": "army_1", "source_id": "us_army_atp_3_50_21", "trust_tier": "high", "distance": 0.62},
            {"chunk_id": "farm_1", "source_id": "gutenberg_farming", "trust_tier": "low", "distance": 0.65},
        ]
        ranked = ask.rank_hits(rows, k=4, max_low_trust_per_source=2)
        ids = [r["chunk_id"] for r in ranked]
        self.assertEqual(ids.count("leather_3"), 0)
        self.assertEqual(ids.count("leather_4"), 0)
        self.assertIn("army_1", ids)
        self.assertIn("farm_1", ids)

    def test_fts_bonus_boosts_exact_keyword_match(self) -> None:
        rows = [
            {"chunk_id": "vec_only", "source_id": "epa", "trust_tier": "high", "distance": 0.58},
            {"chunk_id": "vec_and_fts", "source_id": "epa", "trust_tier": "high", "distance": 0.60},
        ]
        ranked = ask.rank_hits(rows, k=2, fts_hit_ids={"vec_and_fts"}, fts_bonus=0.04)
        self.assertEqual(ranked[0]["chunk_id"], "vec_and_fts")
        self.assertTrue(ranked[0]["fts_match"])

    def test_build_fts_query_strips_stopwords_and_punctuation(self) -> None:
        q = ask.build_fts_query("How do I disinfect drinking-water with bleach?")
        self.assertIn('"disinfect"', q)
        self.assertIn('"bleach"', q)
        self.assertNotIn('"how"', q)
        self.assertNotIn('"with"', q)

    def test_prompt_flags_low_trust_and_edibility_review(self) -> None:
        hits = [
            {
                "source_title": "Food Plants of the North American Indians",
                "page": 42,
                "url": "https://example.org",
                "trust_tier": "low",
                "edibility_claim_review": "needs_human_review",
                "text": "Historical ethnobotanical note.",
            }
        ]
        system, user = ask.build_prompt("Can I eat this?", hits)
        self.assertIn("LOW TRUST", user)
        self.assertIn("NOT edibility authority", user)
        self.assertIn("Never advise eating a wild mushroom", system)


if __name__ == "__main__":
    unittest.main()
