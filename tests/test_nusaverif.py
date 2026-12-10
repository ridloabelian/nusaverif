"""Deterministic offline tests for NusaVerif v1.0 span offsets, cluster disjointness, and SFT formatting."""

from __future__ import annotations

import collections
import json

import nusaverif

ALL_ERROR_SUBTYPES = [
    "numeric_distortion",
    "temporal_error",
    "legal_citation_fabrication",
    "negation_inversion",
    "entity_swap",
    "unsupported_extrinsic",
]


def test_cluster_inventory_and_disjoint_splits() -> None:
    assert len(nusaverif.ALL_CLUSTERS) == len(nusaverif.PUBLIC_CLUSTERS) + len(nusaverif.CITIZEN_CLUSTERS) == 96
    split_counts = collections.Counter(c["split"] for c in nusaverif.ALL_CLUSTERS)
    assert dict(split_counts) == {"train": 56, "validation": 16, "test": 24}
    assert len(nusaverif.DOMAIN_SECTION_PROSE) == 8

    ids = [c["cluster_id"] for c in nusaverif.ALL_CLUSTERS]
    assert len(ids) == len(set(ids))
    for cluster in nusaverif.ALL_CLUSTERS:
        assert set(cluster["corruptions"].keys()) == set(ALL_ERROR_SUBTYPES)


def test_generate_split_rows_span_offsets_and_determinism() -> None:
    val_clusters = [c for c in nusaverif.ALL_CLUSTERS if c["split"] == "validation"]
    rows_a = nusaverif.generate_split_rows(
        val_clusters,
        count=16,
        split_name="validation",
        seed=2026,
        long_ratio=0.0,
        allowed_subtypes=ALL_ERROR_SUBTYPES,
        multi_span_ratio=0.25,
    )
    rows_b = nusaverif.generate_split_rows(
        val_clusters,
        count=16,
        split_name="validation",
        seed=2026,
        long_ratio=0.0,
        allowed_subtypes=ALL_ERROR_SUBTYPES,
        multi_span_ratio=0.25,
    )
    assert rows_a == rows_b
    assert len(rows_a) == 16

    faithful = [r for r in rows_a if not r["is_hallucinated"]]
    halluc = [r for r in rows_a if r["is_hallucinated"]]
    assert len(faithful) == 8 and len(halluc) == 8

    for row in faithful:
        assert row["verdict"] == "faithful"
        assert row["faithfulness_score"] == 1.0
        assert row["hallucinated_spans"] == []

    for row in halluc:
        assert row["verdict"] in {
            "numeric_or_temporal_hallucination",
            "contradiction_negation",
            "unsupported_fabrication",
        }
        assert row["hallucinated_spans"]
        prev_end = 0
        for sp in row["hallucinated_spans"]:
            assert 0 <= sp["start"] < sp["end"] <= len(row["answer"])
            assert sp["start"] >= prev_end
            assert row["answer"][sp["start"] : sp["end"]] == sp["text"]
            prev_end = sp["end"]


def test_generate_split_rows_long_context_places_evidence_past_token_512() -> None:
    test_clusters = [c for c in nusaverif.ALL_CLUSTERS if c["split"] == "test"][:4]
    rows = nusaverif.generate_split_rows(
        test_clusters,
        count=6,
        split_name="test_long_context_hallucination",
        seed=99,
        long_ratio=1.0,
        allowed_subtypes=ALL_ERROR_SUBTYPES,
    )
    assert len(rows) == 6
    for row in rows:
        assert row["is_long_context"] is True
        assert row["evidence_after_token_512"] is True
        assert row["context_word_count"] >= 640


def test_format_sft_example_and_summarize_split() -> None:
    clusters = nusaverif.ALL_CLUSTERS[:4]
    rows = nusaverif.generate_split_rows(
        clusters,
        count=10,
        split_name="train",
        seed=7,
        long_ratio=0.4,
        allowed_subtypes=ALL_ERROR_SUBTYPES,
    )
    summary = nusaverif.summarize_split(rows)
    assert summary["total"] == 10
    assert summary["faithful"] == 5
    assert summary["hallucinated"] == 5

    for row in rows:
        ex = nusaverif.format_sft_example(row)
        assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
        parsed = json.loads(ex["messages"][2]["content"])
        assert parsed["verdict"] == row["verdict"]
        assert parsed["faithfulness_score"] == float(row["faithfulness_score"])
        assert len(parsed["hallucinated_spans"]) == len(row["hallucinated_spans"])
        assert parsed["corrected_answer"]
