#!/usr/bin/env python3
"""Deterministic clean-room builder & strict integrity auditor for NusaVerif-Bench."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nusaverif import ALL_CLUSTERS, format_sft_example, generate_split_rows, summarize_split


PII_PATTERNS = [
    re.compile(r"\b\d{16}\b"),
    re.compile(r"\b08\d{8,11}\b"),
    re.compile(r"\b\d{4}-\d{4}-\d{4}\b"),
]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def write_jsonl(path: Path, rows: list[dict[str, Any]], drop_internal: bool = True) -> None:
    lines: list[str] = []
    for r in rows:
        if drop_internal:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
        else:
            clean = r
        lines.append(json.dumps(clean, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_and_assert(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    split_clusters: dict[str, set[str]] = {}
    split_contexts: dict[str, set[str]] = {}
    split_answers: dict[str, set[str]] = {}
    span_errors = 0
    pii_hits = 0
    split_stats: dict[str, Any] = {}

    train_group = ["train"]
    val_group = ["validation"]
    test_group = ["test_span_numeric_legal", "test_span_negation_unsupported", "test_long_context_hallucination"]

    for sname, rows in splits.items():
        cl_set: set[str] = set()
        c_set: set[str] = set()
        a_set: set[str] = set()
        for r in rows:
            cl_set.add(str(r["cluster_id"]))
            c_set.add(norm_text(r["context"]))
            a_set.add(norm_text(r["answer"]))
            ans = str(r["answer"])
            for sp in r["hallucinated_spans"]:
                s, e, t = int(sp["start"]), int(sp["end"]), str(sp["text"])
                if not (0 <= s < e <= len(ans)) or ans[s:e] != t or not t.strip():
                    span_errors += 1
            for field in (r["context"], r["question"], ans):
                for pat in PII_PATTERNS:
                    if pat.search(field):
                        pii_hits += 1
            if r["is_long_context"]:
                assert len(r["context"].split()) >= 750, f"Long context too short in {r['id']}: {len(r['context'].split())}"

        summary = summarize_split(rows)
        assert summary["length_parity_delta"] < 0.15, (
            f"Length parity exceeded 0.15 in {sname}: {summary}"
        )
        split_stats[sname] = summary
        split_clusters[sname] = cl_set
        split_contexts[sname] = c_set
        split_answers[sname] = a_set

    tr_cl = set().union(*(split_clusters[s] for s in train_group))
    va_cl = set().union(*(split_clusters[s] for s in val_group))
    te_cl = set().union(*(split_clusters[s] for s in test_group))

    tr_ctx = set().union(*(split_contexts[s] for s in train_group))
    va_ctx = set().union(*(split_contexts[s] for s in val_group))
    te_ctx = set().union(*(split_contexts[s] for s in test_group))

    tr_ans = set().union(*(split_answers[s] for s in train_group))
    va_ans = set().union(*(split_answers[s] for s in val_group))
    te_ans = set().union(*(split_answers[s] for s in test_group))

    cluster_overlap = len(tr_cl & va_cl) + len(tr_cl & te_cl) + len(va_cl & te_cl)
    norm_ctx_overlap = len(tr_ctx & va_ctx) + len(tr_ctx & te_ctx) + len(va_ctx & te_ctx)
    norm_ans_overlap = len(tr_ans & va_ans) + len(tr_ans & te_ans) + len(va_ans & te_ans)

    assert len(ALL_CLUSTERS) == 96, f"Expected 96 clusters, got {len(ALL_CLUSTERS)}"
    assert cluster_overlap == 0, f"Cluster overlap detected: {cluster_overlap}"
    assert norm_ctx_overlap == 0, f"Normalized context overlap detected: {norm_ctx_overlap}"
    assert norm_ans_overlap == 0, f"Normalized answer overlap detected: {norm_ans_overlap}"
    assert span_errors == 0, f"Invalid span offset count: {span_errors}"
    assert pii_hits == 0, f"Real PII regex hit count: {pii_hits}"

    return {
        "total_clusters": len(ALL_CLUSTERS),
        "train_clusters": len(tr_cl),
        "val_clusters": len(va_cl),
        "test_clusters": len(te_cl),
        "cluster_overlap": cluster_overlap,
        "normalized_context_overlap": norm_ctx_overlap,
        "normalized_answer_overlap": norm_ans_overlap,
        "span_offset_errors": span_errors,
        "real_citizen_pii_count": pii_hits,
        "splits": split_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NusaVerif-Bench dataset")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[1] / "artifacts" / "nusaverif_bench"),
        help="Output directory for JSONL splits and audit JSON",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_clusters = [c for c in ALL_CLUSTERS if c["split"] == "train"]
    val_clusters = [c for c in ALL_CLUSTERS if c["split"] == "validation"]
    test_clusters = [c for c in ALL_CLUSTERS if c["split"] == "test"]
    all_subtypes = [
        "numeric_distortion",
        "temporal_error",
        "legal_citation_fabrication",
        "negation_inversion",
        "entity_swap",
        "unsupported_extrinsic",
    ]

    train_rows = generate_split_rows(
        train_clusters, count=4800, split_name="train", seed=20261208,
        long_ratio=0.30, allowed_subtypes=all_subtypes, multi_span_ratio=0.22, serial_offset=1000,
    )
    val_rows = generate_split_rows(
        val_clusters, count=600, split_name="validation", seed=20261209,
        long_ratio=0.25, allowed_subtypes=all_subtypes, multi_span_ratio=0.20, serial_offset=10000,
    )
    test_num_legal = generate_split_rows(
        test_clusters, count=400, split_name="test_span_numeric_legal", seed=20261210,
        long_ratio=0.0, allowed_subtypes=["numeric_distortion", "temporal_error", "legal_citation_fabrication"],
        multi_span_ratio=0.18, serial_offset=20000,
    )
    test_neg_unsup = generate_split_rows(
        test_clusters, count=400, split_name="test_span_negation_unsupported", seed=20261211,
        long_ratio=0.0, allowed_subtypes=["negation_inversion", "entity_swap", "unsupported_extrinsic"],
        multi_span_ratio=0.18, serial_offset=30000,
    )
    test_long = generate_split_rows(
        test_clusters, count=300, split_name="test_long_context_hallucination", seed=20261212,
        long_ratio=1.0, allowed_subtypes=all_subtypes, multi_span_ratio=0.22, serial_offset=40000,
    )

    span_splits = {
        "train": train_rows,
        "validation": val_rows,
        "test_span_numeric_legal": test_num_legal,
        "test_span_negation_unsupported": test_neg_unsup,
        "test_long_context_hallucination": test_long,
    }
    audit = audit_and_assert(span_splits)

    for sname, rows in span_splits.items():
        write_jsonl(out_dir / f"{sname}.jsonl", rows, drop_internal=True)

    # Stage-2 SFT datasets (2,400 train + 300 unseen eval strictly split by clusters)
    rng = random.Random(20261208)
    tr_long = [r for r in train_rows if r["is_long_context"]]
    tr_short = [r for r in train_rows if not r["is_long_context"]]
    rng.shuffle(tr_long)
    rng.shuffle(tr_short)
    sft_train_src = tr_long[:800] + tr_short[:1600]
    rng.shuffle(sft_train_src)
    sft_train = [format_sft_example(r) for r in sft_train_src]

    te_sft_src = test_num_legal[:100] + test_neg_unsup[:100] + test_long[:100]
    sft_eval = [format_sft_example(r) for r in te_sft_src]
    write_jsonl(out_dir / "llm_sft_train.jsonl", sft_train, drop_internal=False)
    write_jsonl(out_dir / "llm_sft_eval.jsonl", sft_eval, drop_internal=False)

    # Curate 10 diverse presets for Browser Span Highlighter Playground (clean unseen test examples)
    preset_candidates = (
        [r for r in test_num_legal if r["is_hallucinated"]][:3]
        + [r for r in test_neg_unsup if r["is_hallucinated"]][:3]
        + [r for r in test_long if r["is_hallucinated"]][:2]
        + [r for r in test_num_legal if not r["is_hallucinated"]][:1]
        + [r for r in test_long if not r["is_hallucinated"]][:1]
    )
    presets = []
    for idx, r in enumerate(preset_candidates, start=1):
        label_kind = r["primary_error_type"] if r["is_hallucinated"] else "faithful"
        ctx_tag = "Long 800w+" if r["is_long_context"] else "Regulasi"
        presets.append({
            "id": r["id"],
            "label": f"#{idx} [{ctx_tag}] {r['domain'].split('_')[0].upper()} — {label_kind}",
            "domain": r["domain"],
            "question": r["question"],
            "context": r["context"],
            "answer": r["answer"],
            "is_hallucinated": bool(r["is_hallucinated"]),
            "gold_spans": r["hallucinated_spans"],
        })
    (out_dir / "demo_presets.json").write_text(json.dumps(presets, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audit["sft_train_count"] = len(sft_train)
    audit["sft_eval_count"] = len(sft_eval)
    audit["demo_presets_count"] = len(presets)
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
