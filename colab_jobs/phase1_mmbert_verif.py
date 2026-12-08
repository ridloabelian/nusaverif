#!/usr/bin/env python3
"""Phase 1 on Colab GPU:
1. 60-second smoke test (TokenClassification training + eager FP32 ONNX roundtrip parity)
2. External data: zero-leakage TyDiQA-ID grounding enrichment (2,400 train rows) +
   zero-shot external benchmarks (mteb/indonli test_expert n=2,000 & Kicaulah/rag-faithfulness-benchmark n=93)
3. Checkpointed baseline evaluation across all 5 suites:
   - Untuned jhu-clsp/mmBERT-small
   - MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (512-cap multilingual NLI)
   - KRLabsOrg/lettucedect-v2-mmbert-base (EMNLP 2026 frontier multilingual span detector)
4. 3-epoch FP16/BF16 Fine-tuning of NusaVerif-mmBERT (jhu-clsp/mmBERT-small, max_len=1792) +
   validation threshold calibration
5. 5-candidate selective QUInt8 ONNX search (24 mixed probe up to 1,536 tokens) + full 5-suite ONNX eval
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

torch._dynamo.config.disable = True
torch.backends.cuda.matmul.allow_tf32 = True

BASE_MODEL_ID = "jhu-clsp/mmBERT-small"
LETTUCE_V2_ID = "KRLabsOrg/lettucedect-v2-mmbert-base"
MDEBERTA_NLI_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def format_segment_a(context: str, question: str) -> str:
    q = (question or "").strip()
    if q:
        return f"Konteks:\n{context}\n\nPertanyaan:\n{q}"
    return f"Konteks:\n{context}"


def encode_pair_row(
    row: dict[str, Any],
    tokenizer: Any,
    max_length: int,
    with_labels: bool = True,
) -> dict[str, Any]:
    seg_a = format_segment_a(str(row["context"]), str(row.get("question", "")))
    answer = str(row["answer"])
    spans = row.get("hallucinated_spans") or []

    enc = tokenizer(
        seg_a,
        answer,
        truncation="only_first",
        max_length=max_length,
        return_offsets_mapping=True,
    )
    input_ids = list(enc["input_ids"])
    attention_mask = list(enc["attention_mask"])
    seq_ids = list(enc.sequence_ids(0))
    offsets = list(enc["offset_mapping"])

    labels = [-100] * len(input_ids)
    ans_tok_indices: list[int] = []
    ans_char_spans: list[tuple[int, int]] = []

    span_intervals = [(int(sp["start"]), int(sp["end"])) for sp in spans]
    for i, (sid, (cs, ce)) in enumerate(zip(seq_ids, offsets)):
        if sid == 1 and ce > cs:
            ans_tok_indices.append(i)
            ans_char_spans.append((int(cs), int(ce)))
            if with_labels:
                hit = any((cs < e and ce > s) for s, e in span_intervals)
                labels[i] = 1 if hit else 0

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "ans_tok_indices": ans_tok_indices,
        "ans_char_spans": ans_char_spans,
    }


class VerifTokenDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int = 1792, with_labels: bool = True) -> None:
        self.items: list[dict[str, Any]] = []
        skipped_no_ans = 0
        for r in rows:
            item = encode_pair_row(r, tokenizer, max_length=max_length, with_labels=with_labels)
            if not item["ans_tok_indices"]:
                skipped_no_ans += 1
                continue
            self.items.append(item)
        print(f"[VerifTokenDataset] loaded={len(self.items)} skipped_empty_ans={skipped_no_ans}", flush=True)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def make_token_collator(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        ml = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), ml), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), ml), dtype=torch.long)
        labels = torch.full((len(batch), ml), -100, dtype=torch.long)
        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "ans_tok_indices": [x["ans_tok_indices"] for x in batch],
            "ans_char_spans": [x["ans_char_spans"] for x in batch],
        }

    return collate


def build_bucketed_loader(dataset: VerifTokenDataset, batch_size: int, collate_fn: Any, seed: int) -> DataLoader:
    rng = random.Random(seed)
    idxs = list(range(len(dataset)))
    rng.shuffle(idxs)
    win = max(batch_size * 12, 64)
    batches: list[list[int]] = []
    for s in range(0, len(idxs), win):
        chunk = idxs[s : s + win]
        chunk.sort(key=lambda idx: len(dataset.items[idx]["input_ids"]))
        for bs in range(0, len(chunk), batch_size):
            batches.append(chunk[bs : bs + batch_size])
    rng.shuffle(batches)
    flat = [i for b in batches for i in b]
    return DataLoader(dataset, batch_size=batch_size, sampler=flat, shuffle=False, collate_fn=collate_fn)


def compute_verif_metrics(
    rows: list[dict[str, Any]],
    per_row_tok_preds: list[list[tuple[int, int, float]]],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute honest example-level + char-span + token metrics over answer segments."""
    y_ex_true: list[int] = []
    y_ex_prob: list[float] = []
    y_ex_pred: list[int] = []
    y_tok_true: list[int] = []
    y_tok_pred: list[int] = []

    has_char_spans = any("hallucinated_spans" in r for r in rows)
    char_tp = char_fp = char_fn = 0

    for row, tok_list in zip(rows, per_row_tok_preds):
        gold_ex = 1 if row.get("is_hallucinated") else 0
        y_ex_true.append(gold_ex)

        max_p = max((p for _, _, p in tok_list), default=0.0)
        y_ex_prob.append(float(max_p))
        y_ex_pred.append(1 if max_p >= threshold else 0)

        gold_spans = [(int(sp["start"]), int(sp["end"])) for sp in (row.get("hallucinated_spans") or [])]
        if gold_spans:
            gold_chars = set()
            for s, e in gold_spans:
                gold_chars.update(range(s, e))
        else:
            gold_chars = set()

        pred_chars: set[int] = set()
        for cs, ce, prob in tok_list:
            p_lbl = 1 if prob >= threshold else 0
            if has_char_spans and (gold_spans or gold_ex == 0):
                t_lbl = 1 if any((cs < e and ce > s) for s, e in gold_spans) else 0
                y_tok_true.append(t_lbl)
                y_tok_pred.append(p_lbl)
            if p_lbl == 1:
                pred_chars.update(range(cs, ce))

        if has_char_spans:
            tp_i = len(gold_chars & pred_chars)
            fp_i = len(pred_chars - gold_chars)
            fn_i = len(gold_chars - pred_chars)
            char_tp += tp_i
            char_fp += fp_i
            char_fn += fn_i

    n = len(rows)
    acc = float(accuracy_score(y_ex_true, y_ex_pred))
    ex_f1 = float(f1_score(y_ex_true, y_ex_pred, zero_division=0))
    macro_f1 = float(f1_score(y_ex_true, y_ex_pred, average="macro", zero_division=0))
    auc = float(roc_auc_score(y_ex_true, y_ex_prob)) if len(set(y_ex_true)) > 1 else None

    faith_idx = [i for i, y in enumerate(y_ex_true) if y == 0]
    faith_spec = (
        float(sum(1 for i in faith_idx if y_ex_pred[i] == 0) / len(faith_idx))
        if faith_idx
        else None
    )

    out: dict[str, Any] = {
        "n": n,
        "threshold": round(threshold, 3),
        "example_accuracy": round(acc, 4),
        "example_f1": round(ex_f1, 4),
        "example_macro_f1": round(macro_f1, 4),
        "example_roc_auc": round(auc, 4) if auc is not None else None,
        "faithful_specificity": round(faith_spec, 4) if faith_spec is not None else None,
    }
    if y_tok_true:
        out["token_f1"] = round(float(f1_score(y_tok_true, y_tok_pred, zero_division=0)), 4)
    else:
        out["token_f1"] = None
    if has_char_spans:
        prec = char_tp / max(1, char_tp + char_fp)
        rec = char_tp / max(1, char_tp + char_fn)
        cf1 = (2 * prec * rec / max(1e-12, prec + rec)) if (prec + rec) > 0 else 0.0
        out["char_span_precision"] = round(prec, 4)
        out["char_span_recall"] = round(rec, 4)
        out["char_span_f1"] = round(cf1, 4)
    else:
        out["char_span_f1"] = None
    return out


@torch.no_grad()
def predict_token_probs_pytorch(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    compute_dtype: torch.dtype,
    max_length: int = 2048,
    token_budget: int = 16384,
    halluc_idx: int = 1,
    log_tag: str = "",
) -> list[list[tuple[int, int, float]]]:
    model.eval()
    pad_id = int(tokenizer.pad_token_id or 0)
    encoded_rows: list[tuple[int, dict[str, Any]]] = []
    for idx, r in enumerate(rows):
        enc = encode_pair_row(r, tokenizer, max_length=max_length, with_labels=False)
        encoded_rows.append((idx, enc))

    # Length-sorted dynamic token-budget batching (matches T4/L4 VRAM safely)
    encoded_rows.sort(key=lambda t: len(t[1]["input_ids"]))
    per_row_probs: list[list[tuple[int, int, float]]] = [[] for _ in rows]

    t0 = time.time()
    cursor = 0
    total = len(encoded_rows)
    while cursor < total:
        chunk: list[tuple[int, dict[str, Any]]] = []
        cur_max = 0
        while cursor < total:
            nxt = encoded_rows[cursor]
            nlen = len(nxt[1]["input_ids"])
            cand_max = max(cur_max, nlen)
            cand_bs = len(chunk) + 1
            eff_cap = 12 if cand_max >= 1024 else 32
            if chunk and (cand_bs > eff_cap or cand_bs * cand_max > token_budget):
                break
            chunk.append(nxt)
            cur_max = cand_max
            cursor += 1
            if len(chunk) >= eff_cap:
                break

        ids = torch.full((len(chunk), cur_max), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), cur_max), dtype=torch.long)
        for bi, (_, item) in enumerate(chunk):
            L = len(item["input_ids"])
            ids[bi, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
            mask[bi, :L] = 1
        ids = ids.to(device)
        mask = mask.to(device)
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            logits = model(input_ids=ids, attention_mask=mask).logits
        probs = torch.softmax(logits.float(), dim=-1)[:, :, halluc_idx].cpu().numpy()

        for bi, (orig_idx, item) in enumerate(chunk):
            tok_idxs = item["ans_tok_indices"]
            char_spans = item["ans_char_spans"]
            per_row_probs[orig_idx] = [
                (cs, ce, float(probs[bi, t_i]))
                for t_i, (cs, ce) in zip(tok_idxs, char_spans)
            ]
        if log_tag and (cursor % 250 == 0 or cursor >= total):
            print(f"    [{log_tag}] {cursor}/{total} ({time.time() - t0:.1f}s)", flush=True)
    return per_row_probs


def predict_token_probs_onnx(
    sess: ort.InferenceSession,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    max_length: int = 2048,
    batch_size: int = 8,
    halluc_idx: int = 1,
    log_tag: str = "",
) -> list[list[tuple[int, int, float]]]:
    pad_id = int(tokenizer.pad_token_id or 0)
    encoded_rows: list[tuple[int, dict[str, Any]]] = [
        (idx, encode_pair_row(r, tokenizer, max_length=max_length, with_labels=False))
        for idx, r in enumerate(rows)
    ]
    encoded_rows.sort(key=lambda t: len(t[1]["input_ids"]))
    per_row_probs: list[list[tuple[int, int, float]]] = [[] for _ in rows]

    t0 = time.time()
    cursor = 0
    total = len(encoded_rows)
    while cursor < total:
        chunk: list[tuple[int, dict[str, Any]]] = []
        cur_max = 0
        while cursor < total:
            nxt = encoded_rows[cursor]
            nlen = len(nxt[1]["input_ids"])
            cand_max = max(cur_max, nlen)
            eff_cap = min(batch_size, 4) if cand_max >= 1024 else batch_size
            if chunk and len(chunk) >= eff_cap:
                break
            chunk.append(nxt)
            cur_max = cand_max
            cursor += 1
            if len(chunk) >= eff_cap:
                break
        ml = cur_max
        ids = np.full((len(chunk), ml), pad_id, dtype=np.int64)
        mask = np.zeros((len(chunk), ml), dtype=np.int64)
        for bi, (_, item) in enumerate(chunk):
            L = len(item["input_ids"])
            ids[bi, :L] = np.array(item["input_ids"], dtype=np.int64)
            mask[bi, :L] = 1
        logits = sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0].astype(np.float32)
        logits -= np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
        hall_probs = probs[:, :, halluc_idx]
        for bi, (orig_idx, item) in enumerate(chunk):
            per_row_probs[orig_idx] = [
                (cs, ce, float(hall_probs[bi, t_i]))
                for t_i, (cs, ce) in zip(item["ans_tok_indices"], item["ans_char_spans"])
            ]
        done = cursor
        if log_tag and (done % 240 < len(chunk) or done >= total):
            print(f"    [ONNX {log_tag}] {done}/{total} ({time.time() - t0:.1f}s)", flush=True)
    return per_row_probs


def prepare_external_datasets(work_dir: Path) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Build 2,400 zero-leakage TyDiQA-ID grounding rows + load mteb/indonli & Kicaulah benchmarks."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tydi_path = work_dir / "tydiqa_verif_train.jsonl"
    ext_path = work_dir / "external_zero_shot_suites.json"

    if tydi_path.exists() and ext_path.exists():
        print("[Step 1B] Reusing cached external datasets from /content/work", flush=True)
        return load_jsonl(tydi_path), json.loads(ext_path.read_text(encoding="utf-8"))

    # 1. TyDiQA-ID train only (zero leakage vs validation & test) -> 2,400 Wikipedia span rows
    tydi_tr = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="train")
    id_rows = [r for r in tydi_tr if str(r.get("id", "")).startswith("indonesian-")]
    rng = random.Random(20261208)
    rng.shuffle(id_rows)

    seen_ctx: set[str] = set()
    clean_tydi: list[dict[str, Any]] = []
    for r in id_rows:
        ctx = str(r["context"]).strip()
        q = str(r["question"]).strip()
        ans_texts = (r.get("answers") or {}).get("text") or []
        if not ans_texts or len(ctx.split()) < 25:
            continue
        ans_span = str(ans_texts[0]).strip()
        if not ans_span or len(ans_span) > 120 or ans_span not in ctx:
            continue
        norm_c = re.sub(r"\s+", " ", ctx.lower())
        if norm_c in seen_ctx:
            continue
        seen_ctx.add(norm_c)
        clean_tydi.append({"id": str(r["id"]), "title": str(r.get("title", "")), "context": ctx, "question": q, "ans": ans_span})
        if len(clean_tydi) >= 1200:
            break

    ent_pool = [c["ans"] for c in clean_tydi]
    tydi_verif_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(clean_tydi):
        ctx = item["context"]
        q = item["question"]
        gold_ans = item["ans"]
        title = item["title"]

        # Positive faithful example
        if title:
            f_ans = f"Berdasarkan referensi mengenai {title}, jawaban tepat sesuai dokumen adalah {gold_ans}."
        else:
            f_ans = f"Mengacu teks sumber, keterangan yang disebutkan adalah {gold_ans}."
        tydi_verif_rows.append({
            "id": f"tydi_f_{idx + 1:04d}",
            "split": "tydiqa_train",
            "domain": "wikipedia_id",
            "cluster_id": f"tydi_{idx + 1:04d}",
            "question": q,
            "context": ctx,
            "answer": f_ans,
            "is_hallucinated": False,
            "hallucinated_spans": [],
        })

        # Negative subtle counterfactual corruption
        m_num = re.search(r"\b(\d{1,4})\b", gold_ans)
        if m_num:
            orig_num = int(m_num.group(1))
            delta = 17 if orig_num > 1900 else (orig_num + 7 if orig_num > 0 else 5)
            new_num = str(orig_num + delta if orig_num <= 1990 else orig_num - 19)
            bad_span = gold_ans[: m_num.start(1)] + new_num + gold_ans[m_num.end(1) :]
            err_t = "numeric_distortion"
        elif idx % 2 == 0:
            bad_span = ent_pool[(idx + 73) % len(ent_pool)]
            if bad_span.lower() == gold_ans.lower():
                bad_span = ent_pool[(idx + 149) % len(ent_pool)]
            err_t = "entity_swap"
        else:
            bad_span = "sebagaimana tercantum pada Pasal 78 Piagam Khusus Wilayah Tahun 2025"
            err_t = "legal_citation_fabrication"

        if err_t == "legal_citation_fabrication":
            h_ans = f"Menurut rujukan {title or 'artikel tersebut'}, tercatat keterangan yakni {gold_ans}, {bad_span}."
        else:
            h_ans = f"Berdasarkan referensi mengenai {title or 'topik ini'}, jawaban yang tercantum adalah {bad_span}."

        st_pos = h_ans.find(bad_span)
        assert st_pos >= 0
        tydi_verif_rows.append({
            "id": f"tydi_h_{idx + 1:04d}",
            "split": "tydiqa_train",
            "domain": "wikipedia_id",
            "cluster_id": f"tydi_{idx + 1:04d}",
            "question": q,
            "context": ctx,
            "answer": h_ans,
            "is_hallucinated": True,
            "hallucinated_spans": [
                {"start": st_pos, "end": st_pos + len(bad_span), "text": bad_span, "error_type": err_t}
            ],
        })

    tydi_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in tydi_verif_rows) + "\n", encoding="utf-8")

    # 2. Zero-Shot External #1: mteb/indonli (test_expert n=2,000; labels: 1=entailment/faithful, 0=not-entailed/hallucinated)
    indonli_ds = load_dataset("mteb/indonli", split="test_expert")
    indonli_rows = [
        {
            "id": f"indonli_exp_{i + 1:04d}",
            "context": str(r["sentence1"]),
            "question": "",
            "answer": str(r["sentence2"]),
            "is_hallucinated": (int(r["labels"]) == 0),
        }
        for i, r in enumerate(indonli_ds)
    ]

    # 3. Zero-Shot External #2: Kicaulah/rag-faithfulness-benchmark (all 93 rows across train+val+test)
    kicaulah_rows: list[dict[str, Any]] = []
    for sp_name in ["train", "validation", "test"]:
        ds_k = load_dataset("Kicaulah/rag-faithfulness-benchmark", split=sp_name)
        for r in ds_k:
            kicaulah_rows.append({
                "id": str(r["example_id"]),
                "language": str(r.get("language", "unknown")),
                "context": str(r["context"]),
                "question": str(r["question"]),
                "answer": str(r["generated_answer"]),
                "is_hallucinated": (not bool(r["is_contextually_faithful"])),
            })

    ext_suites = {
        "mteb_indonli_expert": indonli_rows,
        "kicaulah_rag_faithfulness_all": kicaulah_rows,
        "kicaulah_rag_faithfulness_id": [r for r in kicaulah_rows if r.get("language") == "id"],
    }
    ext_path.write_text(json.dumps(ext_suites, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Step 1B External Loaded] tydiqa_train={len(tydi_verif_rows)}, "
        f"indonli_expert={len(indonli_rows)}, kicaulah_all={len(kicaulah_rows)}, "
        f"kicaulah_id={len(ext_suites['kicaulah_rag_faithfulness_id'])}",
        flush=True,
    )
    return tydi_verif_rows, ext_suites


@torch.no_grad()
def eval_mdeberta_nli_suites(suites: dict[str, list[dict[str, Any]]], device: torch.device, compute_dtype: torch.dtype) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MDEBERTA_NLI_ID, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(MDEBERTA_NLI_ID).to(device).eval()

    id2lbl = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    entail_idx = next((idx for idx, name in id2lbl.items() if "entail" in name), 0)
    print(f"  [mDeBERTa-v3 NLI] id2label={id2lbl}, entail_idx={entail_idx}", flush=True)

    results: dict[str, Any] = {}
    for sname, rows in suites.items():
        y_true = [1 if r.get("is_hallucinated") else 0 for r in rows]
        probs: list[float] = []
        for s in range(0, len(rows), 24):
            chunk = rows[s : s + 24]
            premises = [format_segment_a(str(r["context"]), str(r.get("question", ""))) for r in chunk]
            hyps = [str(r["answer"]) for r in chunk]
            enc = tok(premises, hyps, padding=True, truncation="only_first", max_length=512, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                logits = model(**enc).logits
            sm = torch.softmax(logits.float(), dim=-1)[:, entail_idx].cpu().tolist()
            probs.extend([float(1.0 - p) for p in sm])

        preds = [1 if p >= 0.5 else 0 for p in probs]
        faith_idx = [i for i, y in enumerate(y_true) if y == 0]
        results[sname] = {
            "n": len(rows),
            "threshold": 0.5,
            "example_accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "example_f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            "example_macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
            "example_roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(set(y_true)) > 1 else None,
            "faithful_specificity": round(float(sum(1 for i in faith_idx if preds[i] == 0) / len(faith_idx)), 4) if faith_idx else None,
            "char_span_f1": None,
            "token_f1": None,
        }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def eval_token_classifier_suites(
    model: Any,
    tokenizer: Any,
    suites: dict[str, list[dict[str, Any]]],
    device: torch.device,
    compute_dtype: torch.dtype,
    threshold: float = 0.5,
    tag: str = "model",
) -> dict[str, Any]:
    id2lbl = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    hall_idx = next((idx for idx, name in id2lbl.items() if "halluc" in name or "unsupported" in name), 1)
    res: dict[str, Any] = {}
    for sname, rows in suites.items():
        tok_probs = predict_token_probs_pytorch(
            model, tokenizer, rows, device=device, compute_dtype=compute_dtype,
            max_length=2048, halluc_idx=hall_idx, log_tag=f"{tag}:{sname}",
        )
        res[sname] = compute_verif_metrics(rows, tok_probs, threshold=threshold)
    return res


def extract_layer_index(node_name: str) -> int | None:
    m = re.search(r"(?:^|[./])layers[./](\d+)(?:[./]|$)", node_name)
    return int(m.group(1)) if m else None


def classify_quant_nodes(onnx_path: Path, num_layers: int) -> dict[str, list[str]]:
    model_proto = onnx.load(str(onnx_path), load_external_data=False)
    init_names = {init.name for init in model_proto.graph.initializer}

    dyn_attn_matmuls: list[str] = []
    head_nodes: list[str] = []
    mlp_wo_nodes: list[str] = []
    mlp_all_nodes: list[str] = []
    top4_nodes: list[str] = []
    top6_nodes: list[str] = []

    top4_cut = max(0, num_layers - 4)
    top6_cut = max(0, num_layers - 6)

    for node in model_proto.graph.node:
        if node.op_type not in {"MatMul", "Gemm"} or not node.name:
            continue
        lname = node.name.lower()
        has_init = any(inp in init_names for inp in node.input)

        if node.op_type == "MatMul" and not has_init:
            dyn_attn_matmuls.append(node.name)

        if any(k in lname for k in ("classifier", "/head/", ".head.")):
            head_nodes.append(node.name)

        if "/mlp/" in lname or ".mlp." in lname or "_mlp_" in lname:
            mlp_all_nodes.append(node.name)
            if "/wo/" in lname or ".wo." in lname or lname.endswith("/wo") or "/wo_" in lname:
                mlp_wo_nodes.append(node.name)

        l_idx = extract_layer_index(node.name)
        if l_idx is not None:
            if l_idx >= top4_cut:
                top4_nodes.append(node.name)
            if l_idx >= top6_cut:
                top6_nodes.append(node.name)

    return {
        "dyn_attn_matmuls": sorted(set(dyn_attn_matmuls)),
        "head_nodes": sorted(set(head_nodes)),
        "mlp_wo_nodes": sorted(set(mlp_wo_nodes)),
        "mlp_all_nodes": sorted(set(mlp_all_nodes)),
        "top4_nodes": sorted(set(top4_nodes)),
        "top6_nodes": sorted(set(top6_nodes)),
    }


def export_and_select_quint8_onnx(
    model_dir: Path,
    tokenizer: Any,
    suites: dict[str, list[dict[str, Any]]],
    threshold: float,
) -> dict[str, Any]:
    """Export eager FP32 ONNX -> validate parity -> run C1..C5 selective QUInt8 search -> pick winner."""
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(str(model_dir))
    cfg.reference_compile = False
    cfg._attn_implementation = "eager"
    num_layers = int(getattr(cfg, "num_hidden_layers", 22))

    pt_model = AutoModelForTokenClassification.from_pretrained(str(model_dir), config=cfg, torch_dtype=torch.float32).cpu().eval()
    pt_model.config.reference_compile = False
    pt_model.config._attn_implementation = "eager"

    tmp_dir = Path(tempfile.mkdtemp(prefix="nusaverif_onnx_"))
    try:
        fp32_path = tmp_dir / "fp32.onnx"
        prep_path = tmp_dir / "prep.onnx"

        cls_id = int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 2)
        sep_id = int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 1)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        dummy_ids = torch.tensor([[cls_id, 100, 101, sep_id, 200, 201, sep_id, pad_id]], dtype=torch.long)
        dummy_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.long)

        torch.onnx.export(
            pt_model,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size", 1: "sequence_length"},
            },
        )

        quant_src = fp32_path
        used_preprocess = False
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process

            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
            if prep_path.exists() and prep_path.stat().st_size > 0:
                quant_src = prep_path
                used_preprocess = True
        except Exception as exc:
            print(f"[warn] quant_pre_process skipped ({exc}); using raw fp32.onnx", flush=True)

        # Build 24-item mixed probe: 8 numeric_legal + 8 negation_unsupported + 8 long_context
        probe_rows = (
            suites["test_span_numeric_legal"][:8]
            + suites["test_span_negation_unsupported"][:8]
            + suites["test_long_context_hallucination"][:8]
        )

        sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        pt_probe = predict_token_probs_pytorch(
            pt_model, tokenizer, probe_rows, device=torch.device("cpu"), compute_dtype=torch.float32, max_length=1536, token_budget=8192
        )
        ort32_probe = predict_token_probs_onnx(sess_fp32, tokenizer, probe_rows, max_length=1536, batch_size=4)
        del pt_model, sess_fp32
        gc.collect()

        pt_flat = np.array([p for row in pt_probe for _, _, p in row], dtype=np.float64)
        o32_flat = np.array([p for row in ort32_probe for _, _, p in row], dtype=np.float64)
        fp32_vs_pt_diff = float(np.max(np.abs(pt_flat - o32_flat)))

        # Padding invariance check on sample row
        sample_enc = encode_pair_row(probe_rows[0], tokenizer, max_length=512, with_labels=False)
        raw_ids = np.array([sample_enc["input_ids"]], dtype=np.int64)
        raw_mask = np.ones_like(raw_ids)
        pad_n = 16
        wide_ids = np.pad(raw_ids, ((0, 0), (0, pad_n)), constant_values=pad_id)
        wide_mask = np.pad(raw_mask, ((0, 0), (0, pad_n)), constant_values=0)
        sess_chk = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        l_tight = sess_chk.run(["logits"], {"input_ids": raw_ids, "attention_mask": raw_mask})[0][0]
        l_wide = sess_chk.run(["logits"], {"input_ids": wide_ids, "attention_mask": wide_mask})[0][0, : raw_ids.shape[1]]
        pad_diff = float(np.max(np.abs(l_tight - l_wide)))
        del sess_chk

        print(f"[FP32 ONNX Parity] max_prob_abs_diff={fp32_vs_pt_diff:.2e}, padding_diff={pad_diff:.2e}, pre_process={used_preprocess}", flush=True)
        assert fp32_vs_pt_diff < 1e-4, f"FP32 parity drift too large: {fp32_vs_pt_diff}"
        assert pad_diff < 1e-5, f"Padding invariance failed: {pad_diff}"

        ng = classify_quant_nodes(quant_src, num_layers=num_layers)
        base_keep = ng["dyn_attn_matmuls"] + ng["head_nodes"]
        print("[Graph Nodes]", json.dumps({k: len(v) for k, v in ng.items()}, indent=2), flush=True)

        candidates = [
            {"name": "C1_no_reduce_fp32_attn", "op_types": ["MatMul", "Gemm", "Gather"], "exclude": sorted(set(base_keep))},
            {"name": "C2_no_reduce_fp32_attn_mlp_wo", "op_types": ["MatMul", "Gemm", "Gather"], "exclude": sorted(set(base_keep + ng["mlp_wo_nodes"]))},
            {"name": "C3_no_reduce_fp32_attn_mlp_wo_top4", "op_types": ["MatMul", "Gemm", "Gather"], "exclude": sorted(set(base_keep + ng["mlp_wo_nodes"] + ng["top4_nodes"]))},
            {"name": "C4_no_reduce_fp32_attn_mlp_top6", "op_types": ["MatMul", "Gemm", "Gather"], "exclude": sorted(set(base_keep + ng["mlp_all_nodes"] + ng["top6_nodes"]))},
            {"name": "C5_gather_only_int8", "op_types": ["Gather"], "exclude": []},
        ]
        supports_reduce = "reduce_range" in inspect.signature(quantize_dynamic).parameters
        trials: list[dict[str, Any]] = []
        cand_paths: dict[str, Path] = {}

        for cand in candidates:
            cname = cand["name"]
            out_cand = tmp_dir / f"{cname}.onnx"
            q_kwargs: dict[str, Any] = {
                "model_input": str(quant_src),
                "model_output": str(out_cand),
                "weight_type": QuantType.QUInt8,
                "per_channel": True,
                "op_types_to_quantize": cand["op_types"],
                "nodes_to_exclude": cand["exclude"],
                "extra_options": {"MatMulConstBOnly": True},
            }
            if supports_reduce:
                q_kwargs["reduce_range"] = False
            quantize_dynamic(**q_kwargs)

            size_mb = round(out_cand.stat().st_size / (1024 * 1024), 2)
            sess_q = ort.InferenceSession(str(out_cand), providers=["CPUExecutionProvider"])
            oq_probe = predict_token_probs_onnx(sess_q, tokenizer, probe_rows, max_length=1536, batch_size=4)
            del sess_q
            gc.collect()

            oq_flat = np.array([p for row in oq_probe for _, _, p in row], dtype=np.float64)
            max_prob_diff = float(np.max(np.abs(o32_flat - oq_flat)))
            mean_prob_diff = float(np.mean(np.abs(o32_flat - oq_flat)))
            flips = float(np.mean((o32_flat >= threshold) != (oq_flat >= threshold)))
            prob_cos = float(np.dot(o32_flat, oq_flat) / (np.linalg.norm(o32_flat) * np.linalg.norm(oq_flat) + 1e-12))

            rec = {
                "name": cname,
                "size_mb": size_mb,
                "excluded_node_count": len(cand["exclude"]),
                "max_prob_abs_diff": round(max_prob_diff, 5),
                "mean_prob_abs_diff": round(mean_prob_diff, 5),
                "token_flip_rate": round(flips, 5),
                "prob_cosine_sim": round(prob_cos, 6),
            }
            trials.append(rec)
            cand_paths[cname] = out_cand
            print(f"  [ONNX Trial] {json.dumps(rec)}", flush=True)

        passing = [t for t in trials if t["max_prob_abs_diff"] <= 0.03 and t["token_flip_rate"] <= 0.01]
        if passing:
            winner = min(passing, key=lambda t: (t["size_mb"], t["max_prob_abs_diff"]))
        else:
            winner = min(trials, key=lambda t: (t["token_flip_rate"], t["max_prob_abs_diff"]))

        print(f"=== Selected Winning ONNX: {winner['name']} ===", flush=True)
        final_onnx = onnx_dir / "nusaverif-mmbert-v1-int8.onnx"
        shutil.copy2(cand_paths[winner["name"]], final_onnx)
        for stale in onnx_dir.glob("*.onnx.data"):
            stale.unlink()

        # CPU latency benchmark
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, os.cpu_count() or 2)
        win_sess = ort.InferenceSession(str(final_onnx), opts, providers=["CPUExecutionProvider"])
        b_enc = encode_pair_row(probe_rows[0], tokenizer, max_length=512, with_labels=False)
        b_feeds = {
            "input_ids": np.array([b_enc["input_ids"]], dtype=np.int64),
            "attention_mask": np.array([b_enc["attention_mask"]], dtype=np.int64),
        }
        for _ in range(4):
            win_sess.run(["logits"], b_feeds)
        t_lat = time.perf_counter()
        for _ in range(25):
            win_sess.run(["logits"], b_feeds)
        cpu_ms = round(((time.perf_counter() - t_lat) / 25) * 1000.0, 2)

        onnx_results = {}
        kicaulah_all_probs_map: dict[str, list[tuple[int, int, float]]] = {}
        for sname, rows in suites.items():
            if sname == "kicaulah_rag_faithfulness_id" and kicaulah_all_probs_map:
                tok_probs = [kicaulah_all_probs_map[str(r["id"])] for r in rows]
            else:
                tok_probs = predict_token_probs_onnx(win_sess, tokenizer, rows, max_length=2048, batch_size=8, log_tag=sname)
                if sname == "kicaulah_rag_faithfulness_all":
                    kicaulah_all_probs_map = {str(r["id"]): tp for r, tp in zip(rows, tok_probs)}
            onnx_results[sname] = compute_verif_metrics(rows, tok_probs, threshold=threshold)
        del win_sess
        gc.collect()

        return {
            "audit": {
                "recipe": winner["name"],
                "quant_pre_process": used_preprocess,
                "excluded_fp32_nodes": winner["excluded_node_count"],
                "reduce_range": False,
                "fp32_vs_pytorch_max_prob_abs_diff": fp32_vs_pt_diff,
                "fp32_padding_invariance_max_diff": pad_diff,
                "max_prob_abs_diff": winner["max_prob_abs_diff"],
                "mean_prob_abs_diff": winner["mean_prob_abs_diff"],
                "token_flip_rate": winner["token_flip_rate"],
                "prob_cosine_sim": winner["prob_cosine_sim"],
                "int8_onnx_size_mb": winner["size_mb"],
                "cpu_int8_ms_per_example": cpu_ms,
                "onnx_rel_path": "onnx/nusaverif-mmbert-v1-int8.onnx",
                "candidate_trials": trials,
            },
            "results": onnx_results,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    set_seed(42)
    data_dir = Path("/content/data/nusaverif_bench")
    work_dir = Path("/content/work")
    out_dir = Path("/content/out_mmbert_verif")
    ckpt_path = work_dir / "phase1_ckpt.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt: dict[str, Any] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}

    def save_ckpt() -> None:
        tmp = ckpt_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ckpt, indent=2) + "\n", encoding="utf-8")
        tmp.replace(ckpt_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sm_major = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    use_bf16 = device.type == "cuda" and sm_major >= 8 and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and compute_dtype == torch.float16
    print(f"=== Running NusaVerif Phase 1 on {device} (SM={sm_major}.x, dtype={compute_dtype}) ===", flush=True)

    train_nusa = load_jsonl(data_dir / "train.jsonl")
    val_nusa = load_jsonl(data_dir / "validation.jsonl")
    test_num = load_jsonl(data_dir / "test_span_numeric_legal.jsonl")
    test_neg = load_jsonl(data_dir / "test_span_negation_unsupported.jsonl")
    test_long = load_jsonl(data_dir / "test_long_context_hallucination.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=True)

    # Step 1A: 60s Smoke Test (Training + FP32 ONNX Parity)
    if not ckpt.get("smoke_ok"):
        print("\n=== [Step 1A] 60s Smoke Test (TokenClassification + ONNX Export) ===", flush=True)
        cfg_s = AutoConfig.from_pretrained(BASE_MODEL_ID)
        cfg_s.num_labels = 2
        cfg_s.id2label = {0: "supported", 1: "hallucinated"}
        cfg_s.label2id = {"supported": 0, "hallucinated": 1}
        cfg_s.reference_compile = False
        smoke_m = AutoModelForTokenClassification.from_pretrained(BASE_MODEL_ID, config=cfg_s).to(device)
        smoke_ds = VerifTokenDataset(train_nusa[:12], tokenizer, max_length=768)
        collate_fn = make_token_collator(tokenizer.pad_token_id or 0)
        smoke_loader = DataLoader(smoke_ds, batch_size=4, shuffle=False, collate_fn=collate_fn)
        opt_s = torch.optim.AdamW(smoke_m.parameters(), lr=2e-5)
        scaler_s = torch.amp.GradScaler("cuda", enabled=use_scaler)
        class_w = torch.tensor([1.0, 1.4], dtype=torch.float32, device=device)

        smoke_m.train()
        for st, b in enumerate(smoke_loader):
            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                logits = smoke_m(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
            with torch.amp.autocast("cuda", enabled=False):
                loss = F.cross_entropy(logits.float().view(-1, 2), b["labels"].to(device).view(-1), weight=class_w, ignore_index=-100)
            assert torch.isfinite(loss), f"Non-finite smoke loss: {loss}"
            if use_scaler:
                scaler_s.scale(loss).backward()
                scaler_s.step(opt_s)
                scaler_s.update()
            else:
                loss.backward()
                opt_s.step()
            print(f"  smoke step {st + 1}/3 loss={loss.item():.4f}", flush=True)

        smoke_m_cpu = smoke_m.float().cpu().eval()
        smoke_m_cpu.config._attn_implementation = "eager"
        smoke_onnx = work_dir / "smoke_verif.onnx"
        cls_id = int(tokenizer.cls_token_id or 2)
        sep_id = int(tokenizer.sep_token_id or 1)
        d_ids = torch.tensor([[cls_id, 100, sep_id, 200, 201, sep_id]], dtype=torch.long)
        d_msk = torch.ones_like(d_ids)
        torch.onnx.export(
            smoke_m_cpu, (d_ids, d_msk), str(smoke_onnx), opset_version=17, dynamo=False,
            do_constant_folding=True, input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "b", 1: "l"}, "attention_mask": {0: "b", 1: "l"}, "logits": {0: "b", 1: "l"}},
        )
        sess_s = ort.InferenceSession(str(smoke_onnx), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_l = smoke_m_cpu(input_ids=d_ids, attention_mask=d_msk).logits.numpy()
        ort_l = sess_s.run(["logits"], {"input_ids": d_ids.numpy(), "attention_mask": d_msk.numpy()})[0]
        s_diff = float(np.max(np.abs(pt_l - ort_l)))
        print(f"  [Smoke ONNX Parity] max_logit_abs_diff={s_diff:.2e}", flush=True)
        assert s_diff < 1e-4, f"Smoke ONNX parity failed: {s_diff}"
        smoke_onnx.unlink(missing_ok=True)
        del smoke_m, smoke_m_cpu, opt_s, sess_s
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        ckpt["smoke_ok"] = True
        save_ckpt()

    # Step 1B: External Datasets
    tydi_train, ext_suites = prepare_external_datasets(work_dir)

    suites = {
        "test_span_numeric_legal": test_num,
        "test_span_negation_unsupported": test_neg,
        "test_long_context_hallucination": test_long,
        "mteb_indonli_expert": ext_suites["mteb_indonli_expert"],
        "kicaulah_rag_faithfulness_all": ext_suites["kicaulah_rag_faithfulness_all"],
        "kicaulah_rag_faithfulness_id": ext_suites["kicaulah_rag_faithfulness_id"],
    }

    # Step 1C: Baselines (Checkpointed)
    print("\n=== [Step 1C] Evaluating Baselines Across All Suites ===", flush=True)
    if "baseline_untuned" not in ckpt:
        cfg_u = AutoConfig.from_pretrained(BASE_MODEL_ID)
        cfg_u.num_labels = 2
        cfg_u.id2label = {0: "supported", 1: "hallucinated"}
        cfg_u.label2id = {"supported": 0, "hallucinated": 1}
        cfg_u.reference_compile = False
        unt_m = AutoModelForTokenClassification.from_pretrained(BASE_MODEL_ID, config=cfg_u, torch_dtype=compute_dtype).to(device)
        ckpt["baseline_untuned"] = eval_token_classifier_suites(unt_m, tokenizer, suites, device, compute_dtype, threshold=0.5, tag="Untuned-mmBERT")
        del unt_m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        save_ckpt()
    print("[Baseline Untuned mmBERT-small]", json.dumps(ckpt["baseline_untuned"], indent=2), flush=True)

    if "baseline_mdeberta" not in ckpt:
        ckpt["baseline_mdeberta"] = eval_mdeberta_nli_suites(suites, device, compute_dtype)
        save_ckpt()
    print("[Baseline mDeBERTa-v3-mnli-xnli]", json.dumps(ckpt["baseline_mdeberta"], indent=2), flush=True)

    if "baseline_lettucedect_v2" not in ckpt:
        tok_ld = AutoTokenizer.from_pretrained(LETTUCE_V2_ID, use_fast=True)
        cfg_ld = AutoConfig.from_pretrained(LETTUCE_V2_ID)
        cfg_ld.reference_compile = False
        m_ld = AutoModelForTokenClassification.from_pretrained(LETTUCE_V2_ID, config=cfg_ld, torch_dtype=compute_dtype).to(device)
        ckpt["baseline_lettucedect_v2"] = eval_token_classifier_suites(m_ld, tok_ld, suites, device, compute_dtype, threshold=0.5, tag="LettuceDetect-v2")
        del m_ld, tok_ld
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        save_ckpt()
    print("[Baseline KRLabsOrg/lettucedect-v2-mmbert-base]", json.dumps(ckpt["baseline_lettucedect_v2"], indent=2), flush=True)

    # Step 1D: Train NusaVerif-mmBERT (3 Epochs)
    if not ckpt.get("trained_saved") or not (out_dir / "model.safetensors").exists():
        print("\n=== [Step 1D] Fine-Tuning NusaVerif-mmBERT (3 Epochs, max_length=1792) ===", flush=True)
        all_train_rows = train_nusa + tydi_train
        train_ds = VerifTokenDataset(all_train_rows, tokenizer, max_length=1792, with_labels=True)
        collate_fn = make_token_collator(tokenizer.pad_token_id or 0)

        cfg_tr = AutoConfig.from_pretrained(BASE_MODEL_ID)
        cfg_tr.num_labels = 2
        cfg_tr.id2label = {0: "supported", 1: "hallucinated"}
        cfg_tr.label2id = {"supported": 0, "hallucinated": 1}
        cfg_tr.reference_compile = False
        model = AutoModelForTokenClassification.from_pretrained(BASE_MODEL_ID, config=cfg_tr).to(device)

        epochs = 3
        batch_size = 8 if (device.type == "cuda" and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024**3) else 4
        grad_accum = 16 // batch_size
        steps_per_ep = (len(train_ds) + batch_size - 1) // batch_size
        total_opt_steps = max(1, (steps_per_ep // grad_accum) * epochs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(10, int(0.08 * total_opt_steps)), num_training_steps=total_opt_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        class_w = torch.tensor([1.0, 1.4], dtype=torch.float32, device=device)

        best_val_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        best_val_summary: dict[str, Any] = {}
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            loader = build_bucketed_loader(train_ds, batch_size=batch_size, collate_fn=collate_fn, seed=100 + epoch)
            model.train()
            run_loss = 0.0
            n_steps = 0
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(loader, start=1):
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                    logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
                with torch.amp.autocast("cuda", enabled=False):
                    loss_raw = F.cross_entropy(logits.float().view(-1, 2), batch["labels"].to(device).view(-1), weight=class_w, ignore_index=-100)
                    loss = loss_raw / grad_accum
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                run_loss += float(loss_raw.item())
                n_steps += 1

                if step % grad_accum == 0 or step == len(loader):
                    if use_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % 300 == 0 or step == len(loader):
                    print(
                        f"  [NusaVerif-mmBERT] epoch {epoch}/{epochs} step {step}/{len(loader)} "
                        f"avg_loss={run_loss / n_steps:.4f} elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

            val_probs = predict_token_probs_pytorch(
                model, tokenizer, val_nusa, device=device, compute_dtype=compute_dtype, max_length=2048, log_tag=f"val-ep{epoch}"
            )
            val_m = compute_verif_metrics(val_nusa, val_probs, threshold=0.5)
            val_score = 0.5 * float(val_m["char_span_f1"] or 0.0) + 0.5 * float(val_m["example_f1"])
            print(f"  [Epoch {epoch} Val] score={val_score:.4f} metrics={json.dumps(val_m)}", flush=True)
            if val_score > best_val_score:
                best_val_score = val_score
                best_val_summary = val_m
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state)
        model.half().eval()
        model.config.reference_compile = False
        model.save_pretrained(str(out_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(out_dir))

        # Calibrate probability threshold on validation.jsonl
        val_best_probs = predict_token_probs_pytorch(
            model, tokenizer, val_nusa, device=device, compute_dtype=compute_dtype, max_length=2048, log_tag="val-calib"
        )
        best_tau = 0.5
        best_tau_score = -1.0
        for tau in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
            tm = compute_verif_metrics(val_nusa, val_best_probs, threshold=tau)
            sc = 0.5 * float(tm["char_span_f1"] or 0.0) + 0.5 * float(tm["example_f1"])
            if sc > best_tau_score:
                best_tau_score = sc
                best_tau = tau
        print(f"[Threshold Calibration] recommended_threshold={best_tau} (val_score={best_tau_score:.4f})", flush=True)

        ckpt["trained_saved"] = True
        ckpt["train_seconds"] = round(time.time() - t0, 1)
        ckpt["train_rows"] = len(train_ds)
        ckpt["nusa_train_rows"] = len(train_nusa)
        ckpt["tydiqa_train_rows"] = len(tydi_train)
        ckpt["best_val_score"] = round(best_val_score, 4)
        ckpt["best_val_metrics"] = best_val_summary
        ckpt["recommended_threshold"] = best_tau
        ckpt["pytorch_fp16_results"] = eval_token_classifier_suites(
            model, tokenizer, suites, device, compute_dtype, threshold=best_tau, tag="NusaVerif-FP16"
        )
        del model, optimizer, scheduler, best_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        save_ckpt()

    rec_tau = float(ckpt["recommended_threshold"])
    print("[NusaVerif-mmBERT PyTorch FP16]", json.dumps(ckpt["pytorch_fp16_results"], indent=2), flush=True)

    # Step 1E: Selective QUInt8 ONNX Search + Full 5-Suite ONNX Evaluation
    print("\n=== [Step 1E] Exporting & Selecting Optimal QUInt8 ONNX ===", flush=True)
    onnx_bundle = export_and_select_quint8_onnx(out_dir, tokenizer, suites, threshold=rec_tau)
    print("[NusaVerif-mmBERT INT8 ONNX]", json.dumps(onnx_bundle["results"], indent=2), flush=True)

    eval_summary = {
        "model_id": "ridloabelian/nusaverif-mmbert-onnx",
        "base_model": BASE_MODEL_ID,
        "recommended_threshold": rec_tau,
        "training": {
            "method": "TokenClassification CrossEntropy(weight=[1.0, 1.4], ignore_index=-100) across 8K-RoPE pair context+answer",
            "nusa_train_rows": ckpt["nusa_train_rows"],
            "tydiqa_train_rows": ckpt["tydiqa_train_rows"],
            "total_train_rows": ckpt["train_rows"],
            "epochs": 3,
            "train_seconds": ckpt["train_seconds"],
            "best_val_score": ckpt["best_val_score"],
            "best_val_metrics": ckpt["best_val_metrics"],
        },
        "onnx_parity_audit": onnx_bundle["audit"],
        "baselines": {
            "untuned_mmbert_small": ckpt["baseline_untuned"],
            "mdeberta_v3_mnli_xnli": ckpt["baseline_mdeberta"],
            "lettucedect_v2_mmbert_base": ckpt["baseline_lettucedect_v2"],
        },
        "nusaverif_mmbert_pytorch_fp16": ckpt["pytorch_fp16_results"],
        "nusaverif_mmbert_int8_onnx": onnx_bundle["results"],
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8")

    verif_cfg = {
        "model_id": "ridloabelian/nusaverif-mmbert-onnx",
        "base_model": BASE_MODEL_ID,
        "recommended_threshold": rec_tau,
        "max_length": 2048,
        "id2label": {"0": "supported", "1": "hallucinated"},
        "hallucinated_label_id": 1,
        "bos_token_id": int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 2),
        "eos_token_id": int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 1),
        "pad_token_id": int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0),
        "segment_a_format": "Konteks:\n{context}\n\nPertanyaan:\n{question}",
    }
    (out_dir / "verif_config.json").write_text(json.dumps(verif_cfg, indent=2) + "\n", encoding="utf-8")

    checksums = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "checksums.sha256":
            rel = p.relative_to(out_dir).as_posix()
            checksums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    (out_dir / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print("\n=== Phase 1 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
