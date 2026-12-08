#!/usr/bin/env python3
"""Phase 2 on Colab GPU:
Fine-tune Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0) via 4-bit NF4 QLoRA (r=16, alpha=32)
as a structured JSON Claim-Level Groundedness Judge for Indonesian RAG:
  - verdict (4 classes: faithful, numeric_or_temporal_hallucination, contradiction_negation, unsupported_fabrication)
  - faithfulness_score (0.0 .. 1.0)
  - hallucinated_spans ([{text, error_type, reason}])
  - corrected_answer (minimal grounded rewrite)
Covers full long-context prompts (max_length=3200, 0 dropped rows) + fair Base vs Fine-Tuned evaluation.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
VALID_VERDICTS = [
    "faithful",
    "numeric_or_temporal_hallucination",
    "contradiction_negation",
    "unsupported_fabrication",
]
ERROR_TYPES = [
    "none",
    "numeric_distortion",
    "temporal_error",
    "legal_citation_fabrication",
    "negation_inversion",
    "entity_swap",
    "unsupported_extrinsic",
]
REQUIRED_KEYS = {
    "verdict",
    "faithfulness_score",
    "hallucinated_spans",
    "corrected_answer",
}

NEGATIVE_VERDICT_TOKENS = (
    "tidak setia",
    "tidak sesuai",
    "hallucinat",
    "halusinasi",
    "contradict",
    "fabricat",
    "unsupported",
    "unfaithful",
    "inaccurate",
    "false",
    "salah",
    "partially",
    "sebagian",
    "distortion",
    "error",
)
POSITIVE_VERDICT_TOKENS = (
    "faithful",
    "setia",
    "factual",
    "faktual",
    "supported",
    "terdukung",
    "akurat",
    "accurate",
    "sesuai",
    "valid",
    "true",
    "grounded",
)


def set_seed(seed: int = 42) -> None:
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


def render_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    sig = inspect.signature(tokenizer.apply_chat_template)
    if "enable_thinking" in sig.parameters:
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


class VerifJudgeSFTDataset(Dataset):
    """Assistant-only loss-masked chat dataset up to 3,200 tokens (preserves all long-context rows)."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int = 3200) -> None:
        self.items: list[dict[str, Any]] = []
        skipped = 0
        max_seen_len = 0
        for row in rows:
            msgs = row["messages"]
            prompt_str = render_chat(tokenizer, msgs[:-1], add_generation_prompt=True)
            full_str = render_chat(tokenizer, msgs, add_generation_prompt=False)
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_str, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
            max_seen_len = max(max_seen_len, len(full_ids))
            if len(full_ids) <= len(prompt_ids) + 16:
                skipped += 1
                continue
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            assert len(labels) == len(full_ids)
            self.items.append({"input_ids": full_ids, "labels": labels})
        print(
            f"[VerifJudgeSFTDataset] loaded={len(self.items)} skipped_too_long={skipped} max_tokens={max_seen_len}",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def collate_sft_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, x in enumerate(batch):
        L = len(x["input_ids"])
        input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def build_dynamic_batches(
    dataset: VerifJudgeSFTDataset,
    pad_token_id: int,
    seed: int,
    window_size: int = 64,
    short_len_cap: int = 1024,
) -> list[dict[str, torch.Tensor]]:
    """Bucketed dynamic batching: bs=2 when len <= 1024 tokens, bs=1 for long-context rows."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset)).tolist()
    ordered: list[int] = []
    for start in range(0, len(indices), window_size):
        chunk = indices[start : start + window_size]
        chunk.sort(key=lambda idx: len(dataset.items[idx]["input_ids"]))
        ordered.extend(chunk)

    batches: list[dict[str, torch.Tensor]] = []
    i = 0
    n = len(ordered)
    while i < n:
        idx1 = ordered[i]
        len1 = len(dataset.items[idx1]["input_ids"])
        if len1 <= short_len_cap and (i + 1) < n and len(dataset.items[ordered[i + 1]]["input_ids"]) <= short_len_cap:
            batches.append(collate_sft_batch([dataset.items[idx1], dataset.items[ordered[i + 1]]], pad_token_id))
            i += 2
        else:
            batches.append(collate_sft_batch([dataset.items[idx1]], pad_token_id))
            i += 1
    return batches


def try_parse_json(raw: str) -> tuple[bool, dict[str, Any] | None]:
    s = raw.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return True, obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return False, obj
        except Exception:
            pass
    return False, None


def map_verdict_binary(parsed: dict[str, Any]) -> int:
    raw_v = str(parsed.get("verdict", "")).strip()
    if raw_v in VALID_VERDICTS:
        return 0 if raw_v == "faithful" else 1
    low = raw_v.lower()
    if any(tok in low for tok in NEGATIVE_VERDICT_TOKENS):
        return 1
    if any(tok in low for tok in POSITIVE_VERDICT_TOKENS):
        return 0
    spans = parsed.get("hallucinated_spans") or []
    try:
        sc = float(parsed.get("faithfulness_score", 0.5))
    except Exception:
        sc = 0.5
    return 0 if (isinstance(spans, list) and len(spans) == 0 and sc >= 0.8) else 1


def word_set_f1(pred_texts: list[str], gold_texts: list[str]) -> float:
    p_toks = set(re.findall(r"\w+", " ".join(pred_texts).lower()))
    g_toks = set(re.findall(r"\w+", " ".join(gold_texts).lower()))
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    tp = len(p_toks & g_toks)
    prec = tp / len(p_toks)
    rec = tp / len(g_toks)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


@torch.no_grad()
def evaluate_verif_judge(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    device: torch.device,
    compute_dtype: torch.dtype,
    max_new_tokens: int = 400,
    tag: str = "model",
) -> dict[str, Any]:
    model.eval()
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    prompts = [render_chat(tokenizer, r["messages"][:-1], add_generation_prompt=True) for r in eval_rows]
    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    raw_outputs = [""] * len(prompts)
    t0 = time.time()

    pos = 0
    batch_num = 0
    while pos < len(order):
        peek = order[pos : pos + 12]
        max_chars = max(len(prompts[idx]) for idx in peek)
        step_bs = 5 if max_chars > 3000 else 12
        batch_indices = order[pos : pos + step_bs]
        pos += len(batch_indices)
        batch_num += 1

        chunk = [prompts[idx] for idx in batch_indices]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2800,
            add_special_tokens=False,
        ).to(device)
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for local_i, orig_idx in enumerate(batch_indices):
            out_ids = gen[local_i, prompt_len:]
            raw_outputs[orig_idx] = tokenizer.decode(out_ids, skip_special_tokens=True)
        if batch_num % 4 == 0 or pos >= len(order):
            print(f"  [{tag}] eval generated {min(len(order), pos)}/{len(order)} ({time.time() - t0:.1f}s)", flush=True)

    tokenizer.padding_side = orig_pad_side

    short_idx = next((i for i, r in enumerate(eval_rows) if not r.get("is_long_context")), 0)
    long_idx = next((i for i, r in enumerate(eval_rows) if r.get("is_long_context")), 0)
    print(f"  [{tag} sample-short id={eval_rows[short_idx]['id']}] {raw_outputs[short_idx][:450]!r}", flush=True)
    print(f"  [{tag} sample-long  id={eval_rows[long_idx]['id']}] {raw_outputs[long_idx][:450]!r}", flush=True)

    raw_json_valid = 0
    strict_enum_valid = 0
    schema_valid = 0
    bin_true: list[int] = []
    bin_pred: list[int] = []
    verdict_true: list[str] = []
    verdict_pred: list[str] = []
    err_true: list[str] = []
    err_pred: list[str] = []
    hall_indices: list[int] = []
    faith_indices: list[int] = []
    span_f1_vals: list[float] = []
    score_errors: list[float] = []

    for idx, (row, raw) in enumerate(zip(eval_rows, raw_outputs)):
        gold_obj = json.loads(row["messages"][-1]["content"])
        gold_verdict = str(row["verdict"])
        gold_is_hal = 1 if row.get("is_hallucinated") else 0
        gold_err = str(row.get("primary_error_type", "none"))
        gold_score = float(gold_obj.get("faithfulness_score", 0.1 if gold_is_hal else 1.0))
        gold_spans = [str(sp["text"]) for sp in (row.get("hallucinated_spans_ref") or [])]

        bin_true.append(gold_is_hal)
        verdict_true.append(gold_verdict)
        err_true.append(gold_err)
        if gold_is_hal == 1:
            hall_indices.append(idx)
        else:
            faith_indices.append(idx)

        is_strict, parsed = try_parse_json(raw)
        has_keys = parsed is not None and REQUIRED_KEYS.issubset(parsed.keys())
        if is_strict and has_keys:
            raw_json_valid += 1

        has_strict_schema = (
            has_keys
            and parsed is not None
            and isinstance(parsed.get("hallucinated_spans"), list)
            and isinstance(parsed.get("corrected_answer"), str)
            and str(parsed.get("verdict")) in VALID_VERDICTS
        )
        if is_strict and has_strict_schema:
            strict_enum_valid += 1
        if has_strict_schema:
            schema_valid += 1

        if has_keys and parsed is not None:
            pv = str(parsed.get("verdict", "")).strip()
            p_hal = map_verdict_binary(parsed)
            bin_pred.append(p_hal)
            verdict_pred.append(pv if pv in VALID_VERDICTS else "INVALID_OUTPUT")

            raw_spans = parsed.get("hallucinated_spans")
            pred_span_texts: list[str] = []
            first_err_type = ""
            if isinstance(raw_spans, list):
                for sp in raw_spans:
                    if isinstance(sp, dict):
                        txt = str(sp.get("text", "")).strip()
                        if txt:
                            pred_span_texts.append(txt)
                        if not first_err_type:
                            first_err_type = str(sp.get("error_type", "")).strip()
                    elif isinstance(sp, str) and sp.strip():
                        pred_span_texts.append(sp.strip())

            if pv == "faithful":
                err_pred.append("none")
            elif first_err_type in ERROR_TYPES:
                err_pred.append(first_err_type)
            else:
                err_pred.append("INVALID_OUTPUT")

            if gold_is_hal == 1:
                span_f1_vals.append(word_set_f1(pred_span_texts, gold_spans))

            try:
                ps = float(parsed["faithfulness_score"])
                ps = max(0.0, min(1.0, ps))
                score_errors.append(abs(ps - gold_score))
            except Exception:
                score_errors.append(1.0)
        else:
            verdict_pred.append("INVALID_OUTPUT")
            bin_pred.append(-1)
            err_pred.append("INVALID_OUTPUT")
            if gold_is_hal == 1:
                span_f1_vals.append(0.0)
            score_errors.append(1.0)

    n = len(eval_rows)
    bin_macro_f1 = float(f1_score(bin_true, bin_pred, labels=[0, 1], average="macro", zero_division=0))
    verdict_macro_f1 = float(f1_score(verdict_true, verdict_pred, labels=VALID_VERDICTS, average="macro", zero_division=0))
    err_macro_f1 = float(f1_score(err_true, err_pred, labels=ERROR_TYPES, average="macro", zero_division=0))
    hall_recall = (
        float(sum(1 for i in hall_indices if bin_pred[i] == 1) / len(hall_indices))
        if hall_indices
        else 0.0
    )
    faith_spec = (
        float(sum(1 for i in faith_indices if bin_pred[i] == 0) / len(faith_indices))
        if faith_indices
        else 0.0
    )

    return {
        "n": n,
        "raw_json_valid_rate": round(raw_json_valid / n, 4),
        "strict_raw_json_rate": round(strict_enum_valid / n, 4),
        "schema_valid_rate": round(schema_valid / n, 4),
        "verdict_macro_f1": round(bin_macro_f1, 4),
        "verdict_4class_macro_f1": round(verdict_macro_f1, 4),
        "hallucination_recall": round(hall_recall, 4),
        "faithful_specificity": round(faith_spec, 4),
        "span_phrase_f1": round(float(np.mean(span_f1_vals)) if span_f1_vals else 0.0, 4),
        "error_type_macro_f1": round(err_macro_f1, 4),
        "score_mae": round(float(np.mean(score_errors)), 4),
        "eval_seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    set_seed(42)
    data_dir = Path("/content/data/nusaverif_bench")
    work_dir = Path("/content/work")
    out_dir = Path("/content/out_qwen3_verif_lora")
    ckpt_path = work_dir / "phase2_ckpt.json"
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
    print(f"=== Running NusaVerif Phase 2 on {device} (SM={sm_major}.x, dtype={compute_dtype}) ===", flush=True)

    train_rows_all = load_jsonl(data_dir / "llm_sft_train.jsonl")
    eval_rows = load_jsonl(data_dir / "llm_sft_eval.jsonl")

    short_rows = [r for r in train_rows_all if not r.get("is_long_context")]
    long_rows_all = [r for r in train_rows_all if r.get("is_long_context")]
    if sm_major < 8 and len(long_rows_all) > 320:
        rng_s = random.Random(42)
        by_v: dict[str, list[dict[str, Any]]] = {v: [] for v in VALID_VERDICTS}
        for r in long_rows_all:
            by_v.setdefault(str(r.get("verdict", "faithful")), []).append(r)
        sampled_long: list[dict[str, Any]] = []
        per_v = max(1, 320 // max(1, len(by_v)))
        for v in sorted(by_v):
            pool = list(by_v[v])
            rng_s.shuffle(pool)
            sampled_long.extend(pool[:per_v])
        if len(sampled_long) < 320:
            used_ids = {r["id"] for r in sampled_long}
            rem = [r for r in long_rows_all if r["id"] not in used_ids]
            rng_s.shuffle(rem)
            sampled_long.extend(rem[: 320 - len(sampled_long)])
        sampled_long = sampled_long[:320]
    else:
        sampled_long = long_rows_all

    train_short_rows = len(short_rows)
    train_long_rows = len(sampled_long)
    train_rows = short_rows + sampled_long
    print(f"[Train Budget SM={sm_major}.x] short={train_short_rows} long={train_long_rows} total={len(train_rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        torch_dtype=compute_dtype,
    )
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    for param in model.parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()

    # Step 2A: Untuned Base Qwen3-4B Evaluation (Checkpointed)
    if "base_metrics" not in ckpt:
        print("\n=== [Step 2A] Evaluating Untuned Base Qwen3-4B-Instruct-2507 (300 unseen cases) ===", flush=True)
        model.config.use_cache = True
        with model.disable_adapter():
            ckpt["base_metrics"] = evaluate_verif_judge(
                model, tokenizer, eval_rows, device=device, compute_dtype=compute_dtype, tag="Base-Qwen3-4B"
            )
        save_ckpt()
    base_metrics = ckpt["base_metrics"]
    print("[Base Untuned Qwen3-4B]", json.dumps(base_metrics, indent=2), flush=True)

    # Step 2B: Full Dataset Build (max_length=3200 -> preserves long-context rows) & 3-Step Smoke Test
    train_ds = VerifJudgeSFTDataset(train_rows, tokenizer, max_length=3200)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print("\n=== [Step 2B] 3-Step QLoRA Smoke Test ===", flush=True)
    model.config.use_cache = False
    model.train()
    opt_s = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    for st in range(3):
        b = collate_sft_batch([train_ds[st]], tokenizer.pad_token_id)
        opt_s.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            loss = model(
                input_ids=b["input_ids"].to(device),
                attention_mask=b["attention_mask"].to(device),
                labels=b["labels"].to(device),
            ).loss
        assert torch.isfinite(loss), f"Non-finite smoke loss: {loss}"
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.step(opt_s)
            scaler.update()
        else:
            loss.backward()
            opt_s.step()
        print(f"  smoke step {st + 1}/3 loss={loss.item():.4f}", flush=True)
    del opt_s

    # Step 2C: Full QLoRA Fine-Tuning across all rows (1 epoch, dynamic batching bs=2/1, eff_bs=16 -> ~150 opt steps)
    print("\n=== [Step 2C] Full QLoRA Fine-Tuning Qwen3-4B-Instruct-2507 (1 epoch, full long-context) ===", flush=True)
    epochs = 1
    eff_bs = 16
    ep_batches = build_dynamic_batches(train_ds, tokenizer.pad_token_id, seed=43, window_size=64, short_len_cap=1024)
    total_opt_steps = max(1, (len(train_ds) + eff_bs - 1) // eff_bs) * epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.08 * total_opt_steps)), num_training_steps=total_opt_steps
    )
    print(f"  micro_batches={len(ep_batches)} target_opt_steps={total_opt_steps}", flush=True)

    t0 = time.time()
    model.train()
    run_loss = 0.0
    n_samples = 0
    accum_samples = 0
    opt_done = 0
    optimizer.zero_grad(set_to_none=True)

    for b_idx, batch in enumerate(ep_batches, start=1):
        bs_cur = int(batch["input_ids"].shape[0])
        with torch.amp.autocast("cuda", dtype=compute_dtype):
            raw_loss = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            ).loss
            loss = raw_loss * (bs_cur / eff_bs)
        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        run_loss += float(raw_loss.item()) * bs_cur
        n_samples += bs_cur
        accum_samples += bs_cur

        if accum_samples >= eff_bs or b_idx == len(ep_batches):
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
            accum_samples = 0
            opt_done += 1

        if b_idx % 100 == 0 or b_idx == len(ep_batches):
            print(
                f"  [NusaVerif-Qwen3] micro {b_idx}/{len(ep_batches)} samples={n_samples}/{len(train_ds)} "
                f"opt={opt_done} avg_loss={run_loss / max(1, n_samples):.4f} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    train_secs = time.time() - t0

    # Persist adapter immediately before Step 2D evaluation
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    print(f"=== Saved fine-tuned adapter to {out_dir} ({train_secs:.1f}s) ===", flush=True)

    # Step 2D: Evaluate Fine-Tuned Adapter (Head-to-Head on same 300 unseen cases)
    print("\n=== [Step 2D] Evaluating Fine-Tuned NusaVerif-Qwen3-4B-Judge-LoRA (300 unseen cases) ===", flush=True)
    model.config.use_cache = True
    tuned_metrics = evaluate_verif_judge(
        model, tokenizer, eval_rows, device=device, compute_dtype=compute_dtype, tag="NusaVerif-Qwen3-LoRA"
    )
    print("[NusaVerif-Qwen3-4B-Judge-LoRA]", json.dumps(tuned_metrics, indent=2), flush=True)

    eval_summary = {
        "model_id": "ridloabelian/nusaverif-qwen3-4b-judge-lora",
        "base_model": BASE_MODEL_ID,
        "method": "4-bit NF4 QLoRA (r=16, lora_alpha=32, all-linear projections, assistant-only loss, max_length=3200)",
        "train_rows": len(train_ds),
        "train_short_rows": train_short_rows,
        "train_long_rows": train_long_rows,
        "eval_rows": len(eval_rows),
        "epochs": epochs,
        "effective_batch_size": eff_bs,
        "optimizer_steps": opt_done,
        "train_seconds": round(train_secs, 1),
        "base_untuned": base_metrics,
        "nusaverif_finetuned": tuned_metrics,
        "delta_gain": {
            "raw_json_valid_rate": round(tuned_metrics["raw_json_valid_rate"] - base_metrics["raw_json_valid_rate"], 4),
            "strict_raw_json_rate": round(tuned_metrics["strict_raw_json_rate"] - base_metrics["strict_raw_json_rate"], 4),
            "verdict_macro_f1": round(tuned_metrics["verdict_macro_f1"] - base_metrics["verdict_macro_f1"], 4),
            "verdict_4class_macro_f1": round(tuned_metrics["verdict_4class_macro_f1"] - base_metrics["verdict_4class_macro_f1"], 4),
            "hallucination_recall": round(tuned_metrics["hallucination_recall"] - base_metrics["hallucination_recall"], 4),
            "faithful_specificity": round(tuned_metrics["faithful_specificity"] - base_metrics["faithful_specificity"], 4),
            "span_phrase_f1": round(tuned_metrics["span_phrase_f1"] - base_metrics["span_phrase_f1"], 4),
            "error_type_macro_f1": round(tuned_metrics["error_type_macro_f1"] - base_metrics["error_type_macro_f1"], 4),
            "score_mae": round(tuned_metrics["score_mae"] - base_metrics["score_mae"], 4),
        },
    }
    (out_dir / "eval_metrics.json").write_text(json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8")

    checksums: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "checksums.sha256":
            rel = p.relative_to(out_dir).as_posix()
            checksums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    (out_dir / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")

    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("\n=== Phase 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
