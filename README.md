# NusaVerif v1.0 — Indonesian Frontier 8K RAG Hallucination Span & Claim Groundedness Verifier

**Project #3 of the NusaStack Trilogy** (`TamengNusa` -> `NusaRAG` -> `NusaVerif`) — an open-source two-stage factual verification stack purpose-built for Indonesian public-service & citizen-facing Retrieval-Augmented Generation (RAG) pipelines.

- **Clean-Room Benchmark Dataset (`Apache-2.0`):** [`ridloabelian/nusaverif-bench`](https://huggingface.co/datasets/ridloabelian/nusaverif-bench) (`6,500` span-annotated rows + `2,700` SFT chat audit rows across `96` disjoint topic clusters; zero real PII, matched answer-length parity `delta <= 0.0516`)
- **Stage 1 — Fast 8K Token Span Detector (`MIT`):** [`ridloabelian/nusaverif-mmbert-onnx`](https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx) (`jhu-clsp/mmBERT-small` -> FP16 + `C5` Selective `QUInt8` ONNX, `255.71 MB`, `0.0000` token flip rate, pure-Python CPU inference without PyTorch)
- **Stage 2 — Claim Groundedness & Rewrite Judge (`Apache-2.0`):** [`ridloabelian/nusaverif-qwen3-4b-judge-lora`](https://huggingface.co/ridloabelian/nusaverif-qwen3-4b-judge-lora) (`Qwen/Qwen3-4B-Instruct-2507` 4-bit NF4 QLoRA `r=16, alpha=32`, full `<=3,052`-token long-context SFT)
- **Zero-Install Browser Playground (`Apache-2.0`):** [`ridloabelian/nusaverif-playground`](https://huggingface.co/spaces/ridloabelian/nusaverif-playground) (100% client-side ONNX Runtime Web WASM with Web Crypto SHA-256 verification and live red/green inline span highlighting)
- **Source Code & Release Assets:** [`github.com/ridloabelian/nusaverif`](https://github.com/ridloabelian/nusaverif)
- **Unified Ecosystem SDK & Starter Kit:** [`github.com/ridloabelian/nusastack`](https://github.com/ridloabelian/nusastack) · [`github.com/ridloabelian/nusastack-starter-kit`](https://github.com/ridloabelian/nusastack-starter-kit)

---

## Architecture

```text
  [Konteks Rujukan (up to 8K)] + [Pertanyaan Warga] + [Jawaban Diduga]
                                   │
          ┌────────────────────────┴────────────────────────┐
          ▼                                                 ▼
  Stage 1: NusaVerif-mmBERT v1.0                    Stage 2: NusaVerif-Qwen3-4B-Judge-LoRA
  (ModernBERT TokenClassifier + QUInt8 ONNX)        (Qwen3-4B-Instruct-2507 4-bit QLoRA)
  - 0.0000 F1 drop vs FP16 PyTorch                  - Verdict (4-class taxonomy)
  - Exact char offsets [start, end]                 - Faithfulness score (MAE 0.0160)
  - Char-Span F1: 0.9611–0.9824                     - Typed spans + grounded corrected_answer
```

---

## Stage-1 Benchmark Summary (`NusaVerif-mmBERT`)

| Model | `test_span_numeric_legal` (`n=400`) Macro-F1 / **Span-F1** | `test_span_negation_unsupported` (`n=400`) Macro-F1 / **Span-F1** | `test_long_context_hallucination` (`n=300`, >=750w) Macro-F1 / **Span-F1** | `Kicaulah/rag-faithfulness` (`n=93`) Macro-F1 / AUC | `mteb/indonli` (`n=2,040`) Macro-F1 / AUC |
|---|---:|---:|---:|---:|---:|
| **Untuned `jhu-clsp/mmBERT-small`** | `0.3333` / `0.1463` | `0.3333` / `0.1695` | `0.3333` / `0.1616` | `0.5360` / `0.4233` | `0.3525` / `0.5099` |
| **`mDeBERTa-v3-base-mnli-xnli`** (512 cap) | `0.7251` / `—` | `0.7520` / `—` | `0.3407` / `—` | `0.6171` / `0.7604` | **`0.7966`** / **`0.8742`** |
| **`KRLabsOrg/lettucedect-v2-mmbert-base`** | `0.8519` / `0.7967` | `0.7659` / `0.5998` | `0.8897` / `0.7197` | `0.5828` / `0.8233` | `0.6855` / `0.7411` |
| **NusaVerif-mmBERT v1.0 (PyTorch FP16)** | **`0.9775`** / **`0.9761`** | **`0.9675`** / **`0.9611`** | **`0.9800`** / **`0.9824`** | **`0.6702`** / `0.8196` | `0.5325` / `0.5480` |
| **NusaVerif-mmBERT v1.0 (`C5` `QUInt8` ONNX)** | **`0.9775`** / **`0.9761`** | **`0.9675`** / **`0.9611`** | **`0.9800`** / **`0.9824`** | **`0.6702`** / `0.8189` | `0.5319` / `0.5477` |

- Calibrated threshold: `0.40` (`val_score = 0.9657` on 600 unseen validation rows).
- FP32 ONNX vs PyTorch parity: `max_prob_abs_diff = 4.77e-06`, padding invariance `0.00`.
- Selective `QUInt8` winning recipe `C5_gather_only_int8` (`255.71 MB`, `token_flip_rate = 0.00000`, `prob_cosine_sim = 0.999998`, 512-tok CPU latency `543.99 ms`).

---

## Stage-2 Judge Summary (`NusaVerif-Qwen3-4B-Judge-LoRA`, `n=300` Unseen Test Cases)

| Metric | Untuned `Qwen3-4B-Instruct-2507` | **NusaVerif-Qwen3-4B-Judge-LoRA** | Delta |
|---|---:|---:|---:|
| Raw JSON Validity (`raw_json_valid_rate`) | `1.0000` | `0.9967` | `-0.0033` |
| **Strict Taxonomy + Typed Schema** | `0.0000` | **`0.9967`** | **`+0.9967`** |
| **Binary Verdict Macro-F1** | `0.9095` | **`0.9950`** | **`+0.0855`** |
| **4-Class Verdict Macro-F1** | `0.0000` | **`0.9498`** | **`+0.9498`** |
| **Hallucination Recall** | `0.8503` | **`1.0000`** | **`+0.1497`** |
| **Faithful Specificity** | `0.9673` | **`0.9869`** | **`+0.0196`** |
| **Hallucinated Phrase Token-F1** | `0.7870` | **`0.9819`** | **`+0.1949`** |
| **6-Type Error Attribution Macro-F1** | `0.0000` | **`0.9452`** | **`+0.9452`** |
| **Faithfulness Score MAE** | `0.1348` | **`0.0160`** | **`-0.1188` (8.4x)** |

---

## Repository Structure & Reproducibility

- `src/nusaverif/` — Disjoint 96-cluster clean-room counterfactual Indonesian RAG generator & PII/overlap auditor
- `scripts/build_dataset.py` — Generates `nusaverif-bench` splits + chat SFT datasets + 10 playground presets
- `colab_jobs/phase1_mmbert_verif.py` — Stage-1 training, 5-suite baseline comparison, threshold calibration, & `C1`–`C5` ONNX search
- `colab_jobs/phase2_qwen3_4b_judge.py` — Stage-2 4-bit NF4 QLoRA training (`max_length=3200`) & 300-case head-to-head judge evaluation
- `space_playground/` — Client-side ONNX Runtime Web WASM red/green span highlighter (`ridloabelian/nusaverif-playground`)
- `logs/nusaverif_training.ipynb` — Full reproducible experiment record (`Apache-2.0` codebase)

## Local Packaging & Unit Tests

```bash
pip install -e ".[dev]"
python -m compileall -q src scripts tests
pytest -v
```
