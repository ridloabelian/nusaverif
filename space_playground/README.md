---
title: NusaVerif v1.0 — Indonesian RAG Hallucination Highlighter
emoji: "\U0001F50E"
colorFrom: red
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
---

# NusaVerif v1.0 Playground (`ridloabelian/nusaverif-playground`)

100% client-side ONNX Runtime Web (WASM) token-level RAG hallucination detector powered by [`ridloabelian/nusaverif-mmbert-onnx`](https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx) (`NusaVerif-mmBERT v1.0`, `C5` Selective `QUInt8` ONNX).

- Verifies model SHA-256 digest in browser via Web Crypto API before creating the WASM session
- Highlights fabricated numbers, fake legal citations, entity swaps, and negation inversions inline in red (`.span-hal`) vs grounded tokens in green (`.span-ok`)
- Interactive confidence threshold slider + structured audit JSON preview matching [`ridloabelian/nusaverif-qwen3-4b-judge-lora`](https://huggingface.co/ridloabelian/nusaverif-qwen3-4b-judge-lora)
