/* NusaVerif v1.0 — 100% Client-Side Browser 8K Token-Level RAG Hallucination Highlighter */
(function () {
  "use strict";

  const CACHE_NAME = "nusaverif-onnx-v1";
  const MODEL_REPO_BASE = "https://huggingface.co/ridloabelian/nusaverif-mmbert-onnx/resolve/main/";
  const SPECS = {
    config: {
      file: "verif_config.json",
      sha256: "79fa7a2236289048b3ec83a5e8fe372fedd8e12c1e3b5612434615004b94873a",
      label: "Verif Config",
    },
    tokenizer: {
      file: "tokenizer.json",
      sha256: "2f6c25b9da6381f2be0f596708366a2c2d5f85210032f69cbf3a921c48648c7c",
      label: "Tokenizer BPE (34.4 MB)",
    },
    model: {
      file: "onnx/nusaverif-mmbert-v1-int8.onnx",
      sha256: "6e10df71d1981154c8c681235535e9d547b067b392bc327c96c3f5137cadeb3f",
      label: "NusaVerif-mmBERT QUInt8 ONNX (255.71 MB)",
    },
  };

  class PairMetaspaceBPE {
    constructor(tokJson, verifCfg) {
      this.vocab = tokJson.model.vocab || {};
      this.unkId = Number(verifCfg.unk_token_id ?? this.vocab["<unk>"] ?? 3);
      this.bosId = Number(verifCfg.bos_token_id ?? this.vocab["<bos>"] ?? 2);
      this.eosId = Number(verifCfg.eos_token_id ?? this.vocab["<eos>"] ?? 1);
      this.ranks = new Map();
      const merges = tokJson.model.merges || [];
      for (let i = 0; i < merges.length; i++) {
        const pair = merges[i];
        if (Array.isArray(pair) && pair.length === 2) {
          this.ranks.set(`${pair[0]}\u0000${pair[1]}`, i);
        } else if (typeof pair === "string") {
          const sp = pair.indexOf(" ");
          if (sp > 0) {
            this.ranks.set(`${pair.slice(0, sp)}\u0000${pair.slice(sp + 1)}`, i);
          }
        }
      }
      this.cache = new Map();
    }

    _bpe(piece) {
      const hit = this.cache.get(piece);
      if (hit) return hit;
      let word = Array.from(piece);
      while (word.length > 1) {
        let bestRank = Infinity;
        let bestPair = null;
        for (let i = 0; i < word.length - 1; i++) {
          const key = `${word[i]}\u0000${word[i + 1]}`;
          const r = this.ranks.get(key);
          if (r !== undefined && r < bestRank) {
            bestRank = r;
            bestPair = [word[i], word[i + 1]];
          }
        }
        if (!bestPair) break;
        const [first, second] = bestPair;
        const merged = [];
        let i = 0;
        while (i < word.length) {
          if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
            merged.push(first + second);
            i += 2;
          } else {
            merged.push(word[i]);
            i += 1;
          }
        }
        word = merged;
      }
      if (this.cache.size < 25000) this.cache.set(piece, word);
      return word;
    }

    encodeWithOffsets(text) {
      const ids = [];
      const offsets = [];
      if (!text) return { ids, offsets };

      const re = / [^ ]*|[^ ]+/g;
      let idx = 0;
      let m;
      while ((m = re.exec(text)) !== null) {
        const mStart = m.index;
        const rawChunk = m[0];
        let meta;
        let virtualPrefix = 0;
        if (idx === 0 && !rawChunk.startsWith(" ")) {
          meta = "▁" + rawChunk;
          virtualPrefix = 1;
        } else {
          meta = rawChunk.replace(/ /g, "▁");
        }
        idx += 1;

        let cursor = 0;
        const pieces = this._bpe(meta);
        for (const piece of pieces) {
          const next = cursor + piece.length;
          const cs = mStart + Math.max(0, cursor - virtualPrefix);
          const ce = mStart + Math.max(0, next - virtualPrefix);
          cursor = next;
          if (this.vocab[piece] !== undefined) {
            ids.push(this.vocab[piece]);
            offsets.push([cs, ce]);
          } else {
            let localPos = cs;
            for (const ch of piece) {
              const cStart = Math.min(ce, localPos);
              const cEnd = Math.min(ce, cStart + ch.length);
              localPos += ch.length;
              const bytes = new TextEncoder().encode(ch);
              for (const b of bytes) {
                const hex = `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`;
                ids.push(this.vocab[hex] ?? this.unkId);
                offsets.push([cStart, cEnd]);
              }
            }
          }
        }
      }
      return { ids, offsets };
    }

    encodePair(context, question, answer, maxLength = 2048) {
      const q = (question || "").trim();
      const segA = q ? `Konteks:\n${context}\n\nPertanyaan:\n${q}` : `Konteks:\n${context}`;
      const encA = this.encodeWithOffsets(segA);
      const encB = this.encodeWithOffsets(answer);

      const budgetB = Math.min(encB.ids.length, Math.floor(maxLength / 2));
      const idsB = encB.ids.slice(0, budgetB);
      const offB = encB.offsets.slice(0, budgetB);

      const budgetA = Math.max(0, maxLength - 3 - idsB.length);
      const idsA = encA.ids.slice(0, budgetA);

      const inputIds = [this.bosId, ...idsA, this.eosId, ...idsB, this.eosId];
      const bStartIdx = 2 + idsA.length;
      const bIndices = idsB.map((_, i) => bStartIdx + i);
      return { inputIds, bIndices, bOffsets: offB };
    }
  }

  let session = null;
  let tokenizer = null;
  let verifConfig = { recommended_threshold: 0.4, max_length: 2048, hallucinated_label_id: 1 };
  let presets = [];
  let lastRun = null;

  const $ = (id) => document.getElementById(id);

  function setStatus(text, state = "loading") {
    $("status-text").textContent = text;
    const dot = $("status-dot");
    dot.className = "dot" + (state === "ready" ? " ready" : state === "error" ? " error" : "");
  }

  async function sha256Hex(buffer) {
    const hash = await crypto.subtle.digest("SHA-256", buffer);
    return Array.from(new Uint8Array(hash))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  }

  async function fetchVerifiedAsset(spec) {
    const url = MODEL_REPO_BASE + spec.file;
    let cache = null;
    try {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        const got = await sha256Hex(buf);
        if (got === spec.sha256) return buf;
        await cache.delete(url);
      }
    } catch (_) {}

    setStatus(`Mengunduh ${spec.label} dari Hugging Face CDN & memverifikasi SHA-256...`);
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} untuk ${spec.file}`);
    const buf = await resp.arrayBuffer();
    const got = await sha256Hex(buf);
    if (got !== spec.sha256) {
      throw new Error(`SHA-256 mismatch pada ${spec.file}: ${got.slice(0, 12)} != ${spec.sha256.slice(0, 12)}`);
    }
    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0)));
      } catch (_) {}
    }
    return buf;
  }

  function mergeSpans(tokenScores, answer, threshold) {
    const rawHits = tokenScores.filter((t) => t.prob >= threshold);
    const merged = [];
    for (const t of rawHits) {
      if (!merged.length) {
        merged.push({ start: t.start, end: t.end, peak: t.prob, probs: [t.prob] });
        continue;
      }
      const prev = merged[merged.length - 1];
      const gap = answer.slice(prev.end, t.start);
      if (t.start <= prev.end || /^[\s,.:;-]{0,2}$/.test(gap)) {
        prev.end = Math.max(prev.end, t.end);
        prev.peak = Math.max(prev.peak, t.prob);
        prev.probs.push(t.prob);
      } else {
        merged.push({ start: t.start, end: t.end, peak: t.prob, probs: [t.prob] });
      }
    }

    const finalSpans = [];
    for (const sp of merged) {
      const slice = answer.slice(sp.start, sp.end);
      const lead = slice.length - slice.trimStart().length;
      const trail = slice.length - slice.trimEnd().length;
      const sTrim = sp.start + lead;
      const eTrim = sp.end - trail;
      if (eTrim <= sTrim) continue;
      const meanProb = sp.probs.reduce((a, b) => a + b, 0) / sp.probs.length;
      finalSpans.push({
        start: sTrim,
        end: eTrim,
        text: answer.slice(sTrim, eTrim),
        confidence: Number(meanProb.toFixed(4)),
        peak_prob: Number(sp.peak.toFixed(4)),
      });
    }
    return finalSpans;
  }

  function renderResults() {
    if (!lastRun) return;
    const threshold = parseFloat($("threshold-slider").value);
    $("threshold-val").textContent = threshold.toFixed(2);

    const { answer, tokenScores, maxProb, tokenCount, elapsedMs } = lastRun;
    const spans = mergeSpans(tokenScores, answer, threshold);
    const isHal = spans.length > 0 || maxProb >= threshold;
    const faithScore = Number(Math.max(0, 1 - maxProb).toFixed(4));

    const banner = $("verdict-banner");
    banner.className = "verdict-banner " + (isHal ? "hallucinated" : "faithful");
    $("verdict-title").textContent = isHal
      ? `TERDETEKSI HALUSINASI (${spans.length} span)`
      : "SETIA / TERDUKUNG KONTEKS (FAITHFUL)";
    $("verdict-meta").textContent = `Faithfulness: ${faithScore.toFixed(3)} · Peak P(hal): ${maxProb.toFixed(3)} · ${tokenCount} token · ${elapsedMs} ms (WASM)`;

    // Inline Red/Green Span Highlighting
    const box = $("highlight-box");
    box.innerHTML = "";
    const charFlag = new Uint8Array(answer.length);
    for (const sp of spans) {
      for (let i = sp.start; i < sp.end; i++) charFlag[i] = 1;
    }

    if (answer.length === 0) {
      box.textContent = "(Jawaban kosong)";
    } else {
      let curFlag = charFlag[0];
      let runStart = 0;
      for (let i = 1; i <= answer.length; i++) {
        if (i === answer.length || charFlag[i] !== curFlag) {
          const seg = answer.slice(runStart, i);
          const spanEl = document.createElement("span");
          spanEl.className = curFlag === 1 ? "span-hal" : "span-ok";
          spanEl.textContent = seg;
          box.appendChild(spanEl);
          runStart = i;
          curFlag = i < answer.length ? charFlag[i] : 0;
        }
      }
    }

    // Span Details Table
    const tbody = $("span-tbody");
    tbody.innerHTML = "";
    if (!spans.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.textContent = "Tidak ada token yang melewati ambang probabilitas halusinasi.";
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      spans.forEach((sp, i) => {
        const tr = document.createElement("tr");
        [
          String(i + 1),
          `[${sp.start}, ${sp.end}]`,
          sp.text,
          `${(sp.confidence * 100).toFixed(1)}% (peak ${(sp.peak_prob * 100).toFixed(1)}%)`,
        ].forEach((val) => {
          const td = document.createElement("td");
          td.textContent = val;
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    }

    // Structured Audit JSON Box
    const auditObj = {
      verdict: isHal ? "HALLUCINATED" : "FAITHFUL",
      faithfulness_score: faithScore,
      threshold,
      max_hallucination_prob: Number(maxProb.toFixed(4)),
      hallucinated_spans: spans,
      sha256_verified_onnx: SPECS.model.sha256,
    };
    $("audit-json").textContent = JSON.stringify(auditObj, null, 2);
  }

  async function runVerification() {
    if (!session || !tokenizer) return;
    const btn = $("verify-btn");
    btn.disabled = true;
    btn.textContent = "Memverifikasi di Browser...";
    try {
      const context = $("input-context").value.trim();
      const question = $("input-question").value.trim();
      const answer = $("input-answer").value;
      const maxLen = Number(verifConfig.max_length ?? 2048);
      const halIdx = Number(verifConfig.hallucinated_label_id ?? 1);

      const t0 = performance.now();
      const enc = tokenizer.encodePair(context, question, answer, maxLen);
      const n = enc.inputIds.length;
      const ids = new BigInt64Array(n);
      const mask = new BigInt64Array(n);
      for (let i = 0; i < n; i++) {
        ids[i] = BigInt(enc.inputIds[i]);
        mask[i] = 1n;
      }
      const out = await session.run({
        input_ids: new ort.Tensor("int64", ids, [1, n]),
        attention_mask: new ort.Tensor("int64", mask, [1, n]),
      });
      const logitsData = out.logits.data;
      const numLabels = out.logits.dims[2] || 2;
      const tokenScores = [];
      let maxProb = 0;

      for (let j = 0; j < enc.bIndices.length; j++) {
        const tokIdx = enc.bIndices[j];
        const [cs, ce] = enc.bOffsets[j];
        if (ce <= cs) continue;
        const base = tokIdx * numLabels;
        let maxL = -Infinity;
        for (let c = 0; c < numLabels; c++) maxL = Math.max(maxL, logitsData[base + c]);
        let sumExp = 0;
        const exps = new Array(numLabels);
        for (let c = 0; c < numLabels; c++) {
          exps[c] = Math.exp(logitsData[base + c] - maxL);
          sumExp += exps[c];
        }
        const prob = exps[halIdx] / Math.max(sumExp, 1e-12);
        maxProb = Math.max(maxProb, prob);
        tokenScores.push({ start: cs, end: ce, prob });
      }

      const elapsedMs = Math.round(performance.now() - t0);
      lastRun = { answer, tokenScores, maxProb, tokenCount: n, elapsedMs };
      renderResults();
    } catch (err) {
      console.error(err);
      setStatus(`Error inferensi: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Verifikasi Halusinasi (WASM)";
    }
  }

  function applyPreset(p, btnEl) {
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    if (btnEl) btnEl.classList.add("active");
    $("input-question").value = p.question || "";
    $("input-context").value = p.context || "";
    $("input-answer").value = p.answer || "";
    if (session) runVerification();
  }

  async function initPresets() {
    try {
      const resp = await fetch("./demo_presets.json");
      presets = await resp.json();
      const strip = $("preset-strip");
      strip.innerHTML = "";
      presets.forEach((p, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "preset-btn" + (idx === 0 ? " active" : "");
        btn.textContent = p.label || p.id;
        btn.addEventListener("click", () => applyPreset(p, btn));
        strip.appendChild(btn);
      });
      if (presets.length) applyPreset(presets[0], strip.firstElementChild);
    } catch (err) {
      console.warn("Gagal memuat demo_presets.json:", err);
    }
  }

  async function initRuntime() {
    try {
      const [cfgBuf, tokBuf, modelBuf] = await Promise.all([
        fetchVerifiedAsset(SPECS.config),
        fetchVerifiedAsset(SPECS.tokenizer),
        fetchVerifiedAsset(SPECS.model),
      ]);

      verifConfig = JSON.parse(new TextDecoder().decode(cfgBuf));
      const tokJson = JSON.parse(new TextDecoder().decode(tokBuf));
      tokenizer = new PairMetaspaceBPE(tokJson, verifConfig);

      $("threshold-slider").value = String(verifConfig.recommended_threshold ?? 0.4);
      $("threshold-val").textContent = parseFloat($("threshold-slider").value).toFixed(2);

      setStatus("Mengompilasi sesi ONNX Runtime Web WASM...");
      ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
      session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });

      setStatus(
        `Siap · SHA-256 terverifikasi (${SPECS.model.sha256.slice(0, 12)}…) · 100% Lokal di Browser`,
        "ready"
      );
      $("verify-btn").disabled = false;
      runVerification();
    } catch (err) {
      console.error(err);
      setStatus(`Gagal memuat model WASM: ${err.message}`, "error");
    }
  }

  window.addEventListener("DOMContentLoaded", async () => {
    $("verify-btn").addEventListener("click", runVerification);
    $("threshold-slider").addEventListener("input", renderResults);
    await initPresets();
    await initRuntime();
  });
})();
