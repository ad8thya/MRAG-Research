# Diagnosing Cross-Lingual Evidence Retrieval and Utilization in Multilingual RAG

A controlled, three-stage empirical study isolating **retrieval-stage language bias** from **generation-stage cross-lingual synthesis** in Retrieval-Augmented Generation (RAG) using [`AmazonScience/XRAG`](https://huggingface.co/datasets/AmazonScience/XRAG).

## Key Findings (TL;DR)

1. **Upstream retrieval—not cross-lingual generation—is the primary bottleneck.** Given oracle evidence, `Qwen2.5-7B-Instruct` synthesizes across languages effectively and maintains **95%–100%** output-language adherence.
2. **Same-language pull & split-evidence collapse:** On queries requiring synthesis across two documents (`crossdoc_type = 2`), `BM25` and `multilingual-e5-base` get trapped in the query language (`SameLang@5` = `0.95–1.00`). While `BAAI/bge-m3` substantially improves recall (`zh` `R@10`: `0.26 → 0.61`), it still fails to retrieve *both* required documents in Top-10 for **71% (`de`) to 76% (`zh`)** of split-evidence queries.
3. **Stronger retrieval does not automatically translate to end-to-end gains on non-Latin scripts:** End-to-end on Chinese split-evidence queries, `BGE-M3` (`0.4683` F1) barely outperforms `BM25` (`0.4611` F1) and remains **-0.1728 F1** below the oracle upper bound (paired Wilcoxon test: $p = 0.0004$, $n=19$).
4. **Distractor sensitivity is language-asymmetric:** Adding 6 topical distractors to oracle evidence barely affects German (`-0.0091` F1) but causes a sharp drop in Chinese (`-0.0965` F1).

---

## Experimental Setup

* **Dataset:** `AmazonScience/XRAG` (`xrag.dev.jsonl` only; test split untouched).
* **Languages:** English (`en`), German (`de`, shared Latin script), and Chinese (`zh`, non-Latin script).
* **Pooled Retrieval Corpus:** `5,524` deduplicated news articles (`en`: 4,650, `de`: 517, `zh`: 236, other: 121), tagged with `langid`.
* **Controlled Decomposition:**
  * **Stage A (Retrieval Only):** 304 queries (`204` `multi_retrieval` + `100` `mono_retrieval`) comparing `BM25` (`jieba` + regex), `intfloat/multilingual-e5-base` (512 tokens), and `BAAI/bge-m3` (1,024 tokens).
  * **Stage B (Oracle Generation Only):** 40 stratified `multi_retrieval` examples (`20 de`, `20 zh`; 15 `crossdoc_type = 2` + 5 control per language) fed directly to 4-bit NF4 `Qwen/Qwen2.5-7B-Instruct` (greedy decoding) under a 2×2 matrix: `{oracle_only, oracle_plus_distractors} × {en, native}`.
  * **Stage C (End-to-End RAG):** Same 40 examples (`native_query → native_answer`), feeding Top-5 retrieved documents (`350 tokens/doc`) from each Stage A retriever into the fixed generator.

---

## Results

### Stage A: Retrieval-Only (`native_query`)

| Retriever | `mono` `de` `R@10` | `mono` `zh` `R@10` | `multi` `de` `R@10` | `multi` `zh` `R@10` | `multi` `zh` `SameLang@5` | `multi` `de` `SplitBoth@10` | `multi` `zh` `SplitBoth@10` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BM25 (full text)** | 0.1000 | 0.0200 | 0.3293 | 0.2625 | 1.0000 | 0.0000 | 0.0000 |
| **multilingual-e5-base (512)** | 0.2900 | 0.0100 | 0.4299 | 0.4500 | 1.0000 | 0.1613 | 0.0000 |
| **BAAI/bge-m3 (1024)** | **0.4200** | **0.4000** | **0.4848** | **0.6125** | **0.5500** | **0.2903** | **0.2353** |

*Note: Even with `BGE-M3`, querying in English (`en_query`) on `multi_retrieval` retains strong English dominance (`SameLang@5` = `0.7902` for `de`, `0.8650` for `zh`), under-retrieving non-English gold evidence.*

### Stage B: Oracle Generation & Distractor Interference (`Qwen2.5-7B-Instruct`)

| Language | Context | `en` F1 | `native` F1 | `native` Lang Match |
|---|---|---:|---:|---:|
| **German (`de`)** | `oracle_only` | 0.4409 | 0.4545 | 1.00 |
| **German (`de`)** | `oracle_plus_distractors` | 0.4393 | 0.4454 | 0.95 |
| **Chinese (`zh`)** | `oracle_only` | 0.5208 | **0.5992** | 1.00 |
| **Chinese (`zh`)** | `oracle_plus_distractors` | 0.5088 | 0.5027 | 1.00 |

### Stage C: End-to-End RAG vs. Oracle Upper Bound (`native_query → native_answer`)

| System | `de` F1 (All) | `de` F1 (Split Only) | `zh` F1 (All) | `zh` F1 (Split Only) | `zh` Lang Match |
|---|---:|---:|---:|---:|---:|
| **BM25 + Qwen2.5-7B** | 0.3645 | 0.3608 | 0.4241 | 0.4611 | 1.00 |
| **E5-base + Qwen2.5-7B** | 0.3834 | 0.3873 | 0.4239 | 0.4725 | 1.00 |
| **BGE-M3 + Qwen2.5-7B** | 0.3973 | 0.3915 | 0.4426 | 0.4683 | 1.00 |
| **Oracle Only (Upper Bound)** | **0.4545** | **0.4634** | **0.5992** | **0.6547** | **1.00** |

**Paired Wilcoxon Signed-Rank Test (`Oracle Only` vs. `BGE-M3`):**
* **German (`de`, $n=20$):** mean gap `+0.0572`, $p = 0.0696$ (not significant at $\alpha = 0.05$).
* **Chinese (`zh`, $n=19$):** mean gap `+0.1728`, **$p = 0.0004$** (highly significant).

---

## Qualitative Error Audit (Top 6 `Oracle >> BGE-M3` Failures)

Manual inspection of the 6 largest F1 gaps separated **true retrieval failures** from **surface-metric artifacts**:

1. **Split-Evidence Collapse & Topical Contamination (IDs `273`, `247`, `259`, `311` — all `zh`, `crossdoc = 2`):**
   * *ID 259:* Asked for 2040/2050 energy targets for Colorado and Singapore. `BGE-M3` missed Colorado entirely and retrieved a topically adjacent Singapore *clean-vehicles* article instead of the 2050 *net-zero* target.
   * *IDs 273 & 247:* Asked about Victor Ambros/Gary Ruvkun's award (273) and Berlin vs. Guangzhou Ukraine conferences (247). `BGE-M3` retrieved Luka Modrić's 2018 Ballon d'Or and a Switzerland peace summit, forcing abstention.
2. **Verbosity Penalty / Metric Artifact (IDs `30` `de`, `38` `zh`):**
   * Both `BGE-M3` predictions were factually correct (and included accurate supporting dates/entity names), but Token F1 penalized them by `-0.47` and `-0.23` solely for being longer than the concise reference.

---

## Limitations & Planned Extensions

* **Pilot scale:** Stage B/C evaluated $n=40$ examples; scaling to the full `multi_retrieval` dev set (and adding Arabic `ar` and Spanish `es`) is the immediate next step.
* **Context truncation alignment:** In Stage B, `de` used 1,500-character truncation while `zh` and all of Stage C used 350-token truncation; a unified 350-token re-run of `de` Stage B is planned for final camera-ready tables.
* **Evaluation metrics:** Because Token F1 penalizes factually correct verbose answers, future runs will pair Token F1 with LLM-as-judge factual entailment and human verification.

---

## Reproducibility

* **Hardware:** Google Colab Tesla T4 (14.56 GB VRAM), PyTorch `2.14.1+cu130`, Python `3.13.16`.
* **Seed:** `42` across Python, NumPy, and PyTorch; deterministic greedy decoding (`do_sample=False`).
* **Saved Artifacts:** All per-example retrieval rankings (`stageA_*.jsonl`), oracle generations (`stageB_oracle_gen.jsonl`), and end-to-end outputs (`stageC_e2e_rag.jsonl`) are logged for auditability.
