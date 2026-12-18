# SK-FLASH-V1

Unified reasoning SFT mixture. **Creator / curator:** Dimas Putra Amansyah (Indonesia) - developed September 2026.

SK-FLASH-V1 is a curated, deduplicated and format-normalized mixture of seven public reasoning
datasets (math, code and general reasoning), rebuilt so that **every sample follows one canonical format**:

```
response = "<think>\n<chain-of-thought>\n</think>\n\n<final answer>"
```

## Dataset summary

- **Total samples:** 255,709
- **Format:** `227,687` samples with explicit `<think>` block, `28,022` direct-answer samples (dialogue / instructional walkthroughs)
- **Storage:** 72 Parquet shards (zstd), ~968.1 MB total, every shard < 100 MB
- **Schema:** `id, source, domain, system, prompt, response, category, source_detail`
- **QA:** exact-duplicate free (global hash dedup), unique ids, no empty responses

## Composition

| Task | Rows | Upstream config |
|---|---|---|
| ifm-math-dialogue | 20,000 | math-dialogue |
| ifm-math-rewrite | 8,000 | math-rewrite |
| ifm-math-qwen | 12,000 | math-thinking-qwen |
| ifm-math-socratic | 5,000 | socratic-math-dialogue |
| r1-sft-v0 | 30,000 | v0 |
| magpie-v2 | 45,000 | default |
| numina-a | 15,089 | default |
| numina-b | 15,149 | default |
| dolphin-deepseek | 18,000 | reasoning-deepseek |
| dolphin-flash | 17,000 | reasoning-flash |
| ifm-code-v1 | 7,822 | code-thinking-v1 |
| ifm-code-v0 | 8,419 | code-thinking-v0 |
| ifm-code-hard | 5,082 | code-thinking-hard |
| ifm-code-io | 224 | codeio |
| ifm-code-nothink | 5,000 | code-no-thinking |
| opencode-a | 30,000 | split_0 |
| opencode-b | 13,924 | split_0+split_1 |

Domains: **math** 105,238 - **reasoning (general)** 80,000 - **code** 70,471

## Processing pipeline

1. **Balanced sampling** - uniform reservoir sampling per source/config with per-source row budgets, so no skill/domain gets drowned out.
2. **Think-tag normalization** - every source converted to one `<think>...</think>` format:
   - `R1-Distill-SFT`, `Magpie-Reasoning-V2`, `OpenCodeReasoning`: existing `<think>` tags extracted and re-canonicalized.
   - `NuminaMath-QwQ-CoT-5M`: raw QwQ CoT wrapped in `<think>`; only rows with `correct == true` kept; final answer rendered from `ground_truth`.
   - `dolphin-r1`: separate `reasoning` / `answer` columns wrapped into `<think>` format.
   - `IFM/*`: free-text transcripts split heuristically (speaker markers / section headings / code fences) into prompt + reasoning + answer.
3. **Filters** - NuminaMath `correct==true`, dolphin `refusal==false`, Magpie quality in (good, excellent), OpenCodeReasoning permissive licenses only (cc-by-4.0 / mit / apache-2.0), min/max length guards.
4. **Identity normalization** - AI model identities and self-identification statements in the text were neutralized and re-attributed to **SK-FLASH-V1** (developer: **Dimas Putra Amansyah**, September 2026). Context-guarded rules were used so ordinary math/code content is untouched.
5. **Global dedup** - exact hash dedup (prompt + reasoning) across all sources.

## Upstream sources & licenses (required attribution)

This mixture redistributes content derived from the following datasets. Their licenses apply to the
corresponding rows (kept in the `source` column) and this card:

| Upstream dataset | License |
|---|---|
| [IFM/Math-Reasoning](https://huggingface.co/datasets/IFM/Math-Reasoning) | apache-2.0 |
| [ServiceNow-AI/R1-Distill-SFT](https://huggingface.co/datasets/ServiceNow-AI/R1-Distill-SFT) | cc-by-nc-sa-4.0 |
| [PrimeIntellect/NuminaMath-QwQ-CoT-5M](https://huggingface.co/datasets/PrimeIntellect/NuminaMath-QwQ-CoT-5M) | mit |
| [Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B](https://huggingface.co/datasets/Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B) | llama3.3 |
| [QuixiAI/dolphin-r1](https://huggingface.co/datasets/QuixiAI/dolphin-r1) | apache-2.0 |
| [IFM/Code-Reasoning](https://huggingface.co/datasets/IFM/Code-Reasoning) | apache-2.0 |
| [nvidia/OpenCodeReasoning](https://huggingface.co/datasets/nvidia/OpenCodeReasoning) | cc-by-4.0 |

**Mixture license note:** because `ServiceNow-AI/R1-Distill-SFT` is CC-BY-NC-SA-4.0, the mixture as a
whole inherits **CC-BY-NC-SA-4.0** (non-commercial, share-alike). The Magpie portion additionally
follows the Llama 3.3 community license. Check each license before commercial use.

## Usage

```python
import pyarrow.parquet as pq
import glob

t = pq.read_table(glob.glob("data/train-*.parquet"))
print(t.num_rows)
row = t.slice(0, 1).to_pylist()[0]
print(row["prompt"][:200])
print(row["response"][:400])   # <think>...</think>\n\nfinal answer
```

## Files

- `data/train-XXXXX-of-00072.parquet` - full dataset (72 shards)
- `sample-500.parquet` - small preview
- `meta.json` - build metadata
- `scripts/` - reproducible build pipeline (sampling, normalization, identity cleaning)
