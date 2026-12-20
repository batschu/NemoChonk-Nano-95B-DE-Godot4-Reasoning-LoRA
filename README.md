# Mistral 5 Nano (95B-A7B) — Single-GPU MXFP4 LoRA Fine-Tune (German + Godot 4 + Reasoning)

End-to-end reproducible single-GPU MXFP4-resident LoRA fine-tuning, **90-second direct `.basalt` pack merging**, and **11-benchmark A/B evaluation** (4,552 evaluations) for **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano 95.2B total / 6.7B active MoE).

- **Trained LoRA Adapter (106.6 MB, Hugging Face):** [Grinsofant/NemoChonk-Nano-95B-DE-Godot4-Reasoning-LoRA](https://huggingface.co/Grinsofant/NemoChonk-Nano-95B-DE-Godot4-Reasoning-LoRA)
- **Live Recipe & Benchmark Write-up:** [batschu.com/recipes/mistral-5-nano-95b-de-godot4-lora/](https://batschu.com/recipes/mistral-5-nano-95b-de-godot4-lora/)
- **Local Serving Setup (RTX 5090M 24 GB · Basalt v3):** [batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt](https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt)

---

## Why This Exists

Stock NVIDIA NeMo AutoModel unpacks all **14,336 routed MXFP4 experts** (28 MoE layers × 512 experts) into **180.4 GB BF16**, requiring 4–8× 80 GB GPUs. Our custom engine keeps all 14,336 experts **packed in native OCP MXFP4 (47.92 GB)** inside GPU VRAM (`57.98 GB` total text backbone + experts) and trains the 95.2B model **100% in VRAM on a single 96 GB RTX PRO 6000 Blackwell** (zero CPU offload, **`67.6 GB`** peak VRAM) — then folds all 216 LoRA adapters **directly into a 56 GiB Basalt `.basalt` pack in 89.7 seconds** (`0.0e+00` MXFP8 round-trip error) for **`182.5 tok/s`** single-stream serving on a **24 GB RTX 5090M (Olares One)**.

### Custom Single-GPU MXFP4 Engine (`v2.1-fast`, **6.5×** Faster)
1. **Fused Triton MXFP4 Gather+Dequant Kernel** (`scripts/mxfp4_experts.py`): Decodes packed `uint8` E2M1 nibbles + `uint8` E8M0 scales directly in GPU registers via packed `int32` stores (**`1.59 ms`** per 256-expert chunk, `rel_y = 0.00e+00` bit-exact) — eliminates PyTorch eager `uint8 → int64 → fp32 → bf16` HBM blowup.
2. **Selective Gradient Checkpointing** (`scripts/train_nemochonk_de_godot.py`): Exploits Nemotron Shortcut MoE's parallel branch to run `self.moe` **outside** `grad_checkpoint` (2× MoE passes instead of 3×, saving 33% of MoE bandwidth for ~1.7 GB activation memory).
3. **Length-Bucketed Right-Padded Batching**: Packs `grad_accum=8` samples into `~2.7` micro-batches (`max_tokens_per_micro=3072`, `3.9%` padding, verified `pad_invariance = 0.00e+00`, `grad_cos = 0.999946`).
4. **Result:** Cut step time from `33.5–35.1 s/step` (`~10.8 h`) down to **`5.31 s/step`** (**~1.8 hours** for a full 1,192-step / 9,536-sample epoch).

---

## Verified A/B Benchmarks (Base vs. Fine-Tuned 95B)

### 1. Held-Out Domain Perplexity (194 unseen val samples · 121,662 supervised tokens · RTX PRO 6000)

| Domain | Held-Out Tokens | Base `NemoChonk-95B` (Loss / PPL) | Fine-Tuned LoRA (Loss / PPL) | Delta |
| --- | ---: | ---: | ---: | ---: |
| **Overall (194 samples)** | 121,662 | `1.1934` / `3.298` | `0.9149` / **`2.497`** | **−24.3% PPL** |
| **German (83 samples)** | 83,003 | `1.2353` / `3.439` | `0.9450` / **`2.573`** | **−25.2% PPL** |
| **Godot 4 / GDScript (69 samples)** | 13,730 | `1.4739` / `4.366` | `1.0865` / **`2.964`** | **−32.1% PPL** |
| **Reasoning & Code (42 samples)** | 24,929 | `0.8995` / `2.458` | `0.7204` / **`2.055`** | **−16.4% PPL** |

### 2. Official 11-Benchmark A/B Suite (4,552 evaluations · Dual-Olares One RTX 5090M · Basalt v3 MXFP4)
Run simultaneously at `temperature=0.0` (`olares1` serving Base MXFP4 vs. `olares2` serving LoRA-merged MXFP4 `.basalt`):

| Official Benchmark | Focus | N | Base 95B | Fine-Tuned 95B | Delta | +FT / −Base | McNemar `p` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MMMLU-DE** (`openai/MMMLU`) | German Knowledge & STEM | 300 | `67.7%` | **`73.0%`** | **`+5.33 pp`** | `+25 / −9` | **`0.0090`** |
| **Belebele-DE** (`facebook/belebele`) | German Reading Comp. | 300 | `91.7%` | `90.3%` | `−1.34 pp` | `+2 / −6` | `0.2891` |
| **MMLU-EN** (`cais/mmlu`) | English Knowledge *(forgetting)* | 300 | `76.7%` | **`76.7%`** | **`0.00 pp`** | `+10 / −10` | `1.0000` |
| **MMLU-Pro** (`TIGER-Lab/MMLU-Pro`) | 10-Choice Hard EN *(forgetting)* | 250 | `57.2%` | `55.2%` | `−2.00 pp` | `+11 / −16` | `0.4421` |
| **ARC-Challenge** (`allenai/ai2_arc`) | Science Reasoning EN *(forgetting)* | 250 | `95.6%` | `94.0%` | `−1.60 pp` | `+1 / −5` | `0.2188` |
| **HellaSwag** (`Rowan/hellaswag`) | Commonsense EN *(forgetting)* | 250 | `77.6%` | **`77.6%`** | **`0.00 pp`** | `+8 / −8` | `1.0000` |
| **TruthfulQA MC1** (`truthfulqa`) | Factuality / Hallucinations | 250 | `76.0%` | `75.6%` | `−0.40 pp` | `+7 / −8` | `1.0000` |
| **HumanEval** (`openai_humaneval`) | Python Coding (`exec` pass@1) | 164 | `93.3%` | `90.8%` | `−2.44 pp` | `+5 / −9` | `0.4240` |
| **MGSM-DE** (`juletxara/mgsm`) | German Math (Exact Match) | 100 | `95.0%` | **`95.0%`** | **`0.00 pp`** | `+0 / −0` | `1.0000` |
| **GSM8K-EN** (`openai/gsm8k`) | English Math *(forgetting)* | 100 | `97.0%` | **`98.0%`** | **`+1.00 pp`** | `+1 / −0` | `1.0000` |
| **Godot 4 + DE Reasoning Suite** | 6 Godot 4 + 6 DE Logic (`6144` tok) | 12 | `91.7%` | **`91.7%`** | **`−48.9% tokens` · `1.96× faster`** | `+1 / −1` | `1.0000` |

**Key Takeaways:**
- **Zero statistically significant forgetting:** All 6 general/English benchmarks have `p > 0.21` (`MMLU-EN` and `HellaSwag` = exact `0.00 pp`; `GSM8K-EN` = `+1.00 pp`).
- **100% German instruction compliance on `MMMLU-DE`:** Eliminated all `28` base format failures (`28 → 0` unparsed), driving a statistically significant **`+5.33 pp`** gain (`p = 0.0090`).
- **2× faster & half the reasoning tokens on German Godot 4 (`reasoning_effort="high"`):** `1,188` vs `2,327` avg tokens (`52.8 s` vs `103.5 s`, `0` truncations, `91.7%` native German `[THINK]` vs `75.0%` on base, `6/6` Godot 4 pass, `0` Godot 3 violations).

---

## Quickstart: Merge Directly into Basalt `.basalt` (~90 s on RTX 5090M / Olares One)

```bash
# 1. Download the 106.6 MB LoRA adapter from Hugging Face
huggingface-cli download Grinsofant/NemoChonk-Nano-95B-DE-Godot4-Reasoning-LoRA \
  lora_adapter.safetensors lora_config.json --local-dir ./lora

# 2. Fold directly into Mistral-5-Nano-Preview-MXFP4.basalt (preserves all 14,336 MXFP4 experts + MTP + Vision byte-identically)
/opt/basalt-mistral5/.venv/bin/python scripts/merge_lora_into_basalt.py \
  --base-pack /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt \
  --out-pack /srv/models/basalt/Mistral-5-Nano-DE-Godot-Reasoning-MXFP4.basalt \
  --lora-file ./lora/lora_adapter.safetensors \
  --lora-config ./lora/lora_config.json

# 3. Serve on Basalt v3 (182.5 tok/s on 24 GB RTX 5090M)
/opt/basalt-mistral5/.venv/bin/python -m serve.server \
  --engine-bin /opt/basalt-mistral5/bin/basalt \
  --model /srv/models/basalt/Mistral-5-Nano-DE-Godot-Reasoning-MXFP4.basalt \
  --alias mistral-5-nano-de-godot --host 0.0.0.0 --port 8088 \
  --kv int8 --max-context 131072 --vision dynamic --max-running 8 \
  --expert-profile /opt/basalt-mistral5/data/mistral5-calibrated.profile
```

---

## Repository Structure

```text
├── README.md
├── notebook/
│   └── NemoChonk_95B_DE_Godot_Reasoning_A100.ipynb   # Ready-to-run Google Colab notebook
├── scripts/
│   ├── mxfp4_experts.py                              # Fused Triton MXFP4 gather+dequant + autograd MoE
│   ├── datasets_de_godot.py                          # Curated 2026 DE + Godot 4 + Fable-5 dataset pipeline
│   ├── train_nemochonk_de_godot.py                   # Single-GPU v2.1-fast LoRA trainer
│   ├── merge_nemochonk_lora.py                       # Shard-by-shard native Mistral safetensors merger
│   ├── merge_lora_into_basalt.py                     # 90-second in-place .basalt MXFP8/BF16 LoRA merger
│   ├── benchmark_nemochonk_ab.py                     # Held-out domain PPL + 12-task RTX PRO 6000 eval
│   └── eval_official_olares_ab.py                    # Parallel Dual-Olares 11-benchmark A/B runner
└── results/
    ├── lora_config.json
    ├── trainer_state.json
    ├── metrics.jsonl                                 # Full 1,192-step training & validation curve
    ├── eval_before.json / eval_after.json
    ├── benchmark_ab_results.json                     # RTX PRO 6000 held-out PPL & preview JSON
    └── official_benchmarks_olares_ab.json            # Full 4,552-eval Dual-Olares official A/B JSON
```
