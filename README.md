# Mistral 5 Nano (95B-A7B) — Single-GPU MXFP4 LoRA Fine-Tune (German + Godot 4 + Reasoning)

End-to-end reproducible single-GPU MXFP4-resident LoRA fine-tuning, **90-second direct `.basalt` pack merging**, and **11-benchmark A/B evaluation** (4,552 evaluations) for **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano 95.2B total / 6.7B active MoE) — now verified at **`247.3 tok/s`** `t=0` (`316.7` JSON!), **`245.7 tok/s`** `t=1.0` sampling (**+13.7% over v5!**), **`266.2 tok/s` wall (`282.0` decode, +22.5%!)** on German Godot 4.4 GDScript, and **`596.3 tok/s`** across 8 parallel users on **Basalt v6** (single 24 GB RTX 5090M)!

- **Trained LoRA Adapter (106.6 MB, Hugging Face):** [batschu/NemoChonk-Nano-95B-DE-Godot4-Reasoning-LoRA](https://huggingface.co/batschu/NemoChonk-Nano-95B-DE-Godot4-Reasoning-LoRA)
- **Live Recipe & Benchmark Write-up:** [batschu.com/recipes/mistral-5-nano-95b-de-godot4-lora/](https://batschu.com/recipes/mistral-5-nano-95b-de-godot4-lora/)
- **Local Serving Setup (RTX 5090M 24 GB · Basalt v6):** [batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt](https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt)

---

## Why This Exists

Stock NVIDIA NeMo AutoModel unpacks all **14,336 routed MXFP4 experts** (28 MoE layers × 512 experts) into **180.4 GB BF16**, requiring 4–8× 80 GB GPUs. Our custom engine keeps all 14,336 experts **packed in native OCP MXFP4 (47.92 GB)** inside GPU VRAM (`57.98 GB` total text backbone + experts) and trains the 95.2B model **100% in VRAM on a single 96 GB RTX PRO 6000 Blackwell** (zero CPU offload, **`67.6 GB`** peak VRAM) — then folds all 216 LoRA adapters **directly into a 56 GiB Basalt `.basalt` pack in 89.7 seconds** (`0.0e+00` MXFP8 round-trip error) for **`247.3 tok/s`** `t=0` / **`245.7 tok/s`** `t=1.0` single-stream (**`266.2 tok/s`** wall / **`282.0 tok/s`** decode on German Godot 4.4!) serving on a **24 GB RTX 5090M (Olares One)** running **Basalt v6**!

### Basalt v6 Serving Speedup (Dec 25, 2026) & Direct `.basalt` Merge vs. Runtime `--adapter`

Serving our merged `Mistral-5-Nano-DE-Godot-Reasoning-MXFP4.basalt` pack on **Basalt v6** (`8cf24e5` + 21 PRs + SM120 `ld.global.cs.b32` + `compact_draw n_drawn` + `STOCH=auto` `ZE`/drawn hybrid + CPU `kPfAhead=3`, 1M context + Vision + 8 slots) boosts **`t=1.0` official sampling by +13.7% (`216.1 → 245.7 tok/s`, matching greedy!)** and **German Godot 4.4 GDScript by +22.5% (`217.2 → 266.2 tok/s` wall / `282.0` decode!)** with zero quality loss ([`results/lora_v6_live_bench.json`](results/lora_v6_live_bench.json), [`results/lora_v6_godot4_check.json`](results/lora_v6_godot4_check.json), [`results/lora_v6_basalt_bench.log`](results/lora_v6_basalt_bench.log)):

| Serving Benchmark (Merged `.basalt` · 24 GB RTX 5090M · 1M + Vision + 8 Slots) | Basalt v3 (Dec 20) | Basalt v5 (Dec 24) | **Basalt v6 (Dec 25)** | Delta (v6 vs v5 / v3) |
| --- | ---: | ---: | ---: | ---: |
| **Live OpenAI API Mean (`t=0.0`, 3 prompts)** | `182.5 tok/s` | `245.4 tok/s` | **`247.3 tok/s`** *(316.7 JSON! / 240.6 Py / 184.6 DE)* | **`+0.8%` / `+35.5%`** |
| **Live OpenAI API Mean (`t=1.0`, official default)** | — | `216.1 tok/s` | **`245.7 tok/s`** *(241.6 wall · 313.5 JSON! / 267.4 Py / 156.2 DE)* | **`+13.7%`!** |
| **German Godot 4.4 GDScript (`reasoning_effort=high`)** | — | `217.2 tok/s` wall | **`266.2 tok/s` wall (`282.0` dec!!)** *(1,024 tok in 3.85 s · `CharacterBody3D` + `get_gravity()`)* | **`+22.5%`!** |
| **4 Parallel Users (`c=4`, aggregate)** | — | `419.9 tok/s` | **`411.8 tok/s`** *(103.0 tok/s per stream)* | — |
| **8 Parallel Users (`c=8`, aggregate)** | — | `604.5 tok/s` | **`596.3 tok/s`** *(74.5 tok/s per stream)* | — |
| **`basalt-bench` (`conv / struct / prose / pp16k / pp64k`)** | — | `218 / 910 / 193 / 8,203 / 8,413` | **`210 / 912 / 191 / 8,167 / 8,416 tok/s`** | — |

**Architectural Audit — Why Our 90s Direct `.basalt` Merge Beats Basalt `v0.11` Native `--adapter`:**
We audited Basalt `v0.11`'s native runtime `--adapter` support (`#4231` + `#4409`, `src/models/mistral5/places.cpp`) against our 216-adapter PEFT checkpoint (`lora_adapter.safetensors`). While `--adapter` saves disk space (106 MB vs. a merged 55.15 GiB pack), `places.cpp` currently does **not** expose `At::A`/`At::B` adapter places for Mistral 5 Nano's fused DeltaProduct `mixer.in_proj` (`Q, K, V, Gate, A, B` concatenated) and uses `mlp.*` naming instead of `moe.*` — rejecting `model.language_model.layers.0.mixer.in_proj` at startup. Our **89.7-second direct `.basalt` merge** folds **100% of all 216 adapters (including every `mixer.in_proj` `Q/K/V/Gate/A/B` slice)** with `0.0e+00` MXFP8 round-trip error and runs at **full `247.3` `t=0` / `245.7` `t=1.0` (`266.2` DE Godot 4.4 · `596.3` 8-stream) native v6 speed with zero runtime LoRA overhead**.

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

### 2. Official 11-Benchmark A/B Suite (4,552 evaluations · Dual-Olares One RTX 5090M · Basalt MXFP4)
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
huggingface-cli download batschu/NemoChonk-Nano-95B-DE-Godot4-Reasoning-LoRA \
  lora_adapter.safetensors lora_config.json --local-dir ./lora

# 2. Fold directly into Mistral-5-Nano-Preview-MXFP4.basalt (preserves all 14,336 MXFP4 experts + MTP + Vision byte-identically)
/opt/basalt-mistral5/.venv/bin/python scripts/merge_lora_into_basalt.py \
  --base-pack /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt \
  --out-pack /srv/models/basalt/Mistral-5-Nano-DE-Godot-Reasoning-MXFP4.basalt \
  --lora-file ./lora/lora_adapter.safetensors \
  --lora-config ./lora/lora_config.json

# 3. Serve on Basalt v6 (247.3 t=0 · 245.7 t=1.0 · 266.2 wall / 282.0 dec DE Godot 4.4 · 596.3 8-stream!)
BASALT_M5_STARTUP_KV_CAP=32768 BASALT_M5_SOLO_VERIFY32=1 \
  /opt/basalt-mistral5/bin/basalt serve /srv/models/basalt/Mistral-5-Nano-DE-Godot-Reasoning-MXFP4.basalt \
  --python /opt/basalt-mistral5/.venv/bin/python \
  --alias mistral-5-nano-de-godot --host 0.0.0.0 --port 8088 \
  --kv int8 --max-context 1048576 --vision dynamic --max-running 8 \
  --vram-reserve-mib 384 --pool-workers 21 \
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
    ├── official_benchmarks_olares_ab.json            # Full 4,552-eval Dual-Olares official A/B JSON
    ├── lora_v5_live_bench.json                       # Basalt v5 live API benchmark (245.4 t0 / 604.5 c=8)
    ├── lora_v5_godot4_check.json                     # Basalt v5 German Godot 4.4 GDScript check (217.2 tok/s)
    ├── lora_v6_live_bench.json                       # Basalt v6 live API benchmark (247.3 t0 / 245.7 t1 +13.7%!)
    ├── lora_v6_godot4_check.json                     # Basalt v6 German Godot 4.4 GDScript check (266.2 wall / 282.0 dec!)
    └── lora_v6_basalt_bench.log                      # Basalt v6 basalt-bench receipt (912 struct / 8,416 pp64k)
```
