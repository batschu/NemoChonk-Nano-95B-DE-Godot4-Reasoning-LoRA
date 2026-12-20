"""Single-A100 QLoRA / MXFP4-Resident LoRA trainer for mistralai/NemoChonk-Nano-95B-A7B-Preview.

Trains NemoChonk-Nano-95B-A7B-Preview to excel at:
  - German (Deutsch) language & native [THINK]...[/THINK] reasoning
  - Godot Engine 4 & statically typed GDScript programming
  - Structured step-by-step code & logic reasoning

Auto-adapts to your Colab A100:
  - A100 80 GB: All 28 MoE layers (47.9 GB MXFP4) + dense text backbone (10.0 GB BF16) stay in VRAM (~58 GB).
  - A100 40 GB: Dense backbone + ~10-12 MoE layers stay in VRAM, remaining MoE layers stream from pinned CPU RAM.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from datasets_de_godot import build_curated_dataset, tokenize_nemochonk_sample
from mxfp4_experts import MXFP4ResidentExperts, probe_grouped_mm, probe_triton_mxfp4, self_test_mxfp4_experts


LORA_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "up_proj",
    "down_proj",
    "fc1_latent_proj",
    "fc2_latent_proj",
)


class LoRALinear(nn.Module):
    """Lightweight FP32-parameter LoRA adapter over a frozen BF16 nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dx = self.dropout(x).float()
        delta = F.linear(F.linear(dx, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(model: nn.Module, r: int = 16, alpha: int = 32, dropout: float = 0.0) -> list[str]:
    """Freeze all base weights and attach LoRALinear adapters to all decoder *_proj linear layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    replaced: list[str] = []
    decoder = model.model.language_model
    for full_name, module in list(decoder.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf not in LORA_TARGET_SUFFIXES:
            continue
        # Navigate parent module
        parts = full_name.split(".")
        parent = decoder
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        replaced.append(f"model.language_model.{full_name}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[LoRA] Attached {len(replaced)} LoRA adapters (r={r}, alpha={alpha}) -> {trainable / 1e6:.2f}M trainable params")
    return replaced


def get_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad and (name.endswith(".lora_A") or name.endswith(".lora_B")):
            sd[name] = param.detach().cpu().contiguous()
    return sd


def load_lora_state_dict(model: nn.Module, sd: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    loaded = 0
    for name, tensor in sd.items():
        if name in params:
            params[name].data.copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))
            loaded += 1
    print(f"[LoRA] Loaded {loaded}/{len(sd)} adapter tensors from checkpoint")


def probe_fla_gdp_backend(device: torch.device) -> tuple[str, bool]:
    """Check whether flash-linear-attention's chunk_gated_delta_product runs on this A100 and its beta dtype."""
    try:
        from fla.ops.gated_delta_product import chunk_gated_delta_product
    except Exception as e:
        print(f"[Warn] flash-linear-attention unavailable ({e}); falling back to 'torch' GDP (slower, short seq only).")
        return "torch", True

    for fp32_gate in (True, False):
        try:
            q = torch.randn(1, 32, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(1, 96, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(1, 96, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
            g = -torch.rand(1, 32, 4, device=device, dtype=torch.float32, requires_grad=True)
            beta_dtype = torch.float32 if fp32_gate else torch.bfloat16
            beta = torch.sigmoid(torch.randn(1, 96, 4, device=device, dtype=beta_dtype)).requires_grad_(True)
            out = chunk_gated_delta_product(q, k, v, g, beta, num_householder=3, use_qk_l2norm_in_kernel=True)[0]
            out.sum().backward()
            print(f"[Backend] fla chunk_gated_delta_product OK on {device} (fp32_update_gate={fp32_gate})")
            return "fla", fp32_gate
        except Exception as e:
            print(f"[Backend] fla probe (fp32_update_gate={fp32_gate}) failed: {e}")

    print("[Warn] Falling back to gated_delta_product='torch' (consider reducing max_seq_len <= 512).")
    return "torch", True


def _enable_block_gradient_checkpointing(model: nn.Module, checkpoint_moe: bool = False) -> None:
    """Wrap Nemotron4TextModel.forward with selective gradient checkpointing.

    When checkpoint_moe=False (default on >=72 GB GPUs), routed MXFP4 experts in each
    Nemotron4ShortcutMoEBlock run OUTSIDE grad_checkpoint so the 48 GB MXFP4 weights are
    dequantized only 2x per micro-step (forward + backward) instead of 3x (+33% speedup
    for ~1.7 GB extra activation memory). Dense mixers and shared MLPs remain checkpointed.
    """
    text_model = model.model.language_model
    orig_forward = text_model.forward

    from nemo_automodel.components.models.nemotron_shortcut.layers import read_streams, write_streams

    def _make_shortcut_mixer_fn(blk: nn.Module):
        def _mixer_and_shared(s: torch.Tensor, r: torch.Tensor, am: torch.Tensor | None, rws):
            m = blk.self_attn if blk.is_attention else blk.mixer
            dt = blk.input_layernorm.weight.dtype
            rd, wr, ret = blk.mixer_residual_connection()
            m_in = blk.input_layernorm(read_streams(s, rd).to(dt))
            # Right-padded causal attention (seq <= index_topk): passing mask=None uses FlashAttention SDPA
            m_am = None if (blk.is_attention and rws is None and s.shape[1] <= 2048) else am
            s = write_streams(s, m(m_in, m_am, rws), wr, ret)
            rd2, wr2, ret2 = blk.moe_residual_connection()
            sh_in = blk.pre_moe_layernorm(read_streams(s, rd2).to(dt))
            return write_streams(s, r + blk.moe.shared_experts(sh_in), wr2, ret2)

        return _mixer_and_shared

    layer_plans: list[tuple[str, nn.Module, Any]] = []
    for layer in text_model.layers.values():
        is_shortcut_moe = (
            (not checkpoint_moe)
            and hasattr(layer, "moe")
            and hasattr(layer, "shortcut_read")
            and getattr(layer, "regions", None) is None
        )
        if is_shortcut_moe:
            layer_plans.append(("shortcut_moe", layer, _make_shortcut_mixer_fn(layer)))
        else:
            is_full_attn = (
                (not getattr(layer, "is_mixer", False))
                and (getattr(layer, "mlp", None) is None)
                and hasattr(layer, "self_attn")
            )
            layer_plans.append(("full_attn" if is_full_attn else "generic", layer, None))

    def ckpt_forward(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        rows=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not text_model.training or not torch.is_grad_enabled():
            return orig_forward(input_ids, attention_mask, padding_mask, rows, inputs_embeds)

        embeds = text_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if text_model.config.residual_in_fp32:
            embeds = embeds.float()
        streams = embeds.repeat(1, 1, text_model.config.wide_residual_num_streams)
        if not streams.requires_grad:
            streams = streams.detach().requires_grad_(True)

        fast_sa_mask = None if (rows is None and streams.shape[1] <= 2048) else attention_mask

        for kind, layer, helper_fn in layer_plans:
            if kind == "shortcut_moe":
                dt = layer.input_layernorm.weight.dtype
                routed_input = layer.shortcut_input_layernorm(read_streams(streams, layer.shortcut_read()).to(dt))
                routed = layer.moe(routed_input, padding_mask)
                streams = grad_checkpoint(helper_fn, streams, routed, attention_mask, rows, use_reentrant=False)
            elif kind == "full_attn":
                streams = grad_checkpoint(layer, streams, fast_sa_mask, padding_mask, rows, use_reentrant=False)
            else:
                streams = grad_checkpoint(layer, streams, attention_mask, padding_mask, rows, use_reentrant=False)

        if text_model.regions is not None:
            return text_model.regions.read_norm(streams, text_model.residual_readout(logits=True), text_model.norm.weight)
        return text_model.norm(read_streams(streams, text_model.residual_readout()).to(text_model.norm.weight.dtype))

    text_model.forward = ckpt_forward


def compute_chunked_lm_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
    chunk_tokens: int = 256,
    reduction: str = "mean",
) -> tuple[torch.Tensor, int]:
    """Compute next-token cross-entropy ONLY on supervised tokens in small chunks.

    NemoChonk has a 262,144-token vocab; projecting all tokens at once in FP32 uses >2.1 GB.
    Filtering to supervised assistant tokens and chunking lm_head keeps peak logits VRAM < 270 MB.
    """
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    if padding_mask is None:
        padding_mask = ~attention_mask
    hidden = model.model.language_model(input_ids, attention_mask, padding_mask)

    # Causal next-token shift
    h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    y_shift = labels[:, 1:].reshape(-1)
    sup_mask = y_shift != -100
    n_sup = int(sup_mask.sum().item())
    if n_sup == 0:
        return hidden.sum() * 0.0, 0

    h_sup = h_shift[sup_mask]
    y_sup = y_shift[sup_mask]

    lm_head = model.lm_head
    total_loss = h_sup.new_zeros((), dtype=torch.float32)
    for start in range(0, n_sup, chunk_tokens):
        end = min(n_sup, start + chunk_tokens)
        logits_chunk = lm_head(h_sup[start:end])
        total_loss = total_loss + F.cross_entropy(logits_chunk.float(), y_sup[start:end], reduction="sum")
    if reduction == "sum":
        return total_loss, n_sup
    return total_loss / float(n_sup), n_sup


def collate_right_padded_batch(
    samples: list[tuple[list[int], list[int]]],
    device: torch.device,
    pad_multiple: int = 64,
    max_seq_len: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad a length-matched micro-batch into (input_ids, labels, attention_mask, padding_mask)."""
    bsz = len(samples)
    raw_max = max(len(ids) for ids, _ in samples)
    if bsz == 1:
        seq_len = raw_max
    else:
        seq_len = min(max_seq_len, max(raw_max, ((raw_max + pad_multiple - 1) // pad_multiple) * pad_multiple))
    x = torch.zeros((bsz, seq_len), dtype=torch.long)
    y = torch.full((bsz, seq_len), -100, dtype=torch.long)
    attn = torch.zeros((bsz, seq_len), dtype=torch.bool)
    for i, (ids, labels) in enumerate(samples):
        n = len(ids)
        x[i, :n] = torch.tensor(ids, dtype=torch.long)
        y[i, :n] = torch.tensor(labels, dtype=torch.long)
        attn[i, :n] = True
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    attn = attn.to(device, non_blocking=True)
    return x, y, attn, ~attn


def build_bucketed_step_batches(
    train_items: list[tuple[list[int], list[int]]],
    start_step: int,
    total_steps: int,
    grad_accum: int,
    max_tokens_per_micro: int,
    max_seq_len: int,
    seed: int,
) -> list[list[list[tuple[list[int], list[int]]]]]:
    """Group remaining samples into length-matched optimizer steps split into token-budget micro-batches."""
    n_rem_steps = max(0, total_steps - start_step)
    if n_rem_steps == 0:
        return []

    n_items = len(train_items)
    cursor = (start_step * grad_accum) % n_items
    remaining: list[tuple[list[int], list[int]]] = []
    for _ in range(n_rem_steps * grad_accum):
        remaining.append(train_items[cursor])
        cursor = (cursor + 1) % n_items

    if max_tokens_per_micro <= 1:
        return [[[remaining[s * grad_accum + j]] for j in range(grad_accum)] for s in range(n_rem_steps)]

    remaining.sort(key=lambda item: len(item[0]))
    step_groups = [remaining[s * grad_accum : (s + 1) * grad_accum] for s in range(n_rem_steps)]
    rng = random.Random(seed + 777 + start_step)
    rng.shuffle(step_groups)

    def _pad64(length: int) -> int:
        return min(max_seq_len, ((length + 63) // 64) * 64)

    step_micros: list[list[list[tuple[list[int], list[int]]]]] = []
    total_micros = 0
    total_real_toks = 0
    total_padded_toks = 0
    for grp in step_groups:
        micros: list[list[tuple[list[int], list[int]]]] = []
        cur: list[tuple[list[int], list[int]]] = []
        for item in grp:
            cand = cur + [item]
            cand_seq = len(item[0]) if len(cand) == 1 else _pad64(max(len(x[0]) for x in cand))
            if cur and len(cand) * cand_seq > max_tokens_per_micro:
                micros.append(cur)
                cur = [item]
            else:
                cur = cand
        if cur:
            micros.append(cur)
        step_micros.append(micros)
        total_micros += len(micros)
        for mb in micros:
            seq_m = len(mb[0][0]) if len(mb) == 1 else _pad64(max(len(x[0]) for x in mb))
            total_real_toks += sum(len(x[0]) for x in mb)
            total_padded_toks += len(mb) * seq_m

    pad_pct = 100.0 * max(0, total_padded_toks - total_real_toks) / max(1, total_padded_toks)
    print(
        f"[Batch] Built {len(step_micros)} length-bucketed steps "
        f"(avg {total_micros / max(1, len(step_micros)):.2f} micro-batches/step, "
        f"padding={pad_pct:.1f}%, max_tokens_per_micro={max_tokens_per_micro})",
        flush=True,
    )
    return step_micros


def verify_batched_equivalence(
    model: nn.Module,
    val_items: list[tuple[list[int], list[int]]],
    lora_params: list[nn.Parameter],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_seq_len: int,
) -> None:
    """Verify (1) exact zero padding leakage (pad_id=0 vs pad_id=12345) and (2) batch vs single-sample agreement."""
    short_items = [it for it in val_items if 64 <= len(it[0]) <= 768 and any(t != -100 for t in it[1][1:])]
    pair = None
    for i in range(len(short_items)):
        for j in range(i + 1, len(short_items)):
            if len(short_items[i][0]) != len(short_items[j][0]):
                pair = [short_items[i], short_items[j]]
                break
        if pair is not None:
            break
    if pair is None:
        return

    def _grad_cos(grads_a: list[torch.Tensor | None], params_b: list[nn.Parameter]) -> float:
        dot = n1 = n2 = 0.0
        for p, ga in zip(params_b, grads_a):
            if ga is None or p.grad is None:
                continue
            gb = p.grad.detach().float()
            dot += float((ga * gb).sum().item())
            n1 += float((ga * ga).sum().item())
            n2 += float((gb * gb).sum().item())
        return dot / max(1e-12, math.sqrt(n1 * n2))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    n_sup_tot = sum(sum(1 for t in lbl[1:] if t != -100) for _, lbl in pair)

    # 1) Exact padding-invariance test: identical [2, S_pad] shape with pad_id=0 vs pad_id=12345
    x_b, y_b, am_b, pm_b = collate_right_padded_batch(pair, device, max_seq_len=max_seq_len)
    l_sum_0, n_sup_0 = compute_chunked_lm_loss(model, x_b, y_b, am_b, pm_b, reduction="sum")
    assert n_sup_0 == n_sup_tot, f"Supervised token count mismatch: {n_sup_0} != {n_sup_tot}"
    (l_sum_0 / float(n_sup_tot)).backward()
    loss_pad0 = float(l_sum_0.item()) / float(n_sup_tot)
    grads_pad0 = [p.grad.detach().float().clone() if p.grad is not None else None for p in lora_params]
    optimizer.zero_grad(set_to_none=True)

    x_b2 = x_b.clone()
    x_b2[pm_b] = 12345
    l_sum_1, _ = compute_chunked_lm_loss(model, x_b2, y_b, am_b, pm_b, reduction="sum")
    (l_sum_1 / float(n_sup_tot)).backward()
    loss_pad1 = float(l_sum_1.item()) / float(n_sup_tot)
    pad_loss_diff = abs(loss_pad0 - loss_pad1)
    pad_grad_cos = _grad_cos(grads_pad0, lora_params)
    optimizer.zero_grad(set_to_none=True)

    assert pad_loss_diff < 1e-4 and pad_grad_cos > 0.9999, (
        f"Padding leakage detected! pad_loss_diff={pad_loss_diff:.4e}, pad_grad_cos={pad_grad_cos:.6f}"
    )

    # 2) Cross-batch-size sanity check (BF16 GEMM tiling causes minor discrete top-k expert flips across 28 MoE layers)
    ref_loss_sum = 0.0
    for item in pair:
        x, y, am, pm = collate_right_padded_batch([item], device, max_seq_len=max_seq_len)
        l_sum, _ = compute_chunked_lm_loss(model, x, y, am, pm, reduction="sum")
        (l_sum / float(n_sup_tot)).backward()
        ref_loss_sum += float(l_sum.item())
    ref_loss = ref_loss_sum / float(n_sup_tot)
    batch_loss_diff = abs(loss_pad0 - ref_loss)
    batch_grad_cos = _grad_cos(grads_pad0, lora_params)
    optimizer.zero_grad(set_to_none=True)
    del grads_pad0
    torch.cuda.reset_peak_memory_stats(device)

    assert batch_loss_diff < 0.05 and batch_grad_cos > 0.90, (
        f"Batched vs unbatched mismatch! loss_diff={batch_loss_diff:.4e}, grad_cos={batch_grad_cos:.6f}"
    )
    print(
        f"[OK] Batched equivalence verified (lens={len(pair[0][0])},{len(pair[1][0])} -> pad={x_b.shape[1]}): "
        f"pad_invariance=(loss_diff={pad_loss_diff:.2e}, cos={pad_grad_cos:.6f}) | "
        f"bsz_check=(loss_diff={batch_loss_diff:.2e}, cos={batch_grad_cos:.6f})",
        flush=True,
    )


def build_and_load_nemochonk_mxfp4(
    checkpoint_dir: Path,
    device: torch.device,
    moe_chunk_size: int = 64,
    gpu_moe_layers: int | None = None,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Build NemoChonkForCausalLM on meta device, swap MoE experts to MXFP4ResidentExperts, and stream-load."""
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.models.nemochonk.config import (
        NemoChonkConfig,
        config_dict_from_params,
        sublayer_indices,
    )
    from nemo_automodel.components.models.nemochonk.model import NemoChonkForCausalLM
    from nemo_automodel.components.models.nemochonk.state_dict_adapter import NemoChonkStateDictAdapter

    params = json.loads((checkpoint_dir / "params.json").read_text(encoding="utf-8"))
    cfg_dict = config_dict_from_params(params)
    # Text-only SFT without MTP head saves ~5.3 GB VRAM & disk reads
    cfg_dict["text_config"]["num_nextn_predict_layers"] = 0

    gdp_backend, fp32_gate = probe_fla_gdp_backend(device)
    cfg_dict["text_config"]["gdp_fp32_update_gate"] = fp32_gate

    config = NemoChonkConfig.from_dict(cfg_dict)
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        gated_delta_product=gdp_backend,
        experts="torch_mm",
        dispatcher="torch",
        compile_hc=False,
        compile_norm=False,
        enable_hf_state_dict_adapter=True,
    )

    print("[Model] Initializing NemoChonkForCausalLM skeleton on meta device (0 GB allocated)...")
    with torch.device("meta"):
        model = NemoChonkForCausalLM(config, backend=backend, build_vision_tower=False)

    # Identify all MoE layers
    layer_types = config.text_config.layer_types
    sublayers = sublayer_indices(layer_types)
    moe_layer_indices = [i for i, lt in enumerate(layer_types) if lt.startswith("shortcut_moe")]
    n_moe = len(moe_layer_indices)

    total_vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
    gb_per_moe = 1.712  # 512 experts * 2 * (4096 * 768) * (0.5 + 1/32) bytes
    if gpu_moe_layers is None:
        if total_vram_gb >= 72.0:
            gpu_moe_layers = n_moe  # All 28 MoE layers fit in A100 80 GB VRAM!
        else:
            # A100 40 GB: reserve ~10.5 GB for dense backbone + ~11.5 GB for activations/LoRA/chunk buffer
            avail_for_moe = max(0.0, total_vram_gb - 22.0)
            gpu_moe_layers = min(n_moe, max(0, int(avail_for_moe // gb_per_moe)))
    gpu_moe_layers = max(0, min(n_moe, gpu_moe_layers))

    print(
        f"[Model] GPU VRAM={total_vram_gb:.1f} GB | {n_moe} MoE layers total -> "
        f"{gpu_moe_layers} MoE layers in GPU VRAM ({gpu_moe_layers * gb_per_moe:.1f} GB) + "
        f"{n_moe - gpu_moe_layers} MoE layers in pinned CPU RAM ({(n_moe - gpu_moe_layers) * gb_per_moe:.1f} GB)"
    )

    # Replace meta GroupedExperts with packed MXFP4ResidentExperts BEFORE materializing dense weights
    text_cfg = config.text_config
    moe_sublayer_map: dict[int, MXFP4ResidentExperts] = {}
    for rank_idx, layer_idx in enumerate(moe_layer_indices):
        storage_dev = device if rank_idx < gpu_moe_layers else torch.device("cpu")
        mxfp4_mod = MXFP4ResidentExperts(
            num_experts=text_cfg.n_routed_experts,
            latent_dim=text_cfg.moe_latent_size,
            expert_hidden_dim=text_cfg.moe_intermediate_size,
            clamp_value=text_cfg.activation_clamp_value,
            chunk_size=moe_chunk_size,
            storage_device=storage_dev,
            pin_cpu=(storage_dev.type == "cpu"),
        )
        model.model.language_model.layers[str(layer_idx)].moe.experts = mxfp4_mod
        moe_sublayer_map[sublayers[layer_idx]] = mxfp4_mod

    # Materialize ONLY remaining meta tensors (the ~10 GB dense text backbone) onto GPU
    def _materialize_meta_to_gpu(mod: nn.Module) -> None:
        if isinstance(mod, MXFP4ResidentExperts):
            return
        for k, p in mod._parameters.items():
            if p is not None and p.is_meta:
                mod._parameters[k] = nn.Parameter(
                    torch.empty(p.shape, dtype=p.dtype, device=device), requires_grad=p.requires_grad
                )
        for k, b in mod._buffers.items():
            if b is not None and b.is_meta:
                mod._buffers[k] = torch.empty(b.shape, dtype=b.dtype, device=device)
        for child in mod.children():
            _materialize_meta_to_gpu(child)

    _materialize_meta_to_gpu(model)
    torch.cuda.synchronize()
    print(f"[Model] Skeleton allocated: GPU memory={torch.cuda.memory_allocated(device)/1e9:.2f} GB")

    # Open safetensors index
    index_data = json.loads((checkpoint_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_data["weight_map"]

    # 1) Load ALL dense weights via official NemoChonkStateDictAdapter (exact GDP fusion, casts, sublayer mapping!)
    adapter = NemoChonkStateDictAdapter(config.text_config, keep_mtp=False, vision_heads=None)
    dense_state_dict = {
        k: v for k, v in model.state_dict().items() if ".moe.experts." not in k
    }

    t0 = time.time()
    print(f"[Load] Streaming {len(dense_state_dict)} dense tensors from consolidated safetensors...")
    shard_handles: dict[str, Any] = {}

    def _get_shard(shard_name: str):
        if shard_name not in shard_handles:
            shard_handles[shard_name] = safe_open(str(checkpoint_dir / shard_name), framework="pt", device="cpu")
        return shard_handles[shard_name]

    loaded_dense = 0
    for part in adapter.iter_checkpoint_load_parts(dense_state_dict):
        for ckpt_key, dst_tensor in part.checkpoint_tensors.items():
            if ckpt_key not in weight_map:
                raise KeyError(f"Expected dense checkpoint key {ckpt_key!r} missing from index!")
            shard = _get_shard(weight_map[ckpt_key])
            src = shard.get_tensor(ckpt_key)
            dst_tensor.copy_(src, non_blocking=True)
            loaded_dense += 1
        if part.finish is not None:
            part.finish()
    torch.cuda.synchronize()
    print(f"[Load] Dense weights loaded ({loaded_dense} source tensors) in {time.time() - t0:.1f}s")

    # 2) Stream ALL 14,336 routed experts straight into packed uint8 MXFP4 buffers, shard by shard!
    t1 = time.time()
    print(f"[Load] Streaming {n_moe * text_cfg.n_routed_experts} packed MXFP4 routed experts shard-by-shard...")
    shard_to_keys: dict[str, list[str]] = {}
    for sublayer_idx in moe_sublayer_map:
        prefix = f"layers.{sublayer_idx}.experts."
        for e in range(text_cfg.n_routed_experts):
            for suffix in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                key = f"{prefix}{e}.{suffix}"
                sh = weight_map[key]
                shard_to_keys.setdefault(sh, []).append(key)

    copied_experts = 0
    for shard_name, keys in shard_to_keys.items():
        with safe_open(str(checkpoint_dir / shard_name), framework="pt", device="cpu") as f:
            for key in keys:
                # Format: layers.{sublayer}.experts.{e}.{w1|w2}.{weight|weight_scale}
                parts = key.split(".")
                sub_idx = int(parts[1])
                exp_idx = int(parts[3])
                proj = parts[4]
                kind = parts[5]
                mod = moe_sublayer_map[sub_idx]
                src = f.get_tensor(key)
                if src.dtype != torch.uint8:
                    src = src.view(torch.uint8)
                if proj == "w1" and kind == "weight":
                    mod.w1_packed[exp_idx].copy_(src, non_blocking=True)
                elif proj == "w1" and kind == "weight_scale":
                    mod.w1_scale[exp_idx].copy_(src, non_blocking=True)
                elif proj == "w2" and kind == "weight":
                    mod.w2_packed[exp_idx].copy_(src, non_blocking=True)
                elif proj == "w2" and kind == "weight_scale":
                    mod.w2_scale[exp_idx].copy_(src, non_blocking=True)
                copied_experts += 1
        torch.cuda.synchronize()
        print(f"       -> finished shard {shard_name} ({copied_experts} expert tensors loaded so far)")

    # Close cached dense shard handles
    shard_handles.clear()
    gc.collect()
    torch.cuda.empty_cache()

    expected_expert_tensors = n_moe * text_cfg.n_routed_experts * 4
    assert copied_experts == expected_expert_tensors, f"Mismatch: {copied_experts} != {expected_expert_tensors}"
    print(
        f"[Load] ALL {copied_experts} MXFP4 expert tensors loaded in {time.time() - t1:.1f}s! "
        f"GPU allocated={torch.cuda.memory_allocated(device)/1e9:.2f} GB"
    )
    meta = {
        "model_id": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "gdp_backend": gdp_backend,
        "fp32_update_gate": fp32_gate,
        "gpu_moe_layers": gpu_moe_layers,
        "total_moe_layers": n_moe,
    }
    return model, config, meta


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_items: list[tuple[list[int], list[int]]],
    device: torch.device,
    max_batches: int = 40,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for ids, labels in val_items[:max_batches]:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        y = torch.tensor([labels], dtype=torch.long, device=device)
        loss, n_sup = compute_chunked_lm_loss(model, x, y)
        if n_sup > 0:
            total_loss += float(loss.item()) * n_sup
            total_tokens += n_sup
    model.train()
    return total_loss / max(1, total_tokens)


@torch.no_grad()
def quick_generate_sample(
    model: nn.Module,
    processor,
    prompt_de: str,
    device: torch.device,
    max_new_tokens: int = 180,
) -> str:
    """Simple greedy generation sanity check (no KV cache, short preview only)."""
    model.eval()
    msgs = [
        {"role": "system", "content": "Du bist ein präziser deutschsprachiger Godot-4-Experte."},
        {"role": "user", "content": prompt_de},
    ]
    enc = processor.apply_chat_template(msgs, tokenize=True, return_dict=True)
    ids = enc["input_ids"]
    if isinstance(ids[0], list):
        ids = ids[0]
    eos_id = int(processor.eos_token_id)
    cur = torch.tensor([ids], dtype=torch.long, device=device)
    gen_ids: list[int] = []
    for _ in range(max_new_tokens):
        attn_mask = torch.ones_like(cur, dtype=torch.bool)
        pad_mask = torch.zeros_like(cur, dtype=torch.bool)
        hidden = model.model.language_model(cur, attn_mask, pad_mask)
        logits = model.lm_head(hidden[:, -1:, :])[0, 0]
        next_tok = int(torch.argmax(logits).item())
        gen_ids.append(next_tok)
        if next_tok == eos_id:
            break
        cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)
    model.train()
    return processor.decode(gen_ids, skip_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-A100 MXFP4-Resident LoRA trainer for NemoChonk-Nano-95B")
    parser.add_argument("--model-id", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--model-dir", default="/content/models/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/NemoChonk_DE_Godot_Reasoning")
    parser.add_argument("--preset", choices=["quick", "balanced", "deep"], default="balanced")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--moe-chunk-size", type=int, default=0, help="0 = auto (256 on >=72GB VRAM, 64 on 40GB)")
    parser.add_argument("--max-tokens-per-micro", type=int, default=0, help="0 = auto (3072 on >=90GB, 2048 on 72-90GB, 1 on 40GB)")
    parser.add_argument("--checkpoint-moe", action="store_true", help="Force MoE recomputation to save ~1.7 GB VRAM")
    parser.add_argument("--gpu-moe-layers", type=int, default=None, help="Auto-selected from GPU VRAM when omitted")
    parser.add_argument("--resume", default="auto", help="'auto', path to checkpoint dir, or 'none'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-preview", action="store_true", help="Run a short German Godot generation preview after training")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    assert torch.cuda.is_available(), "CUDA GPU is required!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9

    if args.moe_chunk_size <= 0:
        args.moe_chunk_size = 256 if vram_gb >= 72.0 else 64
    if args.max_tokens_per_micro <= 0:
        if vram_gb >= 90.0:
            args.max_tokens_per_micro = 3072
        elif vram_gb >= 72.0:
            args.max_tokens_per_micro = 2048
        else:
            args.max_tokens_per_micro = 1
    checkpoint_moe = bool(args.checkpoint_moe or vram_gb < 72.0)

    print(f"============================================================")
    print(f" NemoChonk-Nano-95B-A7B-Preview | DE + Godot 4 + Reasoning")
    print(f" GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | triton_mxfp4={probe_triton_mxfp4(device)} | grouped_mm={probe_grouped_mm(device)}")
    print(f" [Engine v2.1-fast] moe_chunk_size={args.moe_chunk_size} | checkpoint_moe={checkpoint_moe} | max_tokens_per_micro={args.max_tokens_per_micro}")
    print(f"============================================================")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 0. Self-test MXFP4 forward+backward math before touching 63 GB weights!
    self_test_mxfp4_experts(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # Tee stdout & stderr live to out_dir/train.log (unbuffered, flushed every line)
    log_file = open(out_dir / "train.log", "a", encoding="utf-8", buffering=1)

    class _Tee:
        def __init__(self, orig, fp):
            self._orig = orig
            self._fp = fp
        def write(self, data):
            self._orig.write(data)
            self._orig.flush()
            self._fp.write(data)
            self._fp.flush()
            return len(data)
        def flush(self):
            self._orig.flush()
            self._fp.flush()

    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)

    # 1. Download checkpoint (only once to local Colab NVMe /content/models/...)
    model_dir = Path(args.model_dir)
    if not (model_dir / "params.json").exists() or not (model_dir / "consolidated.safetensors.index.json").exists():
        print(f"[HF] Downloading {args.model_id} (~63.3 GB) to {model_dir} with hf_transfer...")
        snapshot_download(
            repo_id=args.model_id,
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
        )
    else:
        print(f"[HF] Using existing local checkpoint at {model_dir}")

    # 2. Load NemoChonkProcessor (high effort for thinking samples, low effort for direct Q&A)
    from nemo_automodel.components.models.nemochonk.processing import NemoChonkProcessor

    proc_high = NemoChonkProcessor.from_pretrained(str(model_dir), mode="finetuning", reasoning_effort="high")
    proc_low = NemoChonkProcessor.from_pretrained(str(model_dir), mode="finetuning", reasoning_effort="low")
    proc_test = NemoChonkProcessor.from_pretrained(str(model_dir), mode="test", reasoning_effort="high")

    # 3. Build & tokenize curated 2026 Fable+DE+Godot4 datasets (cached to out_dir for fast resume!)
    cache_file = out_dir / f"tokenized_cache_v2026_fable_{args.preset}_seq{args.max_seq_len}_seed{args.seed}.pt"
    if cache_file.exists():
        print(f"[Data] Loading tokenized dataset cache from {cache_file}...")
        cache = torch.load(cache_file, map_location="cpu", weights_only=False)
        train_items: list[tuple[list[int], list[int]]] = cache["train"]
        val_items: list[tuple[list[int], list[int]]] = cache["val"]
    else:
        train_specs, val_specs = build_curated_dataset(preset=args.preset, seed=args.seed)
        print(f"[Data] Tokenizing {len(train_specs)} train + {len(val_specs)} val samples with NemoChonkProcessor...")
        train_items = []
        skipped_by_src: dict[str, int] = {}
        kept_by_src: dict[str, int] = {}
        for s in train_specs:
            tok = tokenize_nemochonk_sample(s, proc_high, proc_low, max_seq_len=args.max_seq_len)
            if tok is None:
                skipped_by_src[s.source] = skipped_by_src.get(s.source, 0) + 1
            else:
                train_items.append(tok)
                kept_by_src[s.source] = kept_by_src.get(s.source, 0) + 1
        val_items = []
        for s in val_specs:
            tok = tokenize_nemochonk_sample(s, proc_high, proc_low, max_seq_len=args.max_seq_len)
            if tok is not None:
                val_items.append(tok)
        print(f"[Data] Tokenized train={len(train_items)}, val={len(val_items)}")
        print(f"       kept={kept_by_src}")
        print(f"       skipped(too long/invalid)={skipped_by_src}")
        torch.save({"train": train_items, "val": val_items}, cache_file)

    assert len(train_items) >= args.grad_accum, "Too few tokenized training samples!"

    # 4. Build & stream-load NemoChonk with MXFP4-resident MoE experts
    model, config, meta = build_and_load_nemochonk_mxfp4(
        model_dir,
        device=device,
        moe_chunk_size=args.moe_chunk_size,
        gpu_moe_layers=args.gpu_moe_layers,
    )
    _enable_block_gradient_checkpointing(model, checkpoint_moe=checkpoint_moe)
    target_names = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.0)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)

    steps_per_epoch = len(train_items) // args.grad_accum
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(5, int(total_steps * 0.05))

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    # 5. Optional resume
    start_step = 0
    resume_dir: Path | None = None
    if args.resume == "auto":
        existing = sorted(ckpt_root.glob("step_*"), key=lambda p: int(p.name.split("_")[-1]))
        if existing:
            resume_dir = existing[-1]
    elif args.resume != "none":
        resume_dir = Path(args.resume)

    if resume_dir is not None and (resume_dir / "lora_adapter.safetensors").exists():
        print(f"[Resume] Resuming from {resume_dir}...")
        load_lora_state_dict(model, load_file(str(resume_dir / "lora_adapter.safetensors")))
        state_path = resume_dir / "trainer_state.json"
        if state_path.exists():
            st = json.loads(state_path.read_text(encoding="utf-8"))
            start_step = int(st.get("global_step", 0))
        opt_path = resume_dir / "optimizer.pt"
        if opt_path.exists():
            optimizer.load_state_dict(torch.load(opt_path, map_location=device, weights_only=False))
        print(f"[Resume] Continuing from global_step={start_step}/{total_steps}")

    def _save_checkpoint(step: int, val_loss: float | None = None, tag: str | None = None) -> Path:
        dst = ckpt_root / (tag if tag else f"step_{step:05d}")
        dst.mkdir(parents=True, exist_ok=True)
        save_file(get_lora_state_dict(model), str(dst / "lora_adapter.safetensors"))
        lora_cfg = {
            "base_model": args.model_id,
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "target_suffixes": list(LORA_TARGET_SUFFIXES),
            "target_modules": target_names,
            "global_step": step,
            "val_loss": val_loss,
            **meta,
        }
        (dst / "lora_config.json").write_text(json.dumps(lora_cfg, indent=2), encoding="utf-8")
        (dst / "trainer_state.json").write_text(
            json.dumps({"global_step": step, "val_loss": val_loss, "preset": args.preset}, indent=2),
            encoding="utf-8",
        )
        torch.save(optimizer.state_dict(), dst / "optimizer.pt")
        print(f"[Save] Saved LoRA checkpoint -> {dst}")
        return dst

    metrics_path = out_dir / "metrics.jsonl"

    def _log_metric(record: dict[str, Any]) -> None:
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            mf.flush()
            os.fsync(mf.fileno())
        try:
            log_file.flush()
            os.fsync(log_file.fileno())
        except OSError:
            pass

    eval_prompts = [
        "Schreibe mir in Godot 4 (statisch typisiertes GDScript) einen kompakten CharacterBody3D-Controller mit Coyote-Time und Jump-Buffer. Erkläre kurz auf Deutsch.",
        "Drei Entwickler (Anna, Ben, Clara) nutzen jeweils genau eine Sprache (GDScript, Rust, Python). Anna nutzt kein Python. Ben nutzt GDScript. Welche Sprache nutzt Clara? Begründe Schritt für Schritt auf Deutsch.",
    ]

    # 6. Initial validation baseline
    if start_step == 0:
        val0 = evaluate_validation(model, val_items, device, max_batches=32)
        print(f"[Eval] Step 0 baseline val_loss={val0:.4f} | peak_vram={torch.cuda.max_memory_allocated(device)/1e9:.2f} GB", flush=True)
        _log_metric({"step": 0, "val_loss": val0, "event": "baseline"})
        if args.run_preview and not (out_dir / "eval_before.json").exists():
            print("[Eval] Running quick pre-training generation preview...", flush=True)
            before_out = [
                {"prompt": p, "response": quick_generate_sample(model, proc_test, p, device, max_new_tokens=96)}
                for p in eval_prompts
            ]
            (out_dir / "eval_before.json").write_text(json.dumps(before_out, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[Eval] Saved pre-training preview -> {out_dir / 'eval_before.json'}", flush=True)

    # 7. Training loop (v2-fast: Triton MXFP4 + selective MoE checkpointing + length-bucketed batching)
    if args.max_tokens_per_micro > 1 and start_step < total_steps:
        verify_batched_equivalence(model, val_items, lora_params, optimizer, device, max_seq_len=args.max_seq_len)

    step_micro_plan = build_bucketed_step_batches(
        train_items=train_items,
        start_step=start_step,
        total_steps=total_steps,
        grad_accum=args.grad_accum,
        max_tokens_per_micro=args.max_tokens_per_micro,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )

    print(
        f"[Train] Starting training: start_step={start_step}, total_steps={total_steps}, "
        f"samples_per_step={args.grad_accum}, max_tokens_per_micro={args.max_tokens_per_micro}, lr={args.lr}",
        flush=True,
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = start_step
    t_start = time.time()

    for micro_batches in step_micro_plan:
        step_t0 = time.time()
        lr_now = _lr_for_step(global_step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        step_sup_tokens = sum(
            sum(1 for t in lbl[1:] if t != -100)
            for mb in micro_batches
            for _, lbl in mb
        )
        accum_loss_sum = 0.0
        accum_tokens = 0
        valid_sup = 0

        if step_sup_tokens > 0:
            for mb in micro_batches:
                x, y, am, pm = collate_right_padded_batch(mb, device, max_seq_len=args.max_seq_len)
                loss_sum, n_sup = compute_chunked_lm_loss(model, x, y, am, pm, reduction="sum")
                if n_sup == 0:
                    continue
                (loss_sum / float(step_sup_tokens)).backward()
                accum_loss_sum += float(loss_sum.item())
                accum_tokens += sum(len(ids) for ids, _ in mb)
                valid_sup += n_sup

        if valid_sup > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        else:
            grad_norm = torch.tensor(0.0)

        global_step += 1
        step_dt = time.time() - step_t0
        avg_loss = accum_loss_sum / max(1, valid_sup)
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
        eta_min = ((total_steps - global_step) * ((time.time() - t_start) / max(1, global_step - start_step))) / 60.0

        print(
            f"[Step {global_step:04d}/{total_steps:04d}] "
            f"loss={avg_loss:.4f} | lr={lr_now:.2e} | gnorm={float(grad_norm):.2f} | "
            f"toks={accum_tokens} | mb={len(micro_batches)} | {step_dt:.1f}s/step | peakVRAM={peak_gb:.1f}GB | ETA={eta_min:.1f}m",
            flush=True,
        )

        val_loss = None
        if args.eval_every > 0 and (global_step % args.eval_every == 0 or global_step == total_steps):
            val_loss = evaluate_validation(model, val_items, device, max_batches=32)
            print(f"[Eval] Step {global_step:04d} val_loss={val_loss:.4f}", flush=True)

        _log_metric({
            "step": global_step,
            "train_loss": avg_loss,
            "val_loss": val_loss,
            "lr": lr_now,
            "grad_norm": float(grad_norm),
            "tokens": accum_tokens,
            "step_sec": round(step_dt, 2),
            "peak_vram_gb": round(peak_gb, 2),
        })

        if args.save_every > 0 and (global_step % args.save_every == 0 or global_step == total_steps):
            _save_checkpoint(global_step, val_loss=val_loss)

    final_val = evaluate_validation(model, val_items, device, max_batches=48)
    print(f"[Eval] Final val_loss={final_val:.4f}", flush=True)
    _log_metric({"step": global_step, "val_loss": final_val, "event": "final"})
    final_dir = _save_checkpoint(global_step, val_loss=final_val, tag="final")
    print(f"\n[DONE] Training complete! Final LoRA saved to: {final_dir}")

    if args.run_preview:
        print("\n=== Post-Training Preview (Deutsch + Godot 4 + Reasoning) ===")
        after_out = [
            {"prompt": p, "response": quick_generate_sample(model, proc_test, p, device, max_new_tokens=220)}
            for p in eval_prompts
        ]
        (out_dir / "eval_after.json").write_text(json.dumps(after_out, indent=2, ensure_ascii=False), encoding="utf-8")
        for item in after_out:
            print(f"\n--- PROMPT: {item['prompt']}\n{item['response']}")


if __name__ == "__main__":
    main()
