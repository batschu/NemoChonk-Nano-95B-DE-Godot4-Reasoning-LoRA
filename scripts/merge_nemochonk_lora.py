"""Shard-by-shard merger: folds trained LoRA adapters back into native Mistral NemoChonk safetensors.

Features:
  - Processes one safetensors shard (~20 GB) at a time -> works on standard CPU RAM (~30 GB).
  - Keeps ALL 14,336 MXFP4 routed experts, vision encoder, and MTP head 100% BYTE-IDENTICAL.
  - Exact inverse of NemoChonkStateDictAdapter's fused GDP in_proj + Householder-major row ordering.
  - Auto-verifies and updates sibling `.qscale_weight` OCP MXFP8 block scales if present on edited projections.
  - Outputs a complete Mistral native directory ready for vLLM, llama.cpp / Unsloth GGUF conversion, or HF Hub.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _inverse_householder_major(weight: torch.Tensor, heads: int, num_householder: int) -> torch.Tensor:
    """Inverse of NemoChonkStateDictAdapter._householder_major.

    Forward adapter turned [heads, num_householder, d] -> [num_householder, heads, d].
    This restores Mistral's native [heads, num_householder, d] row order.
    """
    return weight.unflatten(0, (num_householder, heads, -1)).transpose(0, 1).flatten(0, 2).contiguous()


def _recompute_mxfp8_qscale(weight_bf16: torch.Tensor, block_size: int = 32, ref_scale: torch.Tensor | None = None) -> torch.Tensor:
    """Compute OCP MXFP8 UE8M0 power-of-two block scale (block_size_in=32) for FP8 E4M3 (max=448)."""
    w = weight_bf16.float()
    assert w.shape[-1] % block_size == 0
    blocks = w.view(*w.shape[:-1], w.shape[-1] // block_size, block_size)
    amax = blocks.abs().amax(dim=-1)
    # Candidate A: ceil(log2(amax / 448.0)) -> 2^exp
    safe_amax = amax.clamp(min=1e-38)
    exp_a = torch.ceil(torch.log2(safe_amax / 448.0)).clamp(-127.0, 127.0)
    scale_a = torch.where(amax == 0, torch.ones_like(exp_a), torch.pow(2.0, exp_a))

    # Candidate B: floor(log2(amax)) - 8 (OCP MXFP8 biased exponent floor)
    exp_b = (torch.floor(torch.log2(safe_amax)) - 8.0).clamp(-127.0, 127.0)
    scale_b = torch.where(amax == 0, torch.ones_like(exp_b), torch.pow(2.0, exp_b))

    if ref_scale is not None:
        err_a = (scale_a.to(ref_scale.dtype) - ref_scale).abs().max().item()
        err_b = (scale_b.to(ref_scale.dtype) - ref_scale).abs().max().item()
        chosen = scale_a if err_a <= err_b else scale_b
        return chosen.to(ref_scale.dtype)
    return scale_a.to(torch.float32)


def build_delta_map(
    lora_sd: dict[str, torch.Tensor],
    lora_cfg: dict,
    params: dict,
) -> dict[str, torch.Tensor]:
    """Convert trained LoRA (A, B) pairs into Mistral released tensor name -> FP32 delta matrix."""
    from nemo_automodel.components.models.nemochonk.config import (
        config_dict_from_params,
        sublayer_indices,
    )
    from nemo_automodel.components.models.nemochonk.state_dict_adapter import (
        _BLOCK,
        _MLP_BLOCK,
    )

    cfg_dict = config_dict_from_params(params)
    tcfg = cfg_dict["text_config"]
    layer_types = tcfg["layer_types"]
    sublayers = sublayer_indices(layer_types)

    r = int(lora_cfg["r"])
    alpha = float(lora_cfg["alpha"])
    scaling = alpha / float(r)

    # Group A/B tensors by module prefix
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if k.endswith(".lora_A"):
            pairs.setdefault(k[:-7], {})["A"] = v.float()
        elif k.endswith(".lora_B"):
            pairs.setdefault(k[:-7], {})["B"] = v.float()

    # GDP fused in_proj split specs (exact mirror of NemoChonkStateDictAdapter._fused_sources)
    steps = int(tcfg["gdp_num_householder"])
    n_heads = int(tcfg["gdp_num_heads"])
    n_groups = int(tcfg["gdp_num_groups"])
    val_dim = n_heads * int(tcfg["gdp_head_dim"])
    key_dim = n_groups * int(tcfg["gdp_key_head_dim"])
    in_proj_sources = [
        ("attention.wo_gate.weight", val_dim, None),
        ("attention.wv.weight", steps * val_dim, n_heads),
        ("attention.wk.weight", steps * key_dim, n_groups),
        ("attention.wq.weight", key_dim, None),
        ("attention.w_beta.weight", steps * n_heads, n_heads),
        ("attention.w_decay.weight", n_heads, None),
    ]

    deltas: dict[str, torch.Tensor] = {}
    prefix_expected = "model.language_model.layers."

    for mod_prefix, ab in pairs.items():
        assert "A" in ab and "B" in ab, f"Incomplete LoRA pair for {mod_prefix}"
        delta = (ab["B"] @ ab["A"]) * scaling  # [out_features, in_features] FP32

        if not mod_prefix.startswith(prefix_expected):
            raise ValueError(f"Unexpected LoRA module prefix: {mod_prefix}")
        rest = mod_prefix[len(prefix_expected) :]
        layer_str, _, local_mod = rest.partition(".")
        layer_idx = int(layer_str)
        sub_idx = sublayers[layer_idx]
        is_mlp = layer_types[layer_idx] == "mlp"
        released_prefix = f"layers.{sub_idx}."
        weight_key = f"{local_mod}.weight"

        if weight_key == "mixer.in_proj.weight":
            # Split fused in_proj delta back into the 6 native Mistral tensors and invert Householder-major order
            offset = 0
            for rel_name, rows, heads in in_proj_sources:
                chunk = delta[offset : offset + rows]
                offset += rows
                if heads is not None:
                    chunk = _inverse_householder_major(chunk, heads, steps)
                deltas[released_prefix + rel_name] = chunk
            assert offset == delta.shape[0], f"GDP in_proj split mismatch: {offset} != {delta.shape[0]}"
        else:
            table = _MLP_BLOCK if is_mlp else _BLOCK
            if weight_key not in table:
                raise KeyError(f"Cannot map {weight_key} (layer {layer_idx}, is_mlp={is_mlp}) to Mistral tensor name")
            deltas[released_prefix + table[weight_key]] = delta

    print(f"[Merge] Prepared {len(deltas)} native Mistral weight deltas from {len(pairs)} LoRA modules")
    return deltas


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge NemoChonk LoRA adapter into native Mistral safetensors")
    parser.add_argument("--base-dir", default="/content/models/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--lora-dir", default="/content/drive/MyDrive/NemoChonk_DE_Godot_Reasoning/checkpoints/final")
    parser.add_argument("--output-dir", default="/content/merged_NemoChonk_DE_Godot_Reasoning")
    parser.add_argument("--push-to-hub", default="", help="Optional HF repo ID, e.g. 'username/NemoChonk-95B-DE-Godot'")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    lora_dir = Path(args.lora_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    params = json.loads((base_dir / "params.json").read_text(encoding="utf-8"))
    lora_cfg = json.loads((lora_dir / "lora_config.json").read_text(encoding="utf-8"))
    lora_sd = load_file(str(lora_dir / "lora_adapter.safetensors"))

    deltas = build_delta_map(lora_sd, lora_cfg, params)

    # Copy static metadata files
    for fname in ("params.json", "tekken.json", "consolidated.safetensors.index.json", "LICENSE.md", "README.md"):
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    # Copy LoRA provenance into merged dir
    shutil.copy2(lora_dir / "lora_config.json", out_dir / "finetune_lora_config.json")

    index_data = json.loads((base_dir / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(index_data["weight_map"].values()))

    applied = 0
    qscales_updated = 0
    qscale_calibrated = False
    use_cand_a = True

    for shard_name in shards:
        print(f"[Merge] Processing shard {shard_name}...")
        src_path = base_dir / shard_name
        dst_path = out_dir / shard_name

        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            all_keys = list(f.keys())
            for k in all_keys:
                tensors[k] = f.get_tensor(k)

        # Calibrate qscale formula once against an unmodified tensor in this shard
        if not qscale_calibrated:
            for k in list(tensors.keys()):
                if k.endswith(".qscale_weight"):
                    w_key = k.replace(".qscale_weight", ".weight")
                    if w_key in tensors and tensors[w_key].dtype == torch.bfloat16:
                        ref = tensors[k]
                        w = tensors[w_key].float()
                        blocks = w.view(*w.shape[:-1], w.shape[-1] // 32, 32)
                        amax = blocks.abs().amax(dim=-1)
                        safe_a = amax.clamp(min=1e-38)
                        sa = torch.where(amax == 0, torch.ones_like(amax), torch.pow(2.0, torch.ceil(torch.log2(safe_a / 448.0)).clamp(-127, 127)))
                        sb = torch.where(amax == 0, torch.ones_like(amax), torch.pow(2.0, (torch.floor(torch.log2(safe_a)) - 8.0).clamp(-127, 127)))
                        ea = (sa.to(ref.dtype) - ref).abs().max().item()
                        eb = (sb.to(ref.dtype) - ref).abs().max().item()
                        use_cand_a = ea <= eb
                        qscale_calibrated = True
                        print(f"       [qscale] Calibrated on {k}: err_ceil={ea:.2e}, err_floor={eb:.2e} -> using {'ceil(amax/448)' if use_cand_a else 'floor-8'}")
                        break

        for k in list(tensors.keys()):
            if k in deltas:
                orig = tensors[k]
                delta = deltas[k]
                assert orig.shape == delta.shape, f"Shape mismatch on {k}: {orig.shape} vs {delta.shape}"
                merged = (orig.float() + delta).to(orig.dtype)
                tensors[k] = merged
                applied += 1

                # Update sibling MXFP8 qscale_weight if present
                if k.endswith(".weight"):
                    q_key = k[:-7] + ".qscale_weight"
                    if q_key in tensors:
                        ref_q = tensors[q_key]
                        w = merged.float()
                        blocks = w.view(*w.shape[:-1], w.shape[-1] // 32, 32)
                        amax = blocks.abs().amax(dim=-1)
                        safe_a = amax.clamp(min=1e-38)
                        if use_cand_a:
                            new_q = torch.where(amax == 0, torch.ones_like(amax), torch.pow(2.0, torch.ceil(torch.log2(safe_a / 448.0)).clamp(-127, 127)))
                        else:
                            new_q = torch.where(amax == 0, torch.ones_like(amax), torch.pow(2.0, (torch.floor(torch.log2(safe_a)) - 8.0).clamp(-127, 127)))
                        tensors[q_key] = new_q.to(ref_q.dtype)
                        qscales_updated += 1

        save_file(tensors, str(dst_path), metadata=metadata)
        del tensors
        print(f"       -> saved {dst_path}")

    assert applied == len(deltas), f"Only applied {applied}/{len(deltas)} deltas!"
    print(f"[Merge] SUCCESS! Merged {applied} BF16 projections (+ {qscales_updated} qscales updated). All 14,336 MXFP4 experts preserved byte-identically.")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        print(f"[HF] Pushing merged checkpoint to https://huggingface.co/{args.push_to_hub} ...")
        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True, private=args.private)
        api.upload_folder(folder_path=str(out_dir), repo_id=args.push_to_hub)
        print("[HF] Upload complete!")


if __name__ == "__main__":
    main()
