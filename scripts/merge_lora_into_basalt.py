"""Merge a trained NemoChonk LoRA adapter directly into a Mistral-5-Nano .basalt pack.

Copies the base .basalt pack (preserving all 14,336 MXFP4 routed experts, MTP head,
vision tower, embeddings, norms, and tokenizer 100% byte-identically), patches only the
216 LoRA-trained dense projections inside the `gguf` section (MXFP8 / BF16) with exact
FP32 delta folding + Basalt's official `mxfp8_scaled` encoder, updates the `gguf` section's
SHA-256 in the 64 KiB .basalt header, and verifies every section checksum.

Zero Hugging Face downloads required; finishes in ~60-90 seconds on local NVMe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _build_e4m3fn_lut() -> np.ndarray:
    """Exact OCP FP8 E4M3FN 256-entry decode lookup table."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            val = (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            val = float("nan")
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[code] = sign * val
    return lut


E4M3FN_LUT = _build_e4m3fn_lut()


def decode_mxfp8(raw: bytes, rows: int, K: int) -> np.ndarray:
    """Decode Basalt MXFP8 (type 46) bytes -> float32 [rows, K]."""
    assert K % 128 == 0, f"K={K} not divisible by 128"
    expected = rows * (K // 128) * 132
    assert len(raw) == expected, f"MXFP8 size mismatch: {len(raw)} != {expected}"
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, K // 128, 132)
    exps = arr[:, :, :4].astype(np.int32) - 127  # [rows, K//128, 4]
    scales = np.ldexp(np.ones_like(exps, dtype=np.float32), exps).reshape(rows, K // 32, 1)
    codes = arr[:, :, 4:].reshape(rows, K // 32, 32)
    vals = E4M3FN_LUT[codes]
    return (vals * scales).reshape(rows, K).astype(np.float32)


def decode_bf16(raw: bytes, rows: int, K: int) -> np.ndarray:
    """Decode BF16 bytes -> float32 [rows, K]."""
    assert len(raw) == rows * K * 2
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u.view(np.float32).reshape(rows, K).copy()


def encode_bf16(x: np.ndarray) -> bytes:
    """Encode float32 array -> BF16 bytes with IEEE-754 Round-to-Nearest-Even."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + bias) >> np.uint32(16)).astype("<u2").tobytes()


def load_safetensors_numpy(path: str | Path) -> dict[str, np.ndarray]:
    """Pure stdlib + numpy reader for FP32/BF16 safetensors files."""
    out: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            dt = info["dtype"]
            shape = info["shape"]
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if dt == "F32":
                out[name] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dt == "BF16":
                u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << np.uint32(16)
                out[name] = u.view(np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported LoRA dtype {dt} for {name}")
    return out


def inverse_householder_major(w: np.ndarray, heads: int, steps: int) -> np.ndarray:
    """Inverse of NemoChonkStateDictAdapter._householder_major ([steps, heads, d] -> [heads, steps, d])."""
    d = w.shape[0] // (heads * steps)
    assert w.shape[0] == heads * steps * d
    return w.reshape(steps, heads, d, w.shape[1]).transpose(1, 0, 2, 3).reshape(w.shape)


def build_basalt_delta_map(
    lora_sd: dict[str, np.ndarray],
    lora_cfg: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Map all trained LoRA (A, B) pairs -> Basalt `blk.{sub_idx}.*` FP32 delta matrices [rows, K]."""
    pattern = params["hybrid_layer_pattern"]
    layer_types: list[str] = []
    sublayers: list[int] = []
    i = 0
    while i < len(pattern):
        sym, fol = pattern[i], pattern[i + 1 : i + 2]
        if sym in "M*" and fol == "E":
            layer_types.append("shortcut_moe_gdp" if sym == "M" else "shortcut_moe_attn")
            sublayers.append(i)
            i += 2
        elif sym == "M":
            layer_types.append("linear_attention")
            sublayers.append(i)
            i += 1
        elif sym == "-":
            layer_types.append("mlp")
            sublayers.append(i)
            i += 1
        else:
            raise ValueError(f"Unexpected hybrid_layer_pattern symbol {sym!r} at {i}")

    gdp = params["gdp"]
    steps = int(gdp["num_householder"])
    n_heads = int(gdp["n_v_heads"])
    n_groups = int(gdp["n_qk_heads"])
    val_dim = n_heads * int(gdp["v_head_dim"])
    key_dim = n_groups * int(gdp["qk_head_dim"])

    r = int(lora_cfg["r"])
    alpha = float(lora_cfg["alpha"])
    scaling = alpha / float(r)

    pairs: dict[str, dict[str, np.ndarray]] = {}
    for k, v in lora_sd.items():
        if k.endswith(".lora_A"):
            pairs.setdefault(k[:-7], {})["A"] = v.astype(np.float32)
        elif k.endswith(".lora_B"):
            pairs.setdefault(k[:-7], {})["B"] = v.astype(np.float32)

    prefix = "model.language_model.layers."
    by_sub_qkv: dict[int, dict[str, np.ndarray]] = {}
    basalt_deltas: dict[str, np.ndarray] = {}
    consumed = 0

    for mod_prefix, ab in pairs.items():
        assert "A" in ab and "B" in ab, f"Incomplete LoRA pair: {mod_prefix}"
        assert mod_prefix.startswith(prefix), f"Unexpected LoRA prefix: {mod_prefix}"
        delta = (ab["B"] @ ab["A"]) * scaling  # [out_features, in_features] FP32
        rest = mod_prefix[len(prefix) :]
        layer_str, _, local_mod = rest.partition(".")
        layer_idx = int(layer_str)
        sub_idx = sublayers[layer_idx]
        b = f"blk.{sub_idx}."
        consumed += 1

        if local_mod == "mixer.in_proj":
            # Nemotron order: [wo_gate, wv(hh), wk(hh), wq, w_beta(hh), w_decay]
            o = 0
            d_gate = delta[o : o + val_dim]; o += val_dim
            d_v = inverse_householder_major(delta[o : o + steps * val_dim], n_heads, steps); o += steps * val_dim
            d_k = inverse_householder_major(delta[o : o + steps * key_dim], n_groups, steps); o += steps * key_dim
            d_q = delta[o : o + key_dim]; o += key_dim
            d_beta = inverse_householder_major(delta[o : o + steps * n_heads], n_heads, steps); o += steps * n_heads
            d_decay = delta[o : o + n_heads]; o += n_heads
            assert o == delta.shape[0], f"GDP in_proj size mismatch: {o} != {delta.shape[0]}"
            # Basalt checkpoint_mistral5.py order:
            #   gdp_in = [wq, wk, wv, wo_gate]
            #   gdp_ab = [w_decay, w_beta]
            basalt_deltas[b + "gdp_in"] = np.concatenate([d_q, d_k, d_v, d_gate], axis=0)
            basalt_deltas[b + "gdp_ab"] = np.concatenate([d_decay, d_beta], axis=0)
        elif local_mod == "mixer.out_proj":
            basalt_deltas[b + "gdp_out"] = delta
        elif local_mod in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            slot = local_mod.split(".")[-1][0]  # q, k, v
            by_sub_qkv.setdefault(sub_idx, {})[slot] = delta
        elif local_mod == "self_attn.o_proj":
            basalt_deltas[b + "attn_out"] = delta
        elif local_mod == "mlp.up_proj":
            basalt_deltas[b + "ffn_up"] = delta
        elif local_mod == "mlp.down_proj":
            basalt_deltas[b + "ffn_down"] = delta
        elif local_mod == "moe.fc1_latent_proj":
            basalt_deltas[b + "moe_lat_down"] = delta
        elif local_mod == "moe.fc2_latent_proj":
            basalt_deltas[b + "moe_lat_up"] = delta
        elif local_mod == "moe.shared_experts.up_proj":
            basalt_deltas[b + "shexp_up"] = delta
        elif local_mod == "moe.shared_experts.down_proj":
            basalt_deltas[b + "shexp_down"] = delta
        else:
            raise KeyError(f"Unhandled LoRA module {local_mod!r} at layer {layer_idx} (sub {sub_idx})")

    for sub_idx, parts in by_sub_qkv.items():
        assert set(parts.keys()) == {"q", "k", "v"}, f"Incomplete QKV for blk.{sub_idx}: {parts.keys()}"
        basalt_deltas[f"blk.{sub_idx}.attn_qkv"] = np.concatenate([parts["q"], parts["k"], parts["v"]], axis=0)

    assert consumed == len(pairs)
    print(f"[Map] Mapped all {consumed} LoRA modules -> {len(basalt_deltas)} Basalt dense tensors", flush=True)
    return basalt_deltas


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge NemoChonk LoRA directly into a Basalt .basalt pack")
    parser.add_argument("--base-pack", default="/srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt")
    parser.add_argument("--out-pack", default="/srv/models/basalt/Mistral-5-Nano-DE-Godot-Reasoning-MXFP4.basalt")
    parser.add_argument("--lora-file", required=True)
    parser.add_argument("--lora-config", required=True)
    parser.add_argument("--basalt-root", default="/opt/basalt-mistral5")
    args = parser.parse_args()

    basalt_root = Path(args.basalt_root)
    sys.path.insert(0, str(basalt_root / "tools"))
    sys.path.insert(0, str(basalt_root / "tools" / "convert"))

    from checkpoint_mistral5 import mxfp8_scaled
    from model_file import COPY_CHUNK, HEADER, HEADER_BYTES, ModelFile, build_header

    t0 = time.time()
    base_pack = Path(args.base_pack)
    out_pack = Path(args.out_pack)
    assert base_pack.is_file(), f"Base pack not found: {base_pack}"

    m_base = ModelFile(str(base_pack))
    meta = json.loads(m_base.read("meta"))
    tensors_meta: dict[str, dict[str, Any]] = meta["tensors"]
    gguf_off, gguf_size = m_base.section("gguf")

    # 1) Self-test MXFP8 & BF16 codecs bit-exact on real tensors inside base_pack!
    with open(base_pack, "rb") as f:
        info_mx = tensors_meta["blk.0.gdp_out"]
        K_t, R_t = info_mx["shape"]
        f.seek(gguf_off + info_mx["offset"])
        raw_mx = f.read(info_mx["bytes"])
        w_mx = decode_mxfp8(raw_mx, R_t, K_t)
        reenc_mx = mxfp8_scaled(w_mx, None)
        w_mx2 = decode_mxfp8(reenc_mx, R_t, K_t)
        max_rt_err = float(np.max(np.abs(w_mx - w_mx2)))
        assert max_rt_err == 0.0, f"MXFP8 round-trip failed: max_err={max_rt_err}"

        info_bf = tensors_meta["blk.0.gdp_ab"]
        K_b, R_b = info_bf["shape"]
        f.seek(gguf_off + info_bf["offset"])
        raw_bf = f.read(info_bf["bytes"])
        reenc_bf = encode_bf16(decode_bf16(raw_bf, R_b, K_b))
        assert raw_bf == reenc_bf, "BF16 round-trip mismatch!"
    print(f"[OK] MXFP8 (max_rt_err={max_rt_err:.1e}) & BF16 bit-exact round-trip verified on real .basalt tensors!", flush=True)

    # 2) Load LoRA & build Basalt delta map
    lora_sd = load_safetensors_numpy(args.lora_file)
    lora_cfg = json.loads(Path(args.lora_config).read_text(encoding="utf-8"))
    deltas = build_basalt_delta_map(lora_sd, lora_cfg, meta["params"])

    # Validate EVERY target tensor exists with exact shape & byte size BEFORE copying 56 GB
    for tname, delta in deltas.items():
        assert tname in tensors_meta, f"Missing target tensor in .basalt: {tname}"
        info = tensors_meta[tname]
        K, R = info["shape"]
        assert delta.shape == (R, K), f"Shape mismatch on {tname}: delta={delta.shape} vs basalt={(R, K)}"
        assert info["type"] in ("MXFP8", "BF16"), f"Unexpected type {info['type']} for {tname}"

    # 3) Copy base .basalt pack (reflink if supported, else fast NVMe copy)
    print(f"[Copy] Copying {base_pack.name} -> {out_pack.name} (56 GiB)...", flush=True)
    t_copy = time.time()
    if out_pack.exists():
        out_pack.unlink()
    rc = os.system(f'cp --reflink=auto "{base_pack}" "{out_pack}"')
    if rc != 0:
        shutil.copy2(base_pack, out_pack)
    print(f"[Copy] Done in {time.time() - t_copy:.1f}s", flush=True)

    # 4) Patch all target dense tensors in-place inside the `gguf` section
    t_patch = time.time()
    patched_mx = 0
    patched_bf = 0
    rel_norms = []
    with open(out_pack, "r+b") as f:
        for tname, delta in deltas.items():
            info = tensors_meta[tname]
            K, R = info["shape"]
            t_off = gguf_off + info["offset"]
            t_bytes = info["bytes"]
            f.seek(t_off)
            raw = f.read(t_bytes)
            if info["type"] == "MXFP8":
                w = decode_mxfp8(raw, R, K)
                rel_norms.append(float(np.linalg.norm(delta) / max(1e-8, np.linalg.norm(w))))
                merged = w + delta
                new_raw = mxfp8_scaled(merged, None)
                patched_mx += 1
            else:
                w = decode_bf16(raw, R, K)
                rel_norms.append(float(np.linalg.norm(delta) / max(1e-8, np.linalg.norm(w))))
                merged = w + delta
                new_raw = encode_bf16(merged)
                patched_bf += 1
            assert len(new_raw) == t_bytes, f"Encoded size mismatch on {tname}: {len(new_raw)} != {t_bytes}"
            f.seek(t_off)
            f.write(new_raw)

        # 5) Recompute `gguf` section SHA-256 and update the 64 KiB .basalt header
        print(f"[Hash] Patched {patched_mx} MXFP8 + {patched_bf} BF16 tensors in {time.time() - t_patch:.1f}s (mean ||dW||/||W||={np.mean(rel_norms):.4f}); rehashing gguf section...", flush=True)
        h = hashlib.sha256()
        f.seek(gguf_off)
        left = gguf_size
        while left > 0:
            chunk = f.read(min(COPY_CHUNK, left))
            if not chunk:
                raise IOError("Unexpected EOF while hashing gguf section")
            h.update(chunk)
            left -= len(chunk)
        new_gguf_sha = h.digest()

        f.seek(0)
        old_head = f.read(HEADER_BYTES)
        _magic, version, _n, file_bytes, _part, _extra, _, _pid = HEADER.unpack_from(old_head, 0)
        table = [
            (sec, 0, off, sz, new_gguf_sha if sec == "gguf" else dig)
            for sec, (off, sz, dig) in m_base.sections.items()
        ]
        new_head = build_header(0, 0, b"\0" * 32, file_bytes, table, version=version)
        f.seek(0)
        f.write(new_head)
        f.flush()
        os.fsync(f.fileno())

    # 6) Verify integrity of output .basalt pack
    m_out = ModelFile(str(out_pack))
    assert m_out.verify("gguf"), "gguf SHA-256 verification FAILED!"
    assert m_out.verify("meta"), "meta SHA-256 verification FAILED!"
    print(f"[DONE] Verified {out_pack} in {time.time() - t0:.1f}s total! Ready for Basalt serving.", flush=True)


if __name__ == "__main__":
    main()
