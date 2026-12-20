"""High-throughput MXFP4-resident MoE routed experts for single-GPU NemoChonk LoRA training.

Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) stores its 14,336 routed experts
(28 MoE layers x 512 experts) in packed OCP MXFP4 (~47.92 GB total). Stock NeMo AutoModel
unpacks them into BF16 (~180.4 GB), which exceeds any single GPU's VRAM.

This module keeps all frozen routed experts packed in native MXFP4 (resident in GPU VRAM
on 80-96 GB GPUs, or partially in pinned CPU RAM on 40 GB GPUs) and uses a fused Triton
gather+dequant kernel (uint8 MXFP4 + uint8 E8M0 -> BF16 directly in registers via packed
int32 stores, zero intermediate int64/fp32 tensors) paired with torch._grouped_mm, with
exact analytical gradients to both input activations and router weights.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

MXFP4_BLOCK_SIZE = 32

# OCP FP4 E2M1 decode table: low 3 bits = magnitude, bit 3 = sign.
_FP4_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_FP4_BYTE_TABLE = torch.stack(
    [
        _FP4_E2M1_TABLE[torch.arange(256) & 0x0F],
        _FP4_E2M1_TABLE[(torch.arange(256) >> 4) & 0x0F],
    ],
    dim=-1,
)  # [256, 2]

_BYTE_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}
_GROUPED_MM_AVAILABLE: bool | None = None
_TRITON_DEQUANT_OK: bool | None = None


def _get_byte_table(device: torch.device) -> torch.Tensor:
    tbl = _BYTE_TABLE_CACHE.get(device)
    if tbl is None:
        tbl = _FP4_BYTE_TABLE.to(device=device, non_blocking=True)
        _BYTE_TABLE_CACHE[device] = tbl
    return tbl


def decode_e8m0_scales(scales_u8: torch.Tensor) -> torch.Tensor:
    """Decode raw uint8 OCP E8M0 exponents to float32 powers of two (2^(e - 127))."""
    if hasattr(torch, "float8_e8m0fnu"):
        return scales_u8.view(torch.float8_e8m0fnu).to(torch.float32)
    e = scales_u8.to(torch.int32)
    bits = torch.where(e == 0, torch.tensor(0x00400000, dtype=torch.int32, device=e.device), e << 23)
    return bits.view(torch.float32)


def dequantize_mxfp4_u8(packed_u8: torch.Tensor, scales_u8: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Reference PyTorch dequantizer: packed uint8 [..., K//2] + uint8 E8M0 scales [..., K//32] -> [..., K]."""
    table = _get_byte_table(packed_u8.device)
    fp4_vals = table[packed_u8.long()].flatten(-2)  # [..., K] float32
    scale_f32 = decode_e8m0_scales(scales_u8)  # [..., K // 32] float32
    blocked = fp4_vals.view(*fp4_vals.shape[:-1], scale_f32.shape[-1], MXFP4_BLOCK_SIZE)
    return (blocked * scale_f32.unsqueeze(-1)).reshape(*fp4_vals.shape).to(dtype)


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_gather_dequant_mxfp4_bf16_kernel(
        w_packed_ptr,
        w_scale_ptr,
        active_ids_ptr,
        out_i32_ptr,
        M: tl.constexpr,
        K_half: tl.constexpr,
        stride_pe: tl.constexpr,
        stride_pm: tl.constexpr,
        stride_se: tl.constexpr,
        stride_sm: tl.constexpr,
        stride_oe: tl.constexpr,
        stride_om: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_KH: tl.constexpr,
    ):
        pid_e = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1)
        pid_k = tl.program_id(2)

        e_src = tl.load(active_ids_ptr + pid_e).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_kh = pid_k * BLOCK_KH + tl.arange(0, BLOCK_KH)
        mask_2d = (offs_m[:, None] < M) & (offs_kh[None, :] < K_half)

        offs_m64 = offs_m[:, None].to(tl.int64)
        offs_kh64 = offs_kh[None, :].to(tl.int64)

        # Load packed uint8 [BLOCK_M, BLOCK_KH] (2 FP4 nibbles per byte)
        p_ptrs = w_packed_ptr + e_src * stride_pe + offs_m64 * stride_pm + offs_kh64
        packed = tl.load(p_ptrs, mask=mask_2d, other=0).to(tl.int32)

        # Load E8M0 scale uint8 (1 scale per 16 packed bytes = 32 output elements)
        offs_sb64 = (offs_kh >> 4)[None, :].to(tl.int64)
        s_ptrs = w_scale_ptr + e_src * stride_se + offs_m64 * stride_sm + offs_sb64
        s_u8 = tl.load(s_ptrs, mask=mask_2d, other=127).to(tl.int32)
        scale_bits = tl.where(s_u8 == 0, 0x00400000, s_u8 << 23)
        scale_f32 = scale_bits.to(tl.float32, bitcast=True)

        # Low nibble (even K index) -> IEEE-754 float32 -> scaled bfloat16
        lo = packed & 0xF
        lo_mag = lo & 7
        lo_exp = tl.where(lo_mag == 1, 126, 126 + (lo_mag >> 1))
        lo_mant = tl.where(lo_mag <= 1, 0, (lo_mag & 1) << 22)
        lo_bits = tl.where(lo_mag == 0, 0, ((lo & 8) << 28) | (lo_exp << 23) | lo_mant)
        lo_bf16 = (lo_bits.to(tl.float32, bitcast=True) * scale_f32).to(tl.bfloat16)

        # High nibble (odd K index) -> IEEE-754 float32 -> scaled bfloat16
        hi = (packed >> 4) & 0xF
        hi_mag = hi & 7
        hi_exp = tl.where(hi_mag == 1, 126, 126 + (hi_mag >> 1))
        hi_mant = tl.where(hi_mag <= 1, 0, (hi_mag & 1) << 22)
        hi_bits = tl.where(hi_mag == 0, 0, ((hi & 8) << 28) | (hi_exp << 23) | hi_mant)
        hi_bf16 = (hi_bits.to(tl.float32, bitcast=True) * scale_f32).to(tl.bfloat16)

        # Pack adjacent (lo_bf16, hi_bf16) into a single coalesced int32 store (little-endian)
        lo_u16 = lo_bf16.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        hi_u16 = hi_bf16.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        packed_out = lo_u16 | (hi_u16 << 16)

        o_ptrs = out_i32_ptr + pid_e * stride_oe + offs_m64 * stride_om + offs_kh64
        tl.store(o_ptrs, packed_out, mask=mask_2d)


def _triton_gather_dequant_mxfp4_bf16(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    active_ids_i32: torch.Tensor,
) -> torch.Tensor:
    """Launch fused Triton gather+dequant kernel: [E, M, K//2] + [E, M, K//32] -> [E_act, M, K] bf16."""
    e_act = int(active_ids_i32.shape[0])
    M = int(w_packed.shape[1])
    K_half = int(w_packed.shape[2])
    K = K_half * 2

    out = torch.empty((e_act, M, K), device=w_packed.device, dtype=torch.bfloat16)
    out_i32 = out.view(torch.int32)

    BLOCK_M = 16
    BLOCK_KH = 128 if K_half >= 128 else (64 if K_half >= 64 else 32)
    grid = (e_act, triton.cdiv(M, BLOCK_M), triton.cdiv(K_half, BLOCK_KH))

    _triton_gather_dequant_mxfp4_bf16_kernel[grid](
        w_packed,
        w_scale,
        active_ids_i32,
        out_i32,
        M=M,
        K_half=K_half,
        stride_pe=w_packed.stride(0),
        stride_pm=w_packed.stride(1),
        stride_se=w_scale.stride(0),
        stride_sm=w_scale.stride(1),
        stride_oe=out_i32.stride(0),
        stride_om=out_i32.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_KH=BLOCK_KH,
        num_warps=4,
    )
    return out


def probe_triton_mxfp4(device: torch.device) -> bool:
    """Verify bit-exactness of the fused Triton MXFP4 gather+dequant kernel on this CUDA device."""
    global _TRITON_DEQUANT_OK
    if _TRITON_DEQUANT_OK is not None:
        return _TRITON_DEQUANT_OK
    if not _TRITON_AVAILABLE or device.type != "cuda":
        _TRITON_DEQUANT_OK = False
        return False
    try:
        gen = torch.Generator(device="cpu").manual_seed(123)
        # Test all 256 byte values and edge E8M0 scales (including 0 -> 2^-127)
        w_p = torch.randint(0, 256, (8, 32, 384), dtype=torch.uint8, generator=gen).to(device)
        w_p[0, 0, :256] = torch.arange(256, dtype=torch.uint8, device=device)
        w_s = torch.randint(115, 130, (8, 32, 24), dtype=torch.uint8, generator=gen).to(device)
        w_s[0, 0, 0] = 0
        ids = torch.tensor([5, 0, 7, 2], dtype=torch.int32, device=device)
        out_triton = _triton_gather_dequant_mxfp4_bf16(w_p, w_s, ids)
        out_ref = dequantize_mxfp4_u8(w_p.index_select(0, ids.long()), w_s.index_select(0, ids.long()), torch.bfloat16)
        exact = bool(torch.equal(out_triton, out_ref))
        if not exact:
            max_diff = (out_triton.float() - out_ref.float()).abs().max().item()
            print(f"[Warn] Triton MXFP4 dequant mismatch (max_diff={max_diff:.3e}); falling back to PyTorch eager.")
        _TRITON_DEQUANT_OK = exact
    except Exception as e:
        print(f"[Warn] Triton MXFP4 dequant probe failed ({e}); falling back to PyTorch eager.")
        _TRITON_DEQUANT_OK = False
    return _TRITON_DEQUANT_OK


def gather_dequantize_mxfp4(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    active_ids_i32: torch.Tensor,
    dtype: torch.dtype,
    target_device: torch.device,
) -> torch.Tensor:
    """Gather selected experts and dequantize MXFP4 -> target_device dtype (fused Triton on CUDA BF16)."""
    use_triton = (dtype == torch.bfloat16) and (target_device.type == "cuda") and probe_triton_mxfp4(target_device)
    if w_packed.device == target_device:
        if use_triton:
            return _triton_gather_dequant_mxfp4_bf16(w_packed, w_scale, active_ids_i32)
        idx_l = active_ids_i32.long()
        return dequantize_mxfp4_u8(w_packed.index_select(0, idx_l), w_scale.index_select(0, idx_l), dtype)

    # Offloaded (CPU pinned) fallback: copy packed bytes to GPU first, then run Triton dequant
    idx_src = active_ids_i32.to(device=w_packed.device, dtype=torch.long)
    wp_dev = w_packed.index_select(0, idx_src).to(device=target_device, non_blocking=True)
    ws_dev = w_scale.index_select(0, idx_src).to(device=target_device, non_blocking=True)
    if use_triton:
        seq_ids = torch.arange(wp_dev.shape[0], device=target_device, dtype=torch.int32)
        return _triton_gather_dequant_mxfp4_bf16(wp_dev, ws_dev, seq_ids)
    return dequantize_mxfp4_u8(wp_dev, ws_dev, dtype)


def probe_grouped_mm(device: torch.device) -> bool:
    """Test whether torch._grouped_mm works cleanly on this CUDA device with BF16 variable group sizes."""
    global _GROUPED_MM_AVAILABLE
    if _GROUPED_MM_AVAILABLE is not None:
        return _GROUPED_MM_AVAILABLE
    if device.type != "cuda" or not hasattr(torch, "_grouped_mm"):
        _GROUPED_MM_AVAILABLE = False
        return False
    try:
        x = torch.randn(7, 64, device=device, dtype=torch.bfloat16)
        w = torch.randn(3, 128, 64, device=device, dtype=torch.bfloat16)
        offs = torch.tensor([1, 3, 7], device=device, dtype=torch.int32)
        out_gmm = torch._grouped_mm(x, w.transpose(-2, -1), offs=offs)
        out_ref = torch.cat(
            [
                F.linear(x[0:1], w[0]),
                F.linear(x[1:3], w[1]),
                F.linear(x[3:7], w[2]),
            ],
            dim=0,
        )
        max_err = (out_gmm - out_ref).abs().max().item()
        _GROUPED_MM_AVAILABLE = max_err < 0.05
    except Exception:
        _GROUPED_MM_AVAILABLE = False
    return _GROUPED_MM_AVAILABLE


def _chunked_matmul(
    x: torch.Tensor,
    w: torch.Tensor,
    offs_i32: torch.Tensor,
    local_bounds: list[tuple[int, int]] | None,
    transpose_w: bool,
    use_gmm: bool,
) -> torch.Tensor:
    """Compute per-expert matrix product for a chunk of active experts.

    x: [M_chunk, in_dim]
    w: [E_act, out_dim, in_dim] if transpose_w else [E_act, in_dim, out_dim]
    """
    if use_gmm and x.is_cuda:
        mat2 = w.transpose(-2, -1) if transpose_w else w
        return torch._grouped_mm(x.contiguous(), mat2, offs=offs_i32)

    assert local_bounds is not None
    out_dim = w.shape[1] if transpose_w else w.shape[2]
    out = torch.empty((x.shape[0], out_dim), device=x.device, dtype=x.dtype)
    for i, (lo, hi) in enumerate(local_bounds):
        if transpose_w:
            out[lo:hi] = F.linear(x[lo:hi], w[i])
        else:
            out[lo:hi] = torch.matmul(x[lo:hi], w[i])
    return out


class MXFP4RoutedExpertsFn(torch.autograd.Function):
    """Differentiable chunked MXFP4 routed-expert MoE pass with zero BF16 weight retention.

    Matches Nemotron4MoE exactly:
      u = x @ w1.T
      a = (relu(clamp * tanh(u / clamp)) ** 2 * prob).to(x.dtype)
      y = a @ w2.T
      sum over top-k experts in FP32 -> cast to x.dtype.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        token_mask: torch.Tensor,
        w1_packed: torch.Tensor,
        w1_scale: torch.Tensor,
        w2_packed: torch.Tensor,
        w2_scale: torch.Tensor,
        clamp_value: float,
        chunk_size: int,
    ) -> torch.Tensor:
        device = x.device
        dtype = x.dtype
        num_tokens, dim = x.shape
        num_experts = w1_packed.shape[0]
        use_gmm = probe_grouped_mm(device)

        valid_tokens = token_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid_tokens.numel() == 0:
            ctx.empty = True
            ctx.save_for_backward(x, weights)
            return torch.zeros_like(x)

        topk = indices.shape[1]
        v_indices = indices[valid_tokens]  # [N_v, topk]
        v_weights = weights[valid_tokens].float()  # [N_v, topk]
        flat_exp = v_indices.reshape(-1)
        flat_probs = v_weights.reshape(-1)
        flat_tok = valid_tokens.unsqueeze(1).expand(-1, topk).reshape(-1)

        order = torch.argsort(flat_exp, stable=False)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_probs = flat_probs[order]

        counts = torch.bincount(sorted_exp, minlength=num_experts)
        offsets = torch.zeros(num_experts + 1, dtype=torch.int64, device=device)
        offsets[1:] = counts.cumsum(0)

        # Build compact chunk descriptors once (reused identically in backward!)
        # For chunk_size=256 and num_experts=512 this loop runs only 2 times!
        chunk_edges = list(range(0, num_experts, chunk_size)) + [num_experts]
        edge_offsets = offsets[torch.tensor(chunk_edges, dtype=torch.long, device=device)].tolist()

        chunks_meta: list[tuple[int, int, torch.Tensor, torch.Tensor, list[tuple[int, int]] | None]] = []
        out_fp32 = torch.zeros((num_tokens, dim), device=device, dtype=torch.float32)

        for ci in range(len(chunk_edges) - 1):
            tok_lo, tok_hi = edge_offsets[ci], edge_offsets[ci + 1]
            if tok_lo == tok_hi:
                continue
            c_start, c_end = chunk_edges[ci], chunk_edges[ci + 1]
            c_counts = counts[c_start:c_end]
            nz = c_counts.nonzero(as_tuple=False).squeeze(-1)
            active_ids = (nz + c_start).to(torch.int32)
            active_counts = c_counts[nz]
            offs_i32 = active_counts.cumsum(0, dtype=torch.int32)

            local_bounds: list[tuple[int, int]] | None = None
            if not (use_gmm and device.type == "cuda"):
                cnt_list = active_counts.tolist()
                local_bounds = []
                cur = 0
                for c in cnt_list:
                    local_bounds.append((cur, cur + c))
                    cur += c

            chunks_meta.append((tok_lo, tok_hi, active_ids, offs_i32, local_bounds))

            tok_slice = sorted_tok[tok_lo:tok_hi]
            x_chunk = x[tok_slice]
            p_chunk = sorted_probs[tok_lo:tok_hi].unsqueeze(-1)

            # Dequantize w1, compute u & activation, immediately free w1 before dequantizing w2
            w1 = gather_dequantize_mxfp4(w1_packed, w1_scale, active_ids, dtype, device)
            u = _chunked_matmul(x_chunk, w1, offs_i32, local_bounds, transpose_w=True, use_gmm=use_gmm)
            del w1

            clamped = clamp_value * torch.tanh(u.float() / clamp_value)
            act = (torch.square(F.relu(clamped)) * p_chunk).to(dtype)
            del u, clamped

            w2 = gather_dequantize_mxfp4(w2_packed, w2_scale, active_ids, dtype, device)
            y = _chunked_matmul(act, w2, offs_i32, local_bounds, transpose_w=True, use_gmm=use_gmm)
            del w2, act

            out_fp32.index_add_(0, tok_slice, y.float())
            del y

        ctx.empty = False
        ctx.clamp_value = clamp_value
        ctx.topk = topk
        ctx.use_gmm = use_gmm
        ctx.chunks_meta = chunks_meta
        ctx.save_for_backward(
            x,
            weights,
            valid_tokens,
            order,
            sorted_tok,
            sorted_probs,
            w1_packed,
            w1_scale,
            w2_packed,
            w2_scale,
        )
        return out_fp32.to(dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            x, weights = ctx.saved_tensors
            return (
                torch.zeros_like(x),
                torch.zeros_like(weights),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        (
            x,
            weights,
            valid_tokens,
            order,
            sorted_tok,
            sorted_probs,
            w1_packed,
            w1_scale,
            w2_packed,
            w2_scale,
        ) = ctx.saved_tensors

        device = x.device
        dtype = x.dtype
        clamp_value = ctx.clamp_value
        topk = ctx.topk
        use_gmm = ctx.use_gmm
        chunks_meta = ctx.chunks_meta

        grad_out_cast = grad_out.to(dtype).contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]

        grad_x_fp32 = torch.zeros_like(x, dtype=torch.float32) if need_dx else None
        grad_sorted_probs = torch.zeros_like(sorted_probs, dtype=torch.float32) if need_dw else None

        for tok_lo, tok_hi, active_ids, offs_i32, local_bounds in chunks_meta:
            tok_slice = sorted_tok[tok_lo:tok_hi]
            x_chunk = x[tok_slice]
            p_chunk = sorted_probs[tok_lo:tok_hi].unsqueeze(-1)
            go_chunk = grad_out_cast[tok_slice]

            # 1) Dequantize w2 first -> grad_act = grad_out @ w2, then free w2 immediately
            w2 = gather_dequantize_mxfp4(w2_packed, w2_scale, active_ids, dtype, device)
            grad_act = _chunked_matmul(go_chunk, w2, offs_i32, local_bounds, transpose_w=False, use_gmm=use_gmm)
            del w2
            grad_act_f32 = grad_act.float()
            del grad_act

            # 2) Dequantize w1 once -> recompute u = x @ w1.T AND compute grad_x = grad_u @ w1!
            w1 = gather_dequantize_mxfp4(w1_packed, w1_scale, active_ids, dtype, device)
            u = _chunked_matmul(x_chunk, w1, offs_i32, local_bounds, transpose_w=True, use_gmm=use_gmm)
            t = torch.tanh(u.float() / clamp_value)
            r = F.relu(clamp_value * t)
            g = r * r
            del u

            if need_dw:
                grad_sorted_probs[tok_lo:tok_hi] = (grad_act_f32 * g).sum(dim=-1)

            if need_dx:
                # d/du [p * relu(c * tanh(u/c))^2] = p * 2 * relu(c * tanh(u/c)) * (1 - tanh(u/c)^2)
                grad_u = (grad_act_f32 * p_chunk * (2.0 * r) * (1.0 - t * t)).to(dtype)
                grad_x_chunk = _chunked_matmul(grad_u, w1, offs_i32, local_bounds, transpose_w=False, use_gmm=use_gmm)
                grad_x_fp32.index_add_(0, tok_slice, grad_x_chunk.float())
                del grad_u, grad_x_chunk

            del w1, t, r, g, grad_act_f32

        grad_x = grad_x_fp32.to(dtype) if need_dx else None
        grad_weights = None
        if need_dw:
            grad_flat = torch.empty_like(grad_sorted_probs)
            grad_flat.scatter_(0, order, grad_sorted_probs)
            grad_weights = torch.zeros_like(weights, dtype=torch.float32)
            grad_weights[valid_tokens] = grad_flat.view(valid_tokens.numel(), topk)
            grad_weights = grad_weights.to(weights.dtype)

        return grad_x, grad_weights, None, None, None, None, None, None, None, None


class MXFP4ResidentExperts(nn.Module):
    """Drop-in replacement for GroupedExperts inside Nemotron4MoE using packed MXFP4 buffers."""

    _mxfp4_resident = True

    def __init__(
        self,
        num_experts: int,
        latent_dim: int,
        expert_hidden_dim: int,
        clamp_value: float = 16.0,
        chunk_size: int = 256,
        storage_device: torch.device | str = "cuda",
        pin_cpu: bool = True,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.latent_dim = latent_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.clamp_value = float(clamp_value)
        self.chunk_size = int(chunk_size)
        dev = torch.device(storage_device)
        use_pin = pin_cpu and dev.type == "cpu" and torch.cuda.is_available()

        def _alloc(shape: tuple[int, ...]) -> torch.Tensor:
            t = torch.empty(shape, dtype=torch.uint8, device=dev)
            return t.pin_memory() if use_pin else t

        # w1: [E, expert_hidden_dim, latent_dim] packed along latent_dim
        self.register_buffer("w1_packed", _alloc((num_experts, expert_hidden_dim, latent_dim // 2)), persistent=False)
        self.register_buffer(
            "w1_scale", _alloc((num_experts, expert_hidden_dim, latent_dim // MXFP4_BLOCK_SIZE)), persistent=False
        )
        # w2: [E, latent_dim, expert_hidden_dim] packed along expert_hidden_dim
        self.register_buffer("w2_packed", _alloc((num_experts, latent_dim, expert_hidden_dim // 2)), persistent=False)
        self.register_buffer(
            "w2_scale", _alloc((num_experts, latent_dim, expert_hidden_dim // MXFP4_BLOCK_SIZE)), persistent=False
        )

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output=None,
        per_expert_output=None,
    ) -> torch.Tensor:
        del post_expert_output, per_expert_output
        return MXFP4RoutedExpertsFn.apply(
            x,
            weights,
            indices,
            token_mask,
            self.w1_packed,
            self.w1_scale,
            self.w2_packed,
            self.w2_scale,
            self.clamp_value,
            self.chunk_size,
        )


def self_test_mxfp4_experts(device: str | torch.device | None = None) -> None:
    """Verify Triton MXFP4 bit-exactness + MXFP4RoutedExpertsFn forward/backward match PyTorch reference."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    torch.manual_seed(42)

    triton_ok = probe_triton_mxfp4(dev)
    gmm_ok = probe_grouped_mm(dev)

    E, dim, inter, N, topk, clamp_val = 12, 64, 128, 9, 3, 16.0
    exp = MXFP4ResidentExperts(E, dim, inter, clamp_value=clamp_val, chunk_size=4, storage_device=dev, pin_cpu=False)
    exp.w1_packed.copy_(torch.randint(0, 256, exp.w1_packed.shape, dtype=torch.uint8, device=dev))
    exp.w1_scale.copy_(torch.randint(118, 124, exp.w1_scale.shape, dtype=torch.uint8, device=dev))
    exp.w2_packed.copy_(torch.randint(0, 256, exp.w2_packed.shape, dtype=torch.uint8, device=dev))
    exp.w2_scale.copy_(torch.randint(118, 124, exp.w2_scale.shape, dtype=torch.uint8, device=dev))

    x_base = torch.randn(N, dim, device=dev, dtype=dtype) * 0.2
    w_base = torch.softmax(torch.randn(N, topk, device=dev, dtype=torch.float32), dim=-1) * 3.16
    indices = torch.stack([torch.randperm(E, device=dev)[:topk] for _ in range(N)], dim=0)
    mask = torch.ones(N, dtype=torch.bool, device=dev)
    mask[-1] = False

    # Custom MXFP4 forward + backward
    x1 = x_base.clone().detach().requires_grad_(True)
    w1_r = w_base.clone().detach().requires_grad_(True)
    y1 = exp(x1, mask, w1_r, indices)
    grad_out = torch.randn_like(y1)
    y1.backward(grad_out)

    # Naive reference using full dequantized weights + PyTorch autograd
    W1 = dequantize_mxfp4_u8(exp.w1_packed, exp.w1_scale, dtype)
    W2 = dequantize_mxfp4_u8(exp.w2_packed, exp.w2_scale, dtype)
    x2 = x_base.clone().detach().requires_grad_(True)
    w2_r = w_base.clone().detach().requires_grad_(True)
    out_ref = torch.zeros(N, dim, device=dev, dtype=torch.float32)
    for t in range(N):
        if not mask[t]:
            continue
        for k in range(topk):
            e = int(indices[t, k].item())
            u = F.linear(x2[t : t + 1], W1[e])
            clamped = clamp_val * torch.tanh(u.float() / clamp_val)
            a = (torch.square(F.relu(clamped)) * w2_r[t, k]).to(dtype)
            out_ref[t : t + 1] = out_ref[t : t + 1] + F.linear(a, W2[e]).float()
    y2 = out_ref.to(dtype)
    y2.backward(grad_out)

    rel_tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    rel_y = ((y1 - y2).abs().max() / y2.abs().max().clamp_min(1e-6)).item()
    rel_dx = ((x1.grad - x2.grad).abs().max() / x2.grad.abs().max().clamp_min(1e-6)).item()
    rel_dw = ((w1_r.grad - w2_r.grad).abs().max() / w2_r.grad.abs().max().clamp_min(1e-6)).item()
    assert rel_y < rel_tol, f"Forward rel mismatch: {rel_y}"
    assert rel_dx < rel_tol, f"grad_x rel mismatch: {rel_dx}"
    assert rel_dw < rel_tol, f"grad_weights rel mismatch: {rel_dw}"

    bench_str = ""
    if dev.type == "cuda":
        # Quick realistic 1-layer (256-expert chunk) dequant benchmark
        wp_b = torch.randint(0, 256, (256, 4096, 384), dtype=torch.uint8, device=dev)
        ws_b = torch.randint(118, 124, (256, 4096, 24), dtype=torch.uint8, device=dev)
        ids_b = torch.arange(256, dtype=torch.int32, device=dev)
        _ = gather_dequantize_mxfp4(wp_b, ws_b, ids_b, torch.bfloat16, dev)  # warmup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(4):
            _ = gather_dequantize_mxfp4(wp_b, ws_b, ids_b, torch.bfloat16, dev)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 4.0
        bench_str = f" | dequant_256x4096x768={ms:.2f}ms"
        del wp_b, ws_b, ids_b
        torch.cuda.empty_cache()

    print(
        f"[OK] MXFP4ResidentExperts self-test passed on {dev} ({dtype}, triton={triton_ok}, grouped_mm={gmm_ok}): "
        f"rel_y={rel_y:.2e}, rel_dx={rel_dx:.2e}, rel_dw={rel_dw:.2e}{bench_str}"
    )


if __name__ == "__main__":
    self_test_mxfp4_experts()
