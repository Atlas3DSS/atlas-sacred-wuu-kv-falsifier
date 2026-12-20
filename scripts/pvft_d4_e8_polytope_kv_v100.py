#!/usr/bin/env python3
"""KV-cache polytope, lattice, PVQ, and cube-map falsifier for Qwen3.5-4B.

Implements the pre-registered ``PVFT-D4-E8-POLYTOPE-KV-01`` falsification
study on frozen ``Qwen3.5-4B`` TOCK full-attention KV caches across three
quantization regimes:

- Regime A: Shell-1 spherical polytopes on ``S^(d-1)`` with matched per-block
  FP16 radial projection (4D half-cube, 4-cube, Hadamard+4-cube, 24-cell,
  8-cube, and 8D cube-plus-poles union).
- Regime B: Multi-shell Conway-Sloane (1982) exact nearest-point lattices
  (``Z^d``, ``D_4``, ``E_8``) at matched Voronoi point density for ``b`` in
  ``{2, 3, 4}`` bits/dim with empirical Shannon entropy accounting.
- Regime C: Per-block-8 Fischer (1986) L1-pyramid vector quantization (PVQ)
  and gnomonic cube-map tangent projection against matched block-8 scalar
  ``Z^d``.

Evaluates both K=16 multi-entity exact recall (32 queries in
``pure_tock_kv_only`` and ``hybrid_tock_plus_gdn`` modes) and 16 post-cutoff
``UncheatableEval Dec 2026`` prose continuation documents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import re
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
ENTITY_ROOTS = [
    "ALCOR", "BERYL", "CALYX", "DORIAN", "ELARA", "FENRIS", "GALEN", "HELIOS",
    "IONIA", "JASPER", "KESTREL", "LYRA", "MIRA", "NEXUS", "ORION", "PYXIS",
    "QUARTZ", "RIGEL", "SOLIS", "TARN", "UMBRA", "VEXIL", "WRAITH", "XENON",
    "YARROW", "ZENITH", "ASTRAL", "BOREAL", "CYGNUS", "DRACO", "ECLIPSE",
    "FORNAX",
]

DEFAULT_MODEL_DIR = "/mnt/nvme/models/Qwen3.5-4B"
DEFAULT_CORPUS_JSONL = (
    "/mnt/storage16tb/qwen_dyad_g1_ticktock/data/"
    "uncheatable_eval_dec2026_v1.jsonl"
)


def sha256_bytes(b: bytes) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a byte buffer.

    Args:
        b: Raw byte payload to hash.

    Returns:
        Hex-encoded 64-character SHA-256 digest string.
    """
    return hashlib.sha256(b).hexdigest()


def exact_mcnemar_p(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> float:
    """Compute the exact two-sided McNemar binomial test p-value.

    Args:
        a_ok: Boolean correctness outcomes for baseline method A.
        b_ok: Paired boolean correctness outcomes for candidate method B.

    Returns:
        Exact two-sided p-value clamped to ``[0.0, 1.0]``.
    """
    b = sum(1 for x, y in zip(a_ok, b_ok) if (not x) and y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if x and (not y))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2.0 * tail) / (2.0 ** n))


# =========================================================================
# Exact Orthonormal Walsh-Hadamard Transform (power-of-two head_dim)
# =========================================================================
_HAD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def get_hadamard_matrix(dim: int, device: torch.device) -> torch.Tensor:
    """Construct or retrieve a cached orthonormal Walsh-Hadamard matrix.

    Args:
        dim: Power-of-two matrix dimension.
        device: Target PyTorch device for the returned tensor.

    Returns:
        Float32 orthonormal tensor of shape ``[dim, dim]`` on ``device``.

    Raises:
        AssertionError: If ``dim`` is not a positive power of two.
    """
    key = (dim, str(device))
    if key in _HAD_CACHE:
        return _HAD_CACHE[key]
    assert dim > 0 and (dim & (dim - 1)) == 0, (
        f"Hadamard dim must be power of 2, got {dim}"
    )
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    h = (h / math.sqrt(float(dim))).to(device=device, dtype=torch.float32)
    _HAD_CACHE[key] = h
    return h


def apply_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Apply the orthonormal Walsh-Hadamard transform along the last axis.

    Args:
        x: Input float tensor whose last dimension is a power of two.

    Returns:
        Rotated tensor with the same shape and device as ``x``.
    """
    h = get_hadamard_matrix(x.shape[-1], x.device)
    return torch.matmul(x, h)


# =========================================================================
# Conway-Sloane (1982) Exact Fast Nearest-Point Lattice Decoders
# =========================================================================
def quantize_d_lattice(x: torch.Tensor) -> torch.Tensor:
    """Find the exact nearest point in the ``D_n`` checkerboard lattice.

    Implements Conway & Sloane (1982) Algorithm 1 for
    ``D_n = {z in Z^n : sum(z) is even}``.

    Args:
        x: Float32 tensor of shape ``[..., n]``.

    Returns:
        Float32 tensor of shape ``[..., n]`` containing exact nearest ``D_n``
        lattice points with even coordinate sums.
    """
    f = torch.round(x)
    delta = x - f
    parity = (f.long().sum(dim=-1) & 1).bool()
    if parity.any():
        worst_idx = delta.abs().argmax(dim=-1, keepdim=True)
        worst_delta = delta.gather(-1, worst_idx)
        step = torch.where(
            worst_delta >= 0.0,
            torch.ones_like(worst_delta),
            -torch.ones_like(worst_delta),
        )
        step = torch.where(
            parity.unsqueeze(-1), step, torch.zeros_like(step)
        )
        f = f.scatter_add(-1, worst_idx, step)
    return f


def quantize_e8_lattice(x: torch.Tensor) -> torch.Tensor:
    """Find the exact nearest point in the unimodular ``E_8`` lattice.

    Implements Conway & Sloane (1982) Algorithm 2 for
    ``E_8 = D_8 union (D_8 + 1/2)``, which has determinant 1.

    Args:
        x: Float32 tensor of shape ``[..., 8]``.

    Returns:
        Float32 tensor of shape ``[..., 8]`` containing exact nearest ``E_8``
        lattice points.
    """
    q0 = quantize_d_lattice(x)
    q1 = quantize_d_lattice(x - 0.5) + 0.5
    d0 = ((x - q0) ** 2).sum(dim=-1, keepdim=True)
    d1 = ((x - q1) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, q0, q1)


# =========================================================================
# Shell-1 Spherical Polytope Quantizers (matched per-block fp16 radial norm)
# =========================================================================
def quantize_spherical_polytope(
    x_in: torch.Tensor,
    mode: str,
    use_hadamard: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Quantize blocks onto unit-sphere polytope vertices with FP16 gain.

    Projects each ``d``-dimensional sub-block onto the nearest vertex of the
    selected polytope on ``S^(d-1)`` and scales by the optimal non-negative
    FP16 radial projection.

    Args:
        x_in: Input tensor of shape ``[..., head_dim]``.
        mode: Spherical codebook selector (``"halfcube_4d"``, ``"cube_4d"``,
            ``"24cell_4d"``, ``"cube_8d"``, or ``"union_8d"``).
        use_hadamard: Whether to apply an orthonormal Walsh-Hadamard rotation
            before quantization and its inverse after reconstruction.

    Returns:
        Tuple ``(reconstructed, ent_bpd)`` where ``reconstructed`` has the
        same shape and dtype as ``x_in``, and ``ent_bpd`` is the empirical
        Shannon entropy of vertex symbols in bits per dimension.

    Raises:
        ValueError: If ``mode`` is not a recognized spherical polytope mode.
    """
    x = x_in.float()
    if use_hadamard:
        x = apply_hadamard(x)
    orig_shape = x.shape

    if mode in ("halfcube_4d", "cube_4d", "24cell_4d"):
        d = 4
    elif mode in ("cube_8d", "union_8d"):
        d = 8
    else:
        raise ValueError(f"Unknown spherical mode: {mode}")

    xb = x.reshape(-1, d)
    norms = xb.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u = xb / norms

    inv_sq = 1.0 / math.sqrt(float(d))
    signs = torch.where(u >= 0.0, torch.ones_like(u), -torch.ones_like(u))

    if mode in ("cube_4d", "cube_8d"):
        v_best = signs * inv_sq
        bits = (signs > 0).long()
        shifts = torch.arange(d, device=x.device, dtype=torch.long)
        sym_ids = (bits << shifts).sum(dim=-1)
    elif mode == "halfcube_4d":
        negs = (signs < 0).long().sum(dim=-1)
        odd = (negs & 1).bool()
        if odd.any():
            min_idx = u.abs().argmin(dim=-1, keepdim=True)
            flip = torch.where(
                odd.unsqueeze(-1),
                -2.0 * signs.gather(-1, min_idx),
                torch.zeros_like(min_idx, dtype=signs.dtype),
            )
            signs = signs.scatter_add(-1, min_idx, flip)
        v_best = signs * inv_sq
        bits = (signs > 0).long()
        shifts = torch.arange(d, device=x.device, dtype=torch.long)
        sym_ids = (bits << shifts).sum(dim=-1)
    elif mode in ("24cell_4d", "union_8d"):
        v_cube = signs * inv_sq
        dot_cube = (u * v_cube).sum(dim=-1)

        max_idx = u.abs().argmax(dim=-1, keepdim=True)
        max_sgn = torch.where(u.gather(-1, max_idx) >= 0.0, 1.0, -1.0)
        v_oct = torch.zeros_like(u)
        v_oct.scatter_(-1, max_idx, max_sgn)
        dot_oct = u.abs().amax(dim=-1)

        use_oct = dot_oct > dot_cube
        v_best = torch.where(use_oct.unsqueeze(-1), v_oct, v_cube)

        bits = (signs > 0).long()
        shifts = torch.arange(d, device=x.device, dtype=torch.long)
        cube_id = (bits << shifts).sum(dim=-1)
        oct_id = (
            (1 << d)
            + max_idx.squeeze(-1) * 2
            + (max_sgn.squeeze(-1) > 0).long()
        )
        sym_ids = torch.where(use_oct, oct_id, cube_id)
    else:
        raise ValueError(mode)

    proj = (
        (xb * v_best)
        .sum(dim=-1, keepdim=True)
        .clamp(min=0.0)
        .to(torch.float16)
        .float()
    )
    rec = (v_best * proj).reshape(orig_shape)
    if use_hadamard:
        rec = apply_hadamard(rec)

    _, counts = torch.unique(sym_ids, return_counts=True)
    p = counts.float() / float(sym_ids.numel())
    ent_bpd = float((-(p * p.clamp(min=1e-12).log2()).sum()).item()) / float(d)
    return rec.to(x_in.dtype), ent_bpd


# =========================================================================
# Multi-Shell Exact Density-Matched Lattice Quantizers (Z, D4, E8)
# =========================================================================
def quantize_lattice_matched(
    x_in: torch.Tensor,
    lattice: str,
    bits: int,
    use_hadamard: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Quantize tensors with ``Z^d``, ``D_4``, or ``E_8`` at matched density.

    Matches Voronoi cell volume across all three lattices using a shared
    per-token-head FP16 absmax scale:

    - Scalar ``Z^d`` step: ``delta = absmax / (2^(bits - 1) - 0.5)``.
    - ``D_4`` (``det = 2``): ``step = delta * 2^(-1/4)``.
    - ``E_8`` (``det = 1``): ``step = delta``.

    Args:
        x_in: Input tensor of shape ``[..., head_dim]``.
        lattice: Lattice identifier (``"Z"``, ``"D4"``, or ``"E8"``).
        bits: Nominal bit width per coordinate (e.g., 2, 3, or 4).
        use_hadamard: Whether to apply Walsh-Hadamard pre/post rotation.

    Returns:
        Tuple ``(reconstructed, ent_bpd)`` with the reconstructed tensor
        matching ``x_in.dtype`` and empirical symbol entropy in bits/dim.

    Raises:
        ValueError: If ``lattice`` is not ``"Z"``, ``"D4"``, or ``"E8"``.
    """
    x = x_in.float()
    if use_hadamard:
        x = apply_hadamard(x)
    orig_shape = x.shape

    absmax = (
        x.abs()
        .amax(dim=-1, keepdim=True)
        .clamp(min=1e-8)
        .to(torch.float16)
        .float()
    )
    q_half = float((1 << (bits - 1)) - 0.5)
    delta = absmax / q_half

    if lattice == "Z":
        u = x / delta
        q_int = torch.clamp(
            torch.round(u - 0.5),
            -(1 << (bits - 1)),
            (1 << (bits - 1)) - 1,
        )
        rec = (q_int + 0.5) * delta
        _, counts = torch.unique(q_int.long().reshape(-1), return_counts=True)
        p = counts.float() / float(q_int.numel())
        ent_bpd = float((-(p * p.clamp(min=1e-12).log2()).sum()).item())
    elif lattice == "D4":
        step = delta * (2.0 ** (-0.25))
        u = (x / step).reshape(-1, 4)
        bound = q_half / (2.0 ** (-0.25))
        u_clip = torch.clamp(u, -bound, bound)
        q = quantize_d_lattice(u_clip)
        rec = q.reshape(orig_shape) * step
        qi = q.long()
        off = qi + 32
        sym = off[:, 0] + 64 * (
            off[:, 1] + 64 * (off[:, 2] + 64 * off[:, 3])
        )
        _, counts = torch.unique(sym, return_counts=True)
        p = counts.float() / float(sym.numel())
        ent_bpd = float((-(p * p.clamp(min=1e-12).log2()).sum()).item()) / 4.0
    elif lattice == "E8":
        step = delta
        u = (x / step).reshape(-1, 8)
        u_clip = torch.clamp(u, -q_half, q_half)
        q = quantize_e8_lattice(u_clip)
        rec = q.reshape(orig_shape) * step
        q2 = torch.round(q * 2.0).long() + 64
        shifts = torch.arange(8, device=x.device, dtype=torch.long) * 7
        sym = (q2.clamp(0, 127) << shifts).sum(dim=-1)
        _, counts = torch.unique(sym, return_counts=True)
        p = counts.float() / float(sym.numel())
        ent_bpd = float((-(p * p.clamp(min=1e-12).log2()).sum()).item()) / 8.0
    else:
        raise ValueError(f"Unknown lattice: {lattice}")

    if use_hadamard:
        rec = apply_hadamard(rec)
    return rec.to(x_in.dtype), ent_bpd


# =========================================================================
# Fischer (1986) L1-Pyramid Vector Quantizer (PVQ) + Gnomonic Cube-Map Peel
# =========================================================================
def quantize_pvq_l1_pyramid(
    x_in: torch.Tensor,
    d: int,
    k_budget: int,
    use_hadamard: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Quantize blocks using Fischer (1986) L1-pyramid vector quantization.

    Finds an integer pulse vector ``y in Z^d`` with ``sum(|y_i|) == k_budget``
    via floor projection followed by greedy cosine-gain pulse allocation, then
    scales by per-block optimal FP16 L2 gain.

    Args:
        x_in: Input tensor of shape ``[..., head_dim]`` with ``head_dim``
            divisible by ``d``.
        d: Block dimension.
        k_budget: Total integer L1 pulse budget per block.
        use_hadamard: Whether to apply Walsh-Hadamard pre/post rotation.

    Returns:
        Tuple ``(reconstructed, codebook_bpd)`` where ``codebook_bpd`` is the
        exact combinatorial rate ``log2(N(d, k_budget)) / d`` in bits/dim.
    """
    x = x_in.float()
    if use_hadamard:
        x = apply_hadamard(x)
    orig_shape = x.shape
    xb = x.reshape(-1, d)
    l1 = xb.abs().sum(dim=-1, keepdim=True).clamp(min=1e-8)
    abs_u = xb.abs() / l1
    sgn = torch.where(xb >= 0.0, torch.ones_like(xb), -torch.ones_like(xb))
    y_abs = torch.floor(abs_u * float(k_budget))
    rem = (int(k_budget) - y_abs.sum(dim=-1)).long()
    max_rem = int(rem.max().item()) if rem.numel() > 0 else 0
    for _ in range(max_rem):
        need = rem > 0
        if not need.any():
            break
        cur_dot = (abs_u * y_abs).sum(dim=-1, keepdim=True)
        cur_n2 = (y_abs * y_abs).sum(dim=-1, keepdim=True)
        new_dot = cur_dot + abs_u
        new_n2 = cur_n2 + 2.0 * y_abs + 1.0
        score = new_dot / new_n2.clamp(min=1e-12).sqrt()
        best_j = score.argmax(dim=-1, keepdim=True)
        add = torch.where(
            need.unsqueeze(-1),
            torch.ones_like(best_j, dtype=y_abs.dtype),
            torch.zeros_like(best_j, dtype=y_abs.dtype),
        )
        y_abs = y_abs.scatter_add(-1, best_j, add)
        rem = rem - need.long()

    y = y_abs * sgn
    y_norm = y.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    v_unit = y / y_norm
    gain = (
        (xb * v_unit)
        .sum(dim=-1, keepdim=True)
        .clamp(min=0.0)
        .to(torch.float16)
        .float()
    )
    rec = (v_unit * gain).reshape(orig_shape)
    if use_hadamard:
        rec = apply_hadamard(rec)

    dp = [0] * (k_budget + 1)
    dp[0] = 1
    for _ in range(d):
        ndp = [0] * (k_budget + 1)
        for s in range(k_budget + 1):
            if dp[s] == 0:
                continue
            ndp[s] += dp[s]
            for v in range(1, k_budget - s + 1):
                ndp[s + v] += 2 * dp[s]
        dp = ndp
    codebook_bpd = math.log2(max(1, dp[k_budget])) / float(d)
    return rec.to(x_in.dtype), codebook_bpd


def quantize_cubemap_gnomonic(
    x_in: torch.Tensor,
    d: int,
    bits: int,
    use_hadamard: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Quantize blocks via gnomonic cube-map tangent-square projection.

    Selects the dominant coordinate face ``k = argmax_i |x_i|`` with exact
    ``+-1.0`` reconstruction, projects the remaining ``d - 1`` coordinates
    onto ``[-1, +1]^(d-1)`` by dividing by FP16 ``|x_k|``, and uniformly
    quantizes those coordinates at ``bits`` bits each.

    Args:
        x_in: Input tensor of shape ``[..., head_dim]``.
        d: Block dimension.
        bits: Uniform quantization bits for each non-dominant coordinate.
        use_hadamard: Whether to apply Walsh-Hadamard pre/post rotation.

    Returns:
        Tuple ``(reconstructed, eff_bpd)`` where ``eff_bpd`` is
        ``(log2(2 * d) + (d - 1) * bits) / d``.
    """
    x = x_in.float()
    if use_hadamard:
        x = apply_hadamard(x)
    orig_shape = x.shape
    xb = x.reshape(-1, d)
    k_idx = xb.abs().argmax(dim=-1, keepdim=True)
    dom_val = xb.gather(-1, k_idx)
    dom_sgn = torch.where(
        dom_val >= 0.0, torch.ones_like(dom_val), -torch.ones_like(dom_val)
    )
    dom_mag = dom_val.abs().clamp(min=1e-8).to(torch.float16).float()

    proj = (xb / dom_mag).clamp(-1.0, 1.0)
    q_half = float((1 << (bits - 1)) - 0.5)
    delta = 1.0 / q_half
    q_int = torch.clamp(
        torch.round(proj / delta - 0.5),
        -(1 << (bits - 1)),
        (1 << (bits - 1)) - 1,
    )
    q_proj = (q_int + 0.5) * delta
    q_proj = q_proj.scatter(-1, k_idx, dom_sgn)
    rec = (q_proj * dom_mag).reshape(orig_shape)
    if use_hadamard:
        rec = apply_hadamard(rec)
    eff_bpd = (math.log2(2.0 * d) + (d - 1) * float(bits)) / float(d)
    return rec.to(x_in.dtype), eff_bpd


def run_lattice_math_selftest() -> Dict[str, Any]:
    """Verify Conway-Sloane ``D_4``/``E_8`` and Hadamard invariants on CPU.

    Samples 200,000 uniform 4D and 8D vectors at unit Voronoi volume to check
    parity/coset membership, normalized second moments ``G(Z_n)``, ``G(D_4)``,
    ``G(E_8)``, and 256-dim Walsh-Hadamard orthogonality.

    Returns:
        Dictionary of empirical second moments, percentage MSE reductions,
        Hadamard orthogonality error, and ``all_invariants_pass`` flag.

    Raises:
        AssertionError: If any lattice membership or orthogonality invariant
            fails.
    """
    g = torch.Generator().manual_seed(20261219)
    u4 = torch.rand((200000, 4), generator=g) * 10.0 - 5.0
    qz4 = torch.round(u4)
    g_z4 = float(((u4 - qz4) ** 2).mean().item())

    s_d4 = 2.0 ** (-0.25)
    qd4 = quantize_d_lattice(u4 / s_d4)
    assert int(((qd4.long().sum(dim=-1) & 1) != 0).sum().item()) == 0, (
        "D4 parity invariant violated!"
    )
    g_d4 = float(((u4 - qd4 * s_d4) ** 2).mean().item())

    u8 = torch.rand((200000, 8), generator=g) * 10.0 - 5.0
    qz8 = torch.round(u8)
    g_z8 = float(((u8 - qz8) ** 2).mean().item())
    qe8 = quantize_e8_lattice(u8)
    is_int = (qe8 - torch.round(qe8)).abs().amax(dim=-1) < 1e-6
    is_half = (qe8 - 0.5 - torch.round(qe8 - 0.5)).abs().amax(dim=-1) < 1e-6
    assert bool((is_int | is_half).all().item()), (
        "E8 coset invariant violated!"
    )
    sum_even = (torch.round(qe8.sum(dim=-1)).long() & 1) == 0
    assert bool(sum_even.all().item()), "E8 even-sum invariant violated!"
    g_e8 = float(((u8 - qe8) ** 2).mean().item())

    h256 = get_hadamard_matrix(256, torch.device("cpu"))
    orth_err = float((h256 @ h256.t() - torch.eye(256)).abs().max().item())
    assert orth_err < 1e-5, f"Hadamard orthogonality failed: {orth_err}"

    return {
        "G_Z4_emp": round(g_z4, 6),
        "G_D4_emp": round(g_d4, 6),
        "D4_vs_Z4_mse_pct": round(100.0 * (g_d4 / g_z4 - 1.0), 2),
        "G_Z8_emp": round(g_z8, 6),
        "G_E8_emp": round(g_e8, 6),
        "E8_vs_Z8_mse_pct": round(100.0 * (g_e8 / g_z8 - 1.0), 2),
        "hadamard_256_orth_err": orth_err,
        "all_invariants_pass": True,
    }


def find_tock_layers(model: torch.nn.Module) -> List[int]:
    """Return layer indices corresponding to full-attention TOCK layers.

    Args:
        model: Loaded causal language model exposing ``config`` and
            ``model.layers``.

    Returns:
        Sorted list of zero-based full-attention layer indices.
    """
    cfg = getattr(model, "config", None)
    tc = getattr(cfg, "text_config", cfg)
    ltypes = getattr(tc, "layer_types", None)
    if ltypes:
        idx = [i for i, lt in enumerate(ltypes) if "full" in str(lt)]
        if idx:
            return idx
    return [
        i for i, ly in enumerate(model.model.layers)
        if hasattr(ly, "self_attn")
    ]


def find_gdn_layers(model: torch.nn.Module) -> List[int]:
    """Return layer indices corresponding to non-TOCK linear-attention layers.

    Args:
        model: Loaded causal language model exposing ``model.layers``.

    Returns:
        Sorted list of zero-based GDN layer indices.
    """
    tock = set(find_tock_layers(model))
    return [i for i in range(len(model.model.layers)) if i not in tock]


def quantize_scalar_blk(
    x_in: torch.Tensor,
    d: int,
    bits: int,
    use_hadamard: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Quantize per-``d``-block scalar ``Z^d`` with matched FP16 absmax scale.

    Provides the matched group-scale control for PVQ and gnomonic cube-map
    comparisons.

    Args:
        x_in: Input tensor of shape ``[..., head_dim]``.
        d: Block dimension for per-block absmax scaling.
        bits: Uniform bit width per coordinate.
        use_hadamard: Whether to apply Walsh-Hadamard pre/post rotation.

    Returns:
        Tuple ``(reconstructed, ent_bpd)`` containing the reconstructed tensor
        and empirical 1D symbol entropy in bits per dimension.
    """
    x = x_in.float()
    if use_hadamard:
        x = apply_hadamard(x)
    orig_shape = x.shape
    xb = x.reshape(-1, d)
    absmax = (
        xb.abs()
        .amax(dim=-1, keepdim=True)
        .clamp(min=1e-8)
        .to(torch.float16)
        .float()
    )
    q_half = float((1 << (bits - 1)) - 0.5)
    delta = absmax / q_half
    q_int = torch.clamp(
        torch.round(xb / delta - 0.5),
        -(1 << (bits - 1)),
        (1 << (bits - 1)) - 1,
    )
    rec = ((q_int + 0.5) * delta).reshape(orig_shape)
    if use_hadamard:
        rec = apply_hadamard(rec)
    _, counts = torch.unique(q_int.long().reshape(-1), return_counts=True)
    p = counts.float() / float(q_int.numel())
    ent_bpd = float((-(p * p.clamp(min=1e-12).log2()).sum()).item())
    return rec.to(x_in.dtype), ent_bpd


def apply_kv_arm(
    k: torch.Tensor,
    v: torch.Tensor,
    arm: str,
) -> Tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """Apply a named quantization arm to a layer's key and value tensors.

    Args:
        k: Key cache tensor of shape ``[1, H, L, D]``.
        v: Value cache tensor of shape ``[1, H, L, D]``.
        arm: Quantization arm tag (e.g., ``"full_fp32"``, ``"sph_24cell_4d"``,
            ``"had_E8_b2"``, ``"pvq_raw_d8_k6"``, ``"cubemap_raw_d8_b2"``, or
            ``"blkZ_raw_d8_b2"``).

    Returns:
        Tuple ``(k_q, v_q, k_rel_mse, v_rel_mse, mean_emp_bpd)``.
    """
    if arm == "full_fp32":
        return k.clone(), v.clone(), 0.0, 0.0, 32.0

    if arm.startswith("sph_"):
        use_had = "_had_" in arm
        mode = arm.replace("sph_had_", "").replace("sph_", "")
        kq, bk = quantize_spherical_polytope(
            k, mode=mode, use_hadamard=use_had
        )
        vq, bv = quantize_spherical_polytope(
            v, mode=mode, use_hadamard=use_had
        )
    elif arm.startswith("pvq_"):
        parts = arm.split("_")
        use_had = parts[1] == "had"
        d_blk = int(parts[2][1:])
        k_bud = int(parts[3][1:])
        kq, bk = quantize_pvq_l1_pyramid(
            k, d=d_blk, k_budget=k_bud, use_hadamard=use_had
        )
        vq, bv = quantize_pvq_l1_pyramid(
            v, d=d_blk, k_budget=k_bud, use_hadamard=use_had
        )
    elif arm.startswith("cubemap_"):
        parts = arm.split("_")
        use_had = parts[1] == "had"
        d_blk = int(parts[2][1:])
        bits = int(parts[3][1:])
        kq, bk = quantize_cubemap_gnomonic(
            k, d=d_blk, bits=bits, use_hadamard=use_had
        )
        vq, bv = quantize_cubemap_gnomonic(
            v, d=d_blk, bits=bits, use_hadamard=use_had
        )
    elif arm.startswith("blkZ_"):
        parts = arm.split("_")
        use_had = parts[1] == "had"
        d_blk = int(parts[2][1:])
        bits = int(parts[3][1:])
        kq, bk = quantize_scalar_blk(
            k, d=d_blk, bits=bits, use_hadamard=use_had
        )
        vq, bv = quantize_scalar_blk(
            v, d=d_blk, bits=bits, use_hadamard=use_had
        )
    else:
        parts = arm.split("_")
        use_had = parts[0] == "had"
        lat = parts[1]
        bits = int(parts[2][1:])
        kq, bk = quantize_lattice_matched(
            k, lattice=lat, bits=bits, use_hadamard=use_had
        )
        vq, bv = quantize_lattice_matched(
            v, lattice=lat, bits=bits, use_hadamard=use_had
        )

    k_den = max(1e-12, float((k.float() ** 2).mean().item()))
    v_den = max(1e-12, float((v.float() ** 2).mean().item()))
    k_mse = float(((k.float() - kq.float()) ** 2).mean().item() / k_den)
    v_mse = float(((v.float() - vq.float()) ** 2).mean().item() / v_den)
    return kq, vq, k_mse, v_mse, 0.5 * (bk + bv)


def clone_and_quantize_cache(
    model: torch.nn.Module,
    src_cache: Any,
    tock_layers: Sequence[int],
    gdn_layers: Sequence[int],
    arm: str,
    keep_gdn_state: bool = True,
) -> Tuple[Any, Dict[str, float]]:
    """Clone a ``DynamicCache`` and quantize every TOCK layer's KV tensors.

    Args:
        model: Frozen causal language model providing the text configuration.
        src_cache: Source prefill ``DynamicCache``.
        tock_layers: Indices of full-attention layers to quantize.
        gdn_layers: Indices of linear-attention layers whose recurrent and
            convolutional states are optionally copied.
        arm: Quantization arm tag passed to :func:`apply_kv_arm`.
        keep_gdn_state: Whether to copy GDN recurrent/conv states into the
            cloned cache (hybrid mode) or leave them zero-initialized
            (pure-TOCK KV-only mode).

    Returns:
        Tuple ``(dst_cache, stats)`` where ``stats`` reports mean
        ``k_rel_mse``, ``v_rel_mse``, and ``emp_bpd`` across TOCK layers.
    """
    tc = getattr(
        model.model,
        "config",
        getattr(model.config, "text_config", model.config),
    )
    dst = DynamicCache(config=tc)
    k_mses, v_mses, bpds = [], [], []
    for l_idx in tock_layers:
        ly_s = src_cache.layers[l_idx]
        kq, vq, km, vm, bpd = apply_kv_arm(ly_s.keys, ly_s.values, arm)
        dst.update(kq, vq, l_idx)
        k_mses.append(km)
        v_mses.append(vm)
        bpds.append(bpd)
    if keep_gdn_state:
        for l_idx in gdn_layers:
            ly_s = src_cache.layers[l_idx]
            ly_d = dst.layers[l_idx]
            raw_rec = getattr(ly_s, "recurrent_states", None)
            raw_conv = getattr(ly_s, "conv_states", None)
            if isinstance(raw_rec, dict):
                rec_t = raw_rec.get(0)
            elif isinstance(raw_rec, list):
                rec_t = raw_rec[0]
            else:
                rec_t = raw_rec
            if isinstance(raw_conv, dict):
                conv_t = raw_conv.get(0)
            elif isinstance(raw_conv, list):
                conv_t = raw_conv[0]
            else:
                conv_t = raw_conv
            if (
                isinstance(rec_t, torch.Tensor)
                and isinstance(conv_t, torch.Tensor)
            ):
                if (
                    hasattr(ly_d, "update_conv_state")
                    and hasattr(ly_d, "update_recurrent_state")
                ):
                    ly_d.update_conv_state(conv_t.clone())
                    ly_d.update_recurrent_state(rec_t.clone())
                else:
                    ly_d.recurrent_states[0] = rec_t.clone()
                    ly_d.conv_states[0] = conv_t.clone()
                    if hasattr(ly_d, "is_recurrent_states_initialized"):
                        ly_d.is_recurrent_states_initialized[0] = True
                    if hasattr(ly_d, "is_conv_states_initialized"):
                        ly_d.is_conv_states_initialized[0] = True
                    if hasattr(ly_d, "has_previous_state"):
                        ly_d.has_previous_state[0] = True
    stats = {
        "k_rel_mse": sum(k_mses) / max(1, len(k_mses)),
        "v_rel_mse": sum(v_mses) / max(1, len(v_mses)),
        "emp_bpd": sum(bpds) / max(1, len(bpds)),
    }
    return dst, stats


@torch.no_grad()
def eval_greedy_from_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    cache: Any,
    query_ids: torch.Tensor,
    orig_prefix_len: int,
    device: torch.device,
    max_new_tokens: int = 8,
) -> str:
    """Greedily decode a 6-character authorization code from a KV cache.

    Args:
        model: Frozen causal language model.
        tokenizer: Hugging Face tokenizer paired with ``model``.
        cache: Quantized ``DynamicCache`` representing the prefix.
        query_ids: Token IDs of shape ``[1, Q]`` for the query prompt.
        orig_prefix_len: Original prefix token length for RoPE offsets.
        device: Execution device.
        max_new_tokens: Maximum number of greedy decode steps.

    Returns:
        Extracted 6-character alphanumeric code if matched, otherwise the
        first 12 stripped characters of the decoded output.
    """
    q = query_ids.to(device)
    q_len = int(q.shape[1])
    pos = torch.arange(
        orig_prefix_len,
        orig_prefix_len + q_len,
        device=device,
        dtype=torch.long,
    ).unsqueeze(0)
    bout = model.model(
        input_ids=q, position_ids=pos, past_key_values=cache, use_cache=True
    )
    pkv = bout.past_key_values
    logits0 = model.lm_head(bout.last_hidden_state[:, -1:, :])[0, 0, :].float()
    gen = [int(torch.argmax(logits0).item())]
    cur_pos = orig_prefix_len + q_len
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for _ in range(max_new_tokens - 1):
        if eos_id is not None and gen[-1] == eos_id:
            break
        nxt = torch.tensor([[gen[-1]]], device=device, dtype=torch.long)
        npos = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
        b2 = model.model(
            input_ids=nxt,
            position_ids=npos,
            past_key_values=pkv,
            use_cache=True,
        )
        pkv = b2.past_key_values
        l2 = model.lm_head(b2.last_hidden_state[:, -1:, :])[0, 0, :]
        gen.append(int(torch.argmax(l2).item()))
        cur_pos += 1
        if len(gen) >= 4 and "\n" in tokenizer.decode(gen[-1:]):
            break
    raw = tokenizer.decode(gen, skip_special_tokens=True)
    m = re.search(r"\b([A-Z0-9]{6})\b", raw.upper())
    return m.group(1) if m else raw.strip()[:12]


@torch.no_grad()
def eval_continuation_nll_from_cache(
    model: torch.nn.Module,
    cache: Any,
    cont_ids: torch.Tensor,
    orig_prefix_len: int,
    device: torch.device,
) -> Tuple[float, int]:
    """Compute summed cross-entropy loss over continuation tokens from cache.

    Args:
        model: Frozen causal language model.
        cache: Quantized ``DynamicCache`` representing the prefix.
        cont_ids: Continuation token IDs of shape ``[1, C]``.
        orig_prefix_len: Original prefix token length for RoPE offsets.
        device: Execution device.

    Returns:
        Tuple ``(nll_sum, n_tokens)`` of summed negative log-likelihood in
        nats and scored target token count.
    """
    c = cont_ids.to(device)
    c_len = int(c.shape[1])
    if c_len < 2:
        return 0.0, 0
    inp = c[:, :-1]
    tgt = c[:, 1:]
    pos = torch.arange(
        orig_prefix_len,
        orig_prefix_len + c_len - 1,
        device=device,
        dtype=torch.long,
    ).unsqueeze(0)
    bout = model.model(
        input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True
    )
    logits = model.lm_head(bout.last_hidden_state).float()
    loss = F.cross_entropy(
        logits.view(-1, logits.shape[-1]), tgt.view(-1), reduction="sum"
    )
    return float(loss.item()), int(tgt.numel())


def main() -> None:
    """Parse CLI arguments and run either the CPU selftest or full GPU sweep.

    Writes the structured JSON evidence report to ``--out-json`` and prints a
    compact JSON completion summary with SHA-256 hash and kill-gate verdicts.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest-only", action="store_true")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--corpus-jsonl", default=DEFAULT_CORPUS_JSONL)
    ap.add_argument("--out-json", default="")
    ap.add_argument(
        "--dtype", choices=["fp32", "fp16", "bf16"], default="fp32"
    )
    ap.add_argument("--n-prose-docs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    t0 = time.perf_counter()
    selftest = run_lattice_math_selftest()
    if args.selftest_only:
        print(json.dumps(selftest, indent=2))
        return

    rng = random.Random(args.seed)
    device = torch.device("cuda:0")
    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=dtype,
        trust_remote_code=True,
    ).to(device).eval()
    model.requires_grad_(False)

    tock_layers = find_tock_layers(model)
    gdn_layers = find_gdn_layers(model)

    docs = []
    with open(args.corpus_jsonl, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                obj = json.loads(ln)
                txt = obj.get("text") or obj.get("content") or ""
                if len(txt) > 600:
                    docs.append(txt)

    arms = [
        "full_fp32",
        # Regime A: Shell-1 spherical polytopes (matched per-block norm)
        "sph_halfcube_4d",
        "sph_cube_4d",
        "sph_had_cube_4d",
        "sph_24cell_4d",
        "sph_had_24cell_4d",
        "sph_cube_8d",
        "sph_had_cube_8d",
        "sph_union_8d",
        "sph_had_union_8d",
        # Regime B: Multi-shell Conway-Sloane density-matched lattices
        "raw_Z_b2",
        "had_Z_b2",
        "raw_D4_b2",
        "had_D4_b2",
        "raw_E8_b2",
        "had_E8_b2",
        "raw_Z_b3",
        "had_Z_b3",
        "raw_D4_b3",
        "had_D4_b3",
        "raw_E8_b3",
        "had_E8_b3",
        "raw_Z_b4",
        "had_Z_b4",
        "raw_D4_b4",
        "had_D4_b4",
        "raw_E8_b4",
        "had_E8_b4",
        # Regime C: Per-block-8 Fischer PVQ & gnomonic cube-map vs block-8 Z
        "blkZ_raw_d8_b2",
        "blkZ_had_d8_b2",
        "pvq_raw_d8_k6",
        "pvq_had_d8_k6",
        "cubemap_raw_d8_b2",
        "cubemap_had_d8_b2",
        "blkZ_raw_d8_b3",
        "blkZ_had_d8_b3",
        "pvq_raw_d8_k16",
        "pvq_had_d8_k16",
        "cubemap_raw_d8_b3",
        "cubemap_had_d8_b3",
    ]

    # =====================================================================
    # BENCHMARK A: K=16 Multi-Entity Recall (32 queries; pure_tock + hybrid)
    # =====================================================================
    bench_a: Dict[str, Any] = {}
    modes = [("pure_tock_kv_only", False), ("hybrid_tock_plus_gdn", True)]
    for gdn_mode, keep_gdn in modes:
        hits: Dict[str, List[bool]] = {a: [] for a in arms}
        for doc_i in range(2):
            lines = []
            ents = []
            for idx in range(16):
                root = ENTITY_ROOTS[(doc_i * 16 + idx) % len(ENTITY_ROOTS)]
                ent_id = f"{root}-{1000 + doc_i * 100 + idx * 7}"
                code = "".join(rng.choice(CODE_ALPHABET) for _ in range(6))
                lines.append(f"RECORD {ent_id} AUTH_CODE={code}.")
                ents.append({"id": ent_id, "code": code})
                if (idx + 1) % 4 == 0:
                    filler_idx = (doc_i * 4 + idx // 4) % len(docs)
                    lines.append(docs[filler_idx][:1000])
            text = "ARCHIVE START.\n" + "\n".join(lines) + "\n"
            pref_ids = tokenizer(
                text, return_tensors="pt", add_special_tokens=True
            )["input_ids"]
            L_pref = int(pref_ids.shape[1])
            with torch.no_grad():
                pos = torch.arange(
                    0, L_pref, device=device, dtype=torch.long
                ).unsqueeze(0)
                out = model.model(
                    input_ids=pref_ids.to(device),
                    position_ids=pos,
                    use_cache=True,
                )
                full_pkv = out.past_key_values
                del out

            for arm in arms:
                q_master, _ = clone_and_quantize_cache(
                    model,
                    full_pkv,
                    tock_layers,
                    gdn_layers,
                    arm,
                    keep_gdn_state=keep_gdn,
                )
                for ent in ents:
                    q_txt = (
                        "\nQuestion: What is the exact 6-character "
                        f"AUTH_CODE for {ent['id']}?\nAnswer: "
                    )
                    q_ids = tokenizer(
                        q_txt, return_tensors="pt", add_special_tokens=False
                    )["input_ids"]
                    q_copy, _ = clone_and_quantize_cache(
                        model,
                        q_master,
                        tock_layers,
                        gdn_layers,
                        "full_fp32",
                        keep_gdn_state=keep_gdn,
                    )
                    pred = eval_greedy_from_cache(
                        model,
                        tokenizer,
                        q_copy,
                        q_ids,
                        L_pref,
                        device,
                        max_new_tokens=8,
                    )
                    hits[arm].append(pred == ent["code"])
                    del q_copy
                del q_master
            del full_pkv
            torch.cuda.empty_cache()

        bench_a[gdn_mode] = {
            a: {
                "hits": sum(arr),
                "total": len(arr),
                "acc": round(sum(arr) / max(1, len(arr)), 4),
            }
            for a, arr in hits.items()
        }

    # =====================================================================
    # BENCHMARK B: 16 Post-Cutoff Dec 2026 Prose Docs (NLL + MSE + b/d)
    # =====================================================================
    nll_sum = {a: 0.0 for a in arms}
    tok_sum = {a: 0 for a in arms}
    per_doc_nll: Dict[str, List[float]] = {a: [] for a in arms}
    k_mse_sum = {a: 0.0 for a in arms}
    v_mse_sum = {a: 0.0 for a in arms}
    bpd_sum = {a: 0.0 for a in arms}
    n_docs_done = 0

    for di in range(min(args.n_prose_docs, len(docs))):
        toks = tokenizer(docs[di], add_special_tokens=True)["input_ids"][:1024]
        if len(toks) < 256:
            continue
        split = len(toks) // 2
        pref = torch.tensor([toks[:split]], dtype=torch.long)
        cont = torch.tensor([toks[split:]], dtype=torch.long)
        with torch.no_grad():
            pos = torch.arange(
                0, split, device=device, dtype=torch.long
            ).unsqueeze(0)
            out = model.model(
                input_ids=pref.to(device), position_ids=pos, use_cache=True
            )
            full_pkv = out.past_key_values
            del out

        for arm in arms:
            q_cache, st = clone_and_quantize_cache(
                model,
                full_pkv,
                tock_layers,
                gdn_layers,
                arm,
                keep_gdn_state=True,
            )
            ns, nt = eval_continuation_nll_from_cache(
                model, q_cache, cont, split, device
            )
            nll_sum[arm] += ns
            tok_sum[arm] += nt
            per_doc_nll[arm].append(ns / max(1, nt))
            k_mse_sum[arm] += st["k_rel_mse"]
            v_mse_sum[arm] += st["v_rel_mse"]
            bpd_sum[arm] += st["emp_bpd"]
            del q_cache
        n_docs_done += 1
        del full_pkv
        torch.cuda.empty_cache()

    base_nll = nll_sum["full_fp32"] / max(1, tok_sum["full_fp32"])
    prose_summary: Dict[str, Any] = {}
    for arm in arms:
        mn = nll_sum[arm] / max(1, tok_sum[arm])
        prose_summary[arm] = {
            "mean_nll_nats": round(mn, 6),
            "delta_nll_vs_full": round(mn - base_nll, 6),
            "ppl_mult_vs_full": round(math.exp(min(20.0, mn - base_nll)), 4),
            "mean_k_rel_mse": round(k_mse_sum[arm] / max(1, n_docs_done), 6),
            "mean_v_rel_mse": round(v_mse_sum[arm] / max(1, n_docs_done), 6),
            "mean_emp_bpd": round(bpd_sum[arm] / max(1, n_docs_done), 4),
            "n_tokens": tok_sum[arm],
        }

    def paired_wins(a: str, b: str) -> int:
        """Count held-out documents where arm ``a`` has lower NLL than ``b``.

        Args:
            a: Candidate arm name.
            b: Baseline arm name.

        Returns:
            Number of paired docs where ``per_doc_nll[a] < per_doc_nll[b]``.
        """
        return sum(
            1 for x, y in zip(per_doc_nll[a], per_doc_nll[b]) if x < y
        )

    p_pure = bench_a["pure_tock_kv_only"]
    g1_pass = (
        p_pure["sph_24cell_4d"]["acc"] > p_pure["sph_had_cube_4d"]["acc"]
        and (
            prose_summary["sph_24cell_4d"]["mean_nll_nats"]
            < prose_summary["sph_had_cube_4d"]["mean_nll_nats"]
        )
        and (
            prose_summary["sph_24cell_4d"]["mean_k_rel_mse"]
            < prose_summary["sph_had_cube_4d"]["mean_k_rel_mse"]
        )
    )
    w_d4_b2 = paired_wins("had_D4_b2", "had_Z_b2")
    w_d4_b3 = paired_wins("had_D4_b3", "had_Z_b3")
    bpd_ok_d4 = (
        prose_summary["had_D4_b2"]["mean_emp_bpd"]
        <= prose_summary["had_Z_b2"]["mean_emp_bpd"] + 0.05
        and prose_summary["had_D4_b3"]["mean_emp_bpd"]
        <= prose_summary["had_Z_b3"]["mean_emp_bpd"] + 0.05
    )
    g2_pass = (
        bpd_ok_d4
        and w_d4_b2 >= 12
        and w_d4_b3 >= 12
        and (
            prose_summary["had_D4_b2"]["mean_nll_nats"]
            < prose_summary["had_Z_b2"]["mean_nll_nats"]
        )
        and (
            prose_summary["had_D4_b3"]["mean_nll_nats"]
            < prose_summary["had_Z_b3"]["mean_nll_nats"]
        )
    )
    w_e8_b2 = paired_wins("had_E8_b2", "had_Z_b2")
    w_e8_b3 = paired_wins("had_E8_b3", "had_Z_b3")
    e8_num_b2 = (
        prose_summary["had_E8_b2"]["mean_k_rel_mse"]
        + prose_summary["had_E8_b2"]["mean_v_rel_mse"]
    )
    z_den_b2 = max(
        1e-12,
        prose_summary["had_Z_b2"]["mean_k_rel_mse"]
        + prose_summary["had_Z_b2"]["mean_v_rel_mse"],
    )
    e8_mse_cut_b2 = 1.0 - e8_num_b2 / z_den_b2

    e8_num_b3 = (
        prose_summary["had_E8_b3"]["mean_k_rel_mse"]
        + prose_summary["had_E8_b3"]["mean_v_rel_mse"]
    )
    z_den_b3 = max(
        1e-12,
        prose_summary["had_Z_b3"]["mean_k_rel_mse"]
        + prose_summary["had_Z_b3"]["mean_v_rel_mse"],
    )
    e8_mse_cut_b3 = 1.0 - e8_num_b3 / z_den_b3

    bpd_ok_e8 = (
        prose_summary["had_E8_b2"]["mean_emp_bpd"]
        <= prose_summary["had_Z_b2"]["mean_emp_bpd"] + 0.05
        and prose_summary["had_E8_b3"]["mean_emp_bpd"]
        <= prose_summary["had_Z_b3"]["mean_emp_bpd"] + 0.05
    )
    g3_pass = (
        bpd_ok_e8
        and w_e8_b2 >= 12
        and w_e8_b3 >= 12
        and (
            prose_summary["had_E8_b2"]["mean_nll_nats"]
            < prose_summary["had_Z_b2"]["mean_nll_nats"]
        )
        and (
            prose_summary["had_E8_b3"]["mean_nll_nats"]
            < prose_summary["had_Z_b3"]["mean_nll_nats"]
        )
        and e8_mse_cut_b2 >= 0.08
        and e8_mse_cut_b3 >= 0.08
    )
    g4_pass = (
        prose_summary["sph_halfcube_4d"]["mean_nll_nats"]
        >= prose_summary["sph_cube_4d"]["mean_nll_nats"] + 0.20
        and prose_summary["sph_halfcube_4d"]["mean_nll_nats"]
        >= prose_summary["sph_24cell_4d"]["mean_nll_nats"] + 0.20
    )
    w_pvq_raw_b2 = paired_wins("pvq_raw_d8_k6", "blkZ_raw_d8_b2")
    w_pvq_had_b2 = paired_wins("pvq_had_d8_k6", "blkZ_had_d8_b2")
    g5_pass = (
        w_pvq_raw_b2 >= 12
        and (
            prose_summary["pvq_raw_d8_k6"]["mean_nll_nats"]
            < prose_summary["blkZ_raw_d8_b2"]["mean_nll_nats"]
        )
        and (
            prose_summary["pvq_raw_d8_k6"]["mean_nll_nats"]
            < prose_summary["blkZ_had_d8_b2"]["mean_nll_nats"]
        )
    )
    w_cm_raw_b2 = paired_wins("cubemap_raw_d8_b2", "blkZ_raw_d8_b2")
    w_cm_had_b2 = paired_wins("cubemap_had_d8_b2", "blkZ_had_d8_b2")
    g6_pass = (
        w_cm_raw_b2 >= 12
        and (
            prose_summary["cubemap_raw_d8_b2"]["mean_nll_nats"]
            < prose_summary["blkZ_raw_d8_b2"]["mean_nll_nats"]
        )
    )

    w_h24_hc = paired_wins("sph_had_24cell_4d", "sph_had_cube_4d")
    w_rd4_rz_b2 = paired_wins("raw_D4_b2", "raw_Z_b2")
    w_rd4_rz_b3 = paired_wins("raw_D4_b3", "raw_Z_b3")
    w_he8_hd4_b2 = paired_wins("had_E8_b2", "had_D4_b2")
    w_he8_hd4_b3 = paired_wins("had_E8_b3", "had_D4_b3")

    report = {
        "schema_version": "pvft-d4-e8-polytope-kv-01/v1",
        "experiment_id": "PVFT-D4-E8-POLYTOPE-KV-01",
        "model_dir": args.model_dir,
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(device),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "lattice_math_selftest": selftest,
        "kill_gates": {
            "G1_RAW_24CELL_BEATS_HADAMARD_CUBE_1BIT": {
                "verdict": "SURVIVED" if g1_pass else "FALSIFIED",
                "raw_24cell_pure_acc": p_pure["sph_24cell_4d"]["acc"],
                "had_cube_pure_acc": p_pure["sph_had_cube_4d"]["acc"],
                "raw_24cell_prose_nll": (
                    prose_summary["sph_24cell_4d"]["mean_nll_nats"]
                ),
                "had_cube_prose_nll": (
                    prose_summary["sph_had_cube_4d"]["mean_nll_nats"]
                ),
                "had_24cell_prose_nll": (
                    prose_summary["sph_had_24cell_4d"]["mean_nll_nats"]
                ),
                "had_24cell_vs_had_cube_doc_wins": f"{w_h24_hc}/{n_docs_done}",
            },
            "G2_HAD_D4_MATCHED_BPE_BEATS_HAD_Z": {
                "verdict": "SURVIVED" if g2_pass else "FALSIFIED",
                "b2_doc_wins": f"{w_d4_b2}/{n_docs_done}",
                "b3_doc_wins": f"{w_d4_b3}/{n_docs_done}",
                "bpd_no_cheat_ok": bpd_ok_d4,
                "raw_d4_vs_raw_z_b2_wins": f"{w_rd4_rz_b2}/{n_docs_done}",
                "raw_d4_vs_raw_z_b3_wins": f"{w_rd4_rz_b3}/{n_docs_done}",
            },
            "G3_HAD_E8_MATCHED_BPE_BEATS_HAD_Z": {
                "verdict": "SURVIVED" if g3_pass else "FALSIFIED",
                "b2_doc_wins": f"{w_e8_b2}/{n_docs_done}",
                "b3_doc_wins": f"{w_e8_b3}/{n_docs_done}",
                "e8_mse_cut_b2_pct": round(100.0 * e8_mse_cut_b2, 2),
                "e8_mse_cut_b3_pct": round(100.0 * e8_mse_cut_b3, 2),
                "bpd_no_cheat_ok": bpd_ok_e8,
                "had_e8_vs_had_d4_b2_wins": f"{w_he8_hd4_b2}/{n_docs_done}",
                "had_e8_vs_had_d4_b3_wins": f"{w_he8_hd4_b3}/{n_docs_done}",
            },
            "G4_PYRAMID_ONLY_BULLSHIT_CONFIRMED": {
                "verdict": "CONFIRMED_GARBAGE" if g4_pass else "NOT_GARBAGE",
                "halfcube_nll": (
                    prose_summary["sph_halfcube_4d"]["mean_nll_nats"]
                ),
                "cube_nll": prose_summary["sph_cube_4d"]["mean_nll_nats"],
                "cell24_nll": prose_summary["sph_24cell_4d"]["mean_nll_nats"],
            },
            "G5_PVQ_L1_PYRAMID_BEATS_MATCHED_BLK8_Z": {
                "verdict": "SURVIVED" if g5_pass else "FALSIFIED",
                "pvq_raw_vs_blkZ_raw_b2_wins": f"{w_pvq_raw_b2}/{n_docs_done}",
                "pvq_had_vs_blkZ_had_b2_wins": f"{w_pvq_had_b2}/{n_docs_done}",
                "pvq_raw_b2_nll": (
                    prose_summary["pvq_raw_d8_k6"]["mean_nll_nats"]
                ),
                "blkZ_raw_b2_nll": (
                    prose_summary["blkZ_raw_d8_b2"]["mean_nll_nats"]
                ),
                "blkZ_had_b2_nll": (
                    prose_summary["blkZ_had_d8_b2"]["mean_nll_nats"]
                ),
                "pvq_raw_b2_bpd": (
                    prose_summary["pvq_raw_d8_k6"]["mean_emp_bpd"]
                ),
            },
            "G6_CUBEMAP_GNOMONIC_BEATS_MATCHED_BLK8_Z": {
                "verdict": "SURVIVED" if g6_pass else "FALSIFIED",
                "cm_raw_vs_blkZ_raw_b2_wins": f"{w_cm_raw_b2}/{n_docs_done}",
                "cm_had_vs_blkZ_had_b2_wins": f"{w_cm_had_b2}/{n_docs_done}",
                "cm_raw_b2_nll": (
                    prose_summary["cubemap_raw_d8_b2"]["mean_nll_nats"]
                ),
                "blkZ_raw_b2_nll": (
                    prose_summary["blkZ_raw_d8_b2"]["mean_nll_nats"]
                ),
                "blkZ_had_b2_nll": (
                    prose_summary["blkZ_had_d8_b2"]["mean_nll_nats"]
                ),
                "cm_raw_b2_bpd": (
                    prose_summary["cubemap_raw_d8_b2"]["mean_emp_bpd"]
                ),
            },
        },
        "benchmark_a_k16_recall": bench_a,
        "benchmark_b_dec2026_prose": {
            "n_docs": n_docs_done,
            "arms": prose_summary,
        },
    }

    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_p.write_bytes(raw)
    summary = {
        "status": "COMPLETE",
        "elapsed_s": report["elapsed_s"],
        "out_json": str(out_p),
        "sha256": sha256_bytes(raw),
        "kill_gates": {
            k: v["verdict"] for k, v in report["kill_gates"].items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
