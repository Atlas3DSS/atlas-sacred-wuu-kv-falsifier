#!/usr/bin/env python3
"""Position-bias deconfound and inverse-anchor KV falsifier for Qwen3.5-4B.

Implements the pre-registered ``PVFT-INVERSE-ANCHOR-KV-01`` falsification
study on frozen ``Qwen3.5-4B`` TOCK full-attention KV caches. Deconfounds the
``0.11x`` opposite eviction signal observed in ``PVFT-MALL-KV-01`` by testing
two competing causal hypotheses:

- ``H_A`` (Early-position cumulative bias): raw cumulative attention
  ``D_j = sum_{i >= j} A_{ij}`` favors early tokens because they receive more
  downstream queries ``(L - j)``; dividing by ``(L - j)`` restores the
  expected eviction damage sign.
- ``H_B`` (Genuine non-sink stopword redundancy): even after position
  normalization, evicting high-mean non-sink tokens hurts less than evicting
  low-mean or high-peakiness tokens.

Benchmarks 29 policies (surgical 5% ablations, 50% KV, and 25% KV budgets)
against StreamingLLM, H2O, and SnapKV-obs16 on K=16 multi-entity recall and
16 post-cutoff ``UncheatableEval Dec 2026`` prose continuation documents.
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
        a_ok: Boolean correctness outcomes for baseline policy A.
        b_ok: Paired boolean correctness outcomes for candidate policy B.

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


def clone_and_evict_kv_cache(
    model: torch.nn.Module,
    src_cache: Any,
    tock_layers: Sequence[int],
    gdn_layers: Sequence[int],
    keep_indices: Sequence[int],
    device: torch.device,
    keep_gdn_state: bool = True,
) -> Any:
    """Physically evict non-selected KV positions from every TOCK layer.

    Args:
        model: Frozen causal language model providing the text configuration.
        src_cache: Source prefill ``DynamicCache``.
        tock_layers: Indices of full-attention layers to slice.
        gdn_layers: Indices of linear-attention layers whose recurrent and
            convolutional states are optionally copied.
        keep_indices: Prefix token indices to retain in every TOCK layer.
        device: Execution device for index selection.
        keep_gdn_state: Whether to copy GDN recurrent/conv states into the
            cloned cache (hybrid mode) or omit them (pure-TOCK mode).

    Returns:
        New ``DynamicCache`` containing only ``keep_indices`` in TOCK layers.
    """
    tc = getattr(
        model.model,
        "config",
        getattr(model.config, "text_config", model.config),
    )
    dst = DynamicCache(config=tc)
    idx_sorted = sorted(set(int(i) for i in keep_indices))
    idx_t = torch.tensor(idx_sorted, device=device, dtype=torch.long)
    for l_idx in tock_layers:
        ly_s = src_cache.layers[l_idx]
        k_sel = ly_s.keys.index_select(2, idx_t).clone()
        v_sel = ly_s.values.index_select(2, idx_t).clone()
        dst.update(k_sel, v_sel, l_idx)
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
    return dst


@torch.no_grad()
def prefill_with_deconfounded_scores(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    tock_layers: Sequence[int],
    device: torch.device,
) -> Tuple[Any, Dict[str, List[float]], Dict[str, float]]:
    """Run an eager prefill and compute position-deconfounded KV scores.

    Computes raw cumulative H2O ``D_j``, downstream-count-normalized mean
    attention ``M_j = D_j / (L - j)``, strictly downstream peakiness
    ``max / (mean + 1e-6)``, SnapKV observation-window attention, and each
    score's non-sink correlation with token position.

    Args:
        model: Frozen causal language model loaded with eager attention.
        prefix_ids: Prefix token IDs of shape ``[1, L]``.
        tock_layers: Indices of full-attention layers to hook.
        device: Execution device.

    Returns:
        Tuple ``(past_key_values, scores, diagnostics)``.

    Raises:
        RuntimeError: If fewer than ``len(tock_layers)`` eager attention
            matrices are captured by forward hooks.
    """
    ids = prefix_ids.to(device)
    L = int(ids.shape[1])
    pos = torch.arange(0, L, device=device, dtype=torch.long).unsqueeze(0)

    a_sum = torch.zeros((L, L), device=device, dtype=torch.float32)
    n_tock = 0

    def _hook(_mod: Any, _inp: Any, output: Any) -> None:
        """Accumulate head-averaged eager attention weights across TOCK layers.

        Args:
            _mod: Hooked self-attention module (unused).
            _inp: Forward inputs tuple (unused).
            output: Attention forward output tuple containing weights at ``1``.
        """
        nonlocal n_tock
        if not isinstance(output, tuple) or len(output) < 2:
            return
        if output[1] is None:
            return
        a_sum.add_(output[1][0].float().mean(dim=0))
        n_tock += 1

    handles = [
        model.model.layers[l_idx].self_attn.register_forward_hook(_hook)
        for l_idx in tock_layers
    ]
    try:
        out = model.model(input_ids=ids, position_ids=pos, use_cache=True)
    finally:
        for h in handles:
            h.remove()

    if n_tock != len(tock_layers):
        raise RuntimeError(
            f"Expected {len(tock_layers)} TOCK eager attention matrices, "
            f"got {n_tock}"
        )

    pkv = out.past_key_values
    a_bar = a_sum / float(n_tock)

    d_raw = a_bar.sum(dim=0)
    downstream_cnt = torch.arange(L, 0, -1, device=device, dtype=torch.float32)
    m_posnorm = d_raw / downstream_cnt

    strict_lower = torch.tril(a_bar, diagonal=-1)
    max_down = strict_lower.amax(dim=0)
    down_cnt_strict = (downstream_cnt - 1.0).clamp(min=1.0)
    mean_down = strict_lower.sum(dim=0) / down_cnt_strict
    peakiness = max_down / (mean_down + 1e-6)

    obs_w = min(16, max(4, L // 16))
    snapkv_obs = a_bar[L - obs_w:, :].sum(dim=0)

    pos_f = torch.arange(L, device=device, dtype=torch.float32)
    corr_raw_pos = float(
        torch.corrcoef(torch.stack([d_raw[4:], pos_f[4:]]))[0, 1].item()
    )
    corr_posnorm_pos = float(
        torch.corrcoef(torch.stack([m_posnorm[4:], pos_f[4:]]))[0, 1].item()
    )
    corr_peak_pos = float(
        torch.corrcoef(torch.stack([peakiness[4:], pos_f[4:]]))[0, 1].item()
    )

    scores = {
        "raw_h2o": d_raw.cpu().tolist(),
        "posnorm_mean": m_posnorm.cpu().tolist(),
        "max_down": max_down.cpu().tolist(),
        "peakiness": peakiness.cpu().tolist(),
        "snapkv_obs16": snapkv_obs.cpu().tolist(),
    }
    diag = {
        "prefix_len": L,
        "corr_raw_h2o_vs_pos_nosink4": round(corr_raw_pos, 4),
        "corr_posnorm_vs_pos_nosink4": round(corr_posnorm_pos, 4),
        "corr_peakiness_vs_pos_nosink4": round(corr_peak_pos, 4),
    }
    del out, a_sum, a_bar, strict_lower
    torch.cuda.empty_cache()
    return pkv, scores, diag


def select_indices(
    L: int,
    keep_frac: float,
    policy: str,
    scores: Dict[str, List[float]],
) -> List[int]:
    """Select sorted prefix token indices to keep under a deconfound policy.

    Args:
        L: Prefix sequence length.
        keep_frac: Fraction of prefix tokens to retain in ``(0, 1]``.
        policy: Base policy identifier (without ``_50``/``_25`` suffix).
        scores: Per-token score vectors returned by
            :func:`prefill_with_deconfounded_scores`.

    Returns:
        Sorted list of retained token indices in ``[0, L)``.

    Raises:
        ValueError: If ``policy`` is not recognized.
    """
    k_keep = max(8, min(L, int(round(L * keep_frac))))
    sinks = list(range(min(4, k_keep)))
    non_sinks = list(range(len(sinks), L))

    if policy == "full_100":
        return list(range(L))
    if policy == "kill_bot5_raw_nosink4":
        n_kill = max(4, int(round(0.05 * L)))
        sc = scores["raw_h2o"]
        killed = set(sorted(non_sinks, key=lambda i: (sc[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]
    if policy == "kill_top5_raw_nosink4":
        n_kill = max(4, int(round(0.05 * L)))
        sc = scores["raw_h2o"]
        killed = set(sorted(non_sinks, key=lambda i: (-sc[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]
    if policy == "kill_bot5_posnorm_nosink4":
        n_kill = max(4, int(round(0.05 * L)))
        sc = scores["posnorm_mean"]
        killed = set(sorted(non_sinks, key=lambda i: (sc[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]
    if policy == "kill_top5_posnorm_nosink4":
        n_kill = max(4, int(round(0.05 * L)))
        sc = scores["posnorm_mean"]
        killed = set(sorted(non_sinks, key=lambda i: (-sc[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]
    if policy == "kill_bot5_peakiness_nosink4":
        n_kill = max(4, int(round(0.05 * L)))
        sc = scores["peakiness"]
        killed = set(sorted(non_sinks, key=lambda i: (sc[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]
    if policy == "kill_top5_peakiness_nosink4":
        n_kill = max(4, int(round(0.05 * L)))
        sc = scores["peakiness"]
        killed = set(sorted(non_sinks, key=lambda i: (-sc[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]

    rem = max(0, k_keep - len(sinks))
    if policy == "streamingllm_sink4_lru":
        tail = list(range(max(len(sinks), L - rem), L)) if rem > 0 else []
        return sorted(set(sinks + tail))
    if policy == "h2o_direct":
        sc = scores["raw_h2o"]
        return sorted(sorted(range(L), key=lambda i: (-sc[i], i))[:k_keep])
    if policy == "sink4_invert_h2o":
        sc = scores["raw_h2o"]
        pick = sorted(non_sinks, key=lambda i: (sc[i], -i))[:rem]
        return sorted(set(sinks + pick))
    if policy == "sink4_posnorm_high":
        sc = scores["posnorm_mean"]
        pick = sorted(non_sinks, key=lambda i: (-sc[i], i))[:rem]
        return sorted(set(sinks + pick))
    if policy == "sink4_posnorm_invert":
        sc = scores["posnorm_mean"]
        pick = sorted(non_sinks, key=lambda i: (sc[i], -i))[:rem]
        return sorted(set(sinks + pick))
    if policy == "sink4_peakiness_high":
        sc = scores["peakiness"]
        pick = sorted(non_sinks, key=lambda i: (-sc[i], i))[:rem]
        return sorted(set(sinks + pick))
    if policy == "sink4_snapkv_obs16":
        obs_w = min(16, rem)
        obs = list(range(L - obs_w, L))
        fixed = set(sinks + obs)
        cands = [i for i in range(L) if i not in fixed]
        sc = scores["snapkv_obs16"]
        need = max(0, k_keep - len(fixed))
        extra = sorted(cands, key=lambda i: (-sc[i], i))[:need]
        return sorted(fixed | set(extra))
    if policy.startswith("sink4_lru50_"):
        n_rec = max(4, rem // 2)
        rec = list(range(L - n_rec, L))
        fixed = set(sinks + rec)
        cands = [i for i in range(L) if i not in fixed]
        need = max(0, k_keep - len(fixed))
        if policy == "sink4_lru50_posnorm_high":
            sc = scores["posnorm_mean"]
            extra = sorted(cands, key=lambda i: (-sc[i], i))[:need]
        elif policy == "sink4_lru50_posnorm_invert":
            sc = scores["posnorm_mean"]
            extra = sorted(cands, key=lambda i: (sc[i], -i))[:need]
        elif policy == "sink4_lru50_peakiness":
            sc = scores["peakiness"]
            extra = sorted(cands, key=lambda i: (-sc[i], i))[:need]
        elif policy == "sink4_lru50_snapkv":
            sc = scores["snapkv_obs16"]
            extra = sorted(cands, key=lambda i: (-sc[i], i))[:need]
        else:
            raise ValueError(policy)
        return sorted(fixed | set(extra))
    raise ValueError(f"Unknown policy: {policy}")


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
    """Greedily decode a 6-character authorization code from an evicted cache.

    Args:
        model: Frozen causal language model.
        tokenizer: Hugging Face tokenizer paired with ``model``.
        cache: Evicted ``DynamicCache`` representing the prefix.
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
        cache: Evicted ``DynamicCache`` representing the prefix.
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
    """Parse CLI arguments and run the ``PVFT-INVERSE-ANCHOR-KV-01`` sweep.

    Writes the structured JSON evidence report to ``--out-json`` and prints a
    compact JSON completion summary with SHA-256 hash and kill-gate verdicts.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--corpus-jsonl", default=DEFAULT_CORPUS_JSONL)
    ap.add_argument("--out-json", required=True)
    ap.add_argument(
        "--dtype", choices=["fp32", "fp16", "bf16"], default="fp32"
    )
    ap.add_argument("--n-prose-docs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    t0 = time.perf_counter()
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
        attn_implementation="eager",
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

    policies = [
        ("full_100", 1.00),
        ("kill_bot5_raw_nosink4", 0.95),
        ("kill_top5_raw_nosink4", 0.95),
        ("kill_bot5_posnorm_nosink4", 0.95),
        ("kill_top5_posnorm_nosink4", 0.95),
        ("kill_bot5_peakiness_nosink4", 0.95),
        ("kill_top5_peakiness_nosink4", 0.95),
        ("streamingllm_sink4_lru_50", 0.50),
        ("h2o_direct_50", 0.50),
        ("sink4_invert_h2o_50", 0.50),
        ("sink4_posnorm_high_50", 0.50),
        ("sink4_posnorm_invert_50", 0.50),
        ("sink4_peakiness_high_50", 0.50),
        ("sink4_snapkv_obs16_50", 0.50),
        ("sink4_lru50_posnorm_high_50", 0.50),
        ("sink4_lru50_posnorm_invert_50", 0.50),
        ("sink4_lru50_peakiness_50", 0.50),
        ("sink4_lru50_snapkv_50", 0.50),
        ("streamingllm_sink4_lru_25", 0.25),
        ("h2o_direct_25", 0.25),
        ("sink4_invert_h2o_25", 0.25),
        ("sink4_posnorm_high_25", 0.25),
        ("sink4_posnorm_invert_25", 0.25),
        ("sink4_peakiness_high_25", 0.25),
        ("sink4_snapkv_obs16_25", 0.25),
        ("sink4_lru50_posnorm_high_25", 0.25),
        ("sink4_lru50_posnorm_invert_25", 0.25),
        ("sink4_lru50_peakiness_25", 0.25),
        ("sink4_lru50_snapkv_25", 0.25),
    ]

    def base_name(tag: str) -> str:
        """Strip ``_50`` or ``_25`` budget suffixes from a policy tag.

        Args:
            tag: Full policy tag string.

        Returns:
            Base policy name accepted by :func:`select_indices`.
        """
        for suf in ("_50", "_25"):
            if tag.endswith(suf):
                return tag[:-len(suf)]
        return tag

    # =====================================================================
    # BENCHMARK A: K=16 Fact Recall (32 queries; pure_tock + hybrid)
    # =====================================================================
    bench_a: Dict[str, Any] = {}
    modes = [("pure_tock_kv_only", False), ("hybrid_tock_plus_gdn", True)]
    for gdn_mode, keep_gdn in modes:
        hits: Dict[str, List[bool]] = {tag: [] for tag, _ in policies}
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
                    lines.append(docs[filler_idx][:1100])
            text = "ARCHIVE START.\n" + "\n".join(lines) + "\n"
            pref_ids = tokenizer(
                text, return_tensors="pt", add_special_tokens=True
            )["input_ids"]
            L_pref = int(pref_ids.shape[1])
            full_pkv, scores, _ = prefill_with_deconfounded_scores(
                model, pref_ids, tock_layers, device
            )
            for tag, frac in policies:
                keep_idx = select_indices(L_pref, frac, base_name(tag), scores)
                for ent in ents:
                    q_txt = (
                        "\nQuestion: What is the exact 6-character "
                        f"AUTH_CODE for {ent['id']}?\nAnswer: "
                    )
                    q_ids = tokenizer(
                        q_txt, return_tensors="pt", add_special_tokens=False
                    )["input_ids"]
                    ev_cache = clone_and_evict_kv_cache(
                        model,
                        full_pkv,
                        tock_layers,
                        gdn_layers,
                        keep_idx,
                        device,
                        keep_gdn_state=keep_gdn,
                    )
                    pred = eval_greedy_from_cache(
                        model,
                        tokenizer,
                        ev_cache,
                        q_ids,
                        L_pref,
                        device,
                        max_new_tokens=8,
                    )
                    hits[tag].append(pred == ent["code"])
                    del ev_cache
            del full_pkv
            torch.cuda.empty_cache()

        bench_a[gdn_mode] = {
            tag: {
                "hits": sum(arr),
                "total": len(arr),
                "acc": round(sum(arr) / max(1, len(arr)), 4),
            }
            for tag, arr in hits.items()
        }

    # =====================================================================
    # BENCHMARK B: 16 Post-Cutoff Dec 2026 Prose Docs
    # =====================================================================
    nll_sum = {tag: 0.0 for tag, _ in policies}
    tok_sum = {tag: 0 for tag, _ in policies}
    per_doc: Dict[str, List[float]] = {tag: [] for tag, _ in policies}
    diags = []

    for di in range(min(args.n_prose_docs, len(docs))):
        toks = tokenizer(docs[di], add_special_tokens=True)["input_ids"][:1024]
        if len(toks) < 256:
            continue
        split = len(toks) // 2
        pref = torch.tensor([toks[:split]], dtype=torch.long)
        cont = torch.tensor([toks[split:]], dtype=torch.long)
        full_pkv, scores, diag = prefill_with_deconfounded_scores(
            model, pref, tock_layers, device
        )
        diags.append(diag)
        for tag, frac in policies:
            keep_idx = select_indices(split, frac, base_name(tag), scores)
            ev_cache = clone_and_evict_kv_cache(
                model,
                full_pkv,
                tock_layers,
                gdn_layers,
                keep_idx,
                device,
                keep_gdn_state=True,
            )
            ns, nt = eval_continuation_nll_from_cache(
                model, ev_cache, cont, split, device
            )
            nll_sum[tag] += ns
            tok_sum[tag] += nt
            per_doc[tag].append(ns / max(1, nt))
            del ev_cache
        del full_pkv
        torch.cuda.empty_cache()

    base_nll = nll_sum["full_100"] / max(1, tok_sum["full_100"])
    prose_summary = {}
    for tag, _ in policies:
        mn = nll_sum[tag] / max(1, tok_sum[tag])
        prose_summary[tag] = {
            "mean_nll_nats": round(mn, 6),
            "delta_nll_vs_full": round(mn - base_nll, 6),
            "ppl_mult_vs_full": round(math.exp(min(20.0, mn - base_nll)), 4),
            "n_tokens": tok_sum[tag],
        }

    def wins(a: str, b: str) -> int:
        """Count held-out docs where policy ``a`` has lower NLL than ``b``.

        Args:
            a: Candidate policy tag.
            b: Baseline policy tag.

        Returns:
            Number of paired documents where ``per_doc[a] < per_doc[b]``.
        """
        return sum(1 for x, y in zip(per_doc[a], per_doc[b]) if x < y)

    n_docs = len(diags)
    d_top_raw = prose_summary["kill_top5_raw_nosink4"]["delta_nll_vs_full"]
    d_bot_raw = max(
        1e-6, prose_summary["kill_bot5_raw_nosink4"]["delta_nll_vs_full"]
    )
    d_top_pn = prose_summary["kill_top5_posnorm_nosink4"]["delta_nll_vs_full"]
    d_bot_pn_raw = prose_summary["kill_bot5_posnorm_nosink4"][
        "delta_nll_vs_full"
    ]
    d_bot_pn = max(1e-6, d_bot_pn_raw)
    d_top_pk = prose_summary["kill_top5_peakiness_nosink4"][
        "delta_nll_vs_full"
    ]
    d_bot_pk = max(
        1e-6, prose_summary["kill_bot5_peakiness_nosink4"]["delta_nll_vs_full"]
    )

    ratio_raw = d_top_raw / d_bot_raw
    ratio_pn = d_top_pn / d_bot_pn
    ratio_pk = d_top_pk / d_bot_pk

    g1_survives_deconfound = ratio_pn < 0.5

    inv_cands_25 = [
        "sink4_invert_h2o_25",
        "sink4_posnorm_invert_25",
        "sink4_peakiness_high_25",
        "sink4_lru50_posnorm_invert_25",
        "sink4_lru50_peakiness_25",
    ]
    stream_nll_25 = prose_summary["streamingllm_sink4_lru_25"]["mean_nll_nats"]
    g2_winners = [
        c
        for c in inv_cands_25
        if wins(c, "streamingllm_sink4_lru_25") >= 12
        and prose_summary[c]["mean_nll_nats"] < stream_nll_25
    ]
    g2_pass = len(g2_winners) > 0

    p_pure = bench_a["pure_tock_kv_only"]
    p_hyb = bench_a["hybrid_tock_plus_gdn"]
    all_new_25 = inv_cands_25 + [
        "sink4_posnorm_high_25",
        "sink4_lru50_posnorm_high_25",
    ]
    base_pure_25 = max(
        p_pure["h2o_direct_25"]["acc"],
        p_pure["streamingllm_sink4_lru_25"]["acc"],
    )
    base_hyb_25 = max(
        p_hyb["h2o_direct_25"]["acc"],
        p_hyb["streamingllm_sink4_lru_25"]["acc"],
    )
    g3_winners_pure = [
        c
        for c in all_new_25
        if p_pure[c]["acc"] >= base_pure_25 + 0.10
        and p_pure[c]["acc"] >= p_pure["sink4_snapkv_obs16_25"]["acc"]
    ]
    g3_winners_hyb = [
        c
        for c in all_new_25
        if p_hyb[c]["acc"] >= base_hyb_25 + 0.10
        and p_hyb[c]["acc"] >= p_hyb["sink4_snapkv_obs16_25"]["acc"]
    ]
    g3_pass = (len(g3_winners_pure) > 0) or (len(g3_winners_hyb) > 0)

    n_den = max(1, n_docs)
    g1_verdict = (
        "SURVIVED_REAL_REDUNDANCY"
        if g1_survives_deconfound
        else "FALSIFIED_POSITION_BIAS"
    )
    snapkv_wins = wins("sink4_snapkv_obs16_25", "streamingllm_sink4_lru_25")
    g3_key = "G3_INVERSE_OR_PEAKINESS_BEATS_H2O_STREAMING_SNAPKV_RECALL_25PCT"

    report = {
        "schema_version": "pvft-inverse-anchor-kv-01/v1",
        "experiment_id": "PVFT-INVERSE-ANCHOR-KV-01",
        "model_dir": args.model_dir,
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(device),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "position_bias_diagnostics": {
            "mean_corr_raw_h2o_vs_pos_nosink4": round(
                sum(d["corr_raw_h2o_vs_pos_nosink4"] for d in diags) / n_den,
                4,
            ),
            "mean_corr_posnorm_vs_pos_nosink4": round(
                sum(d["corr_posnorm_vs_pos_nosink4"] for d in diags) / n_den,
                4,
            ),
            "mean_corr_peakiness_vs_pos_nosink4": round(
                sum(d["corr_peakiness_vs_pos_nosink4"] for d in diags) / n_den,
                4,
            ),
        },
        "kill_gates": {
            "G1_OPPOSITE_SIGNAL_SURVIVES_POSITION_DECONFOUND": {
                "verdict": g1_verdict,
                "raw_top5_vs_bot5_ratio": round(ratio_raw, 3),
                "posnorm_top5_vs_bot5_ratio": round(ratio_pn, 3),
                "peakiness_top5_vs_bot5_ratio": round(ratio_pk, 3),
                "delta_nll_top5_posnorm": d_top_pn,
                "delta_nll_bot5_posnorm": d_bot_pn_raw,
            },
            "G2_INVERSE_SIGNAL_BEATS_STREAMINGLLM_PROSE_25PCT": {
                "verdict": "SURVIVED" if g2_pass else "FALSIFIED",
                "winners": g2_winners,
                "wins_vs_streamingllm_25": {
                    c: f"{wins(c, 'streamingllm_sink4_lru_25')}/{n_docs}"
                    for c in inv_cands_25
                },
                "wins_snapkv_vs_streamingllm_25": f"{snapkv_wins}/{n_docs}",
            },
            g3_key: {
                "verdict": "SURVIVED" if g3_pass else "FALSIFIED",
                "winners_pure": g3_winners_pure,
                "winners_hybrid": g3_winners_hyb,
            },
        },
        "benchmark_a_k16_recall": bench_a,
        "benchmark_b_dec2026_prose": {
            "n_docs": n_docs,
            "policies": prose_summary,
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
