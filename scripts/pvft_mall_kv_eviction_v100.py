#!/usr/bin/env python3
"""
PVFT-MALL-KV-01 (Live GPU Silicon — Frozen Qwen3.5-4B on Quincy V100)
Tests Anchor-Store Spillover Externality (Pashigian-Gould 1998), Huff Gravity Softmax (1964),
Dead-Mall Co-Tenancy Collapse, and Strip-Mall Direct Bay Access directly on real KV cache eviction!

Zero mocks, zero weight changes, strict anti-strawman baselines (LRU, StreamingLLM Sink4+LRU,
H2O Direct Attention) + causal Dead-Mall falsifier (evict top 5% anchors vs bottom 5% peripherals)
+ Strip-Mall PVS Bay at matched 25% KV budget.

Tested across TWO real benchmarks:
  A. K=16 Multi-Entity Fact Recall embedded in post-cutoff UncheatableEval Dec 2026 prose (N=32 queries)
  B. Real Post-Cutoff UncheatableEval Dec 2026 Open-Domain Prose Continuation NLL/BPB (16 held-out docs)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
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
    "YARROW", "ZENITH", "ASTRAL", "BOREAL", "CYGNUS", "DRACO", "ECLIPSE", "FORNAX",
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def exact_mcnemar_p(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> float:
    b = sum(1 for x, y in zip(a_ok, b_ok) if (not x) and y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if x and (not y))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2.0 * tail) / (2.0 ** n))


def find_tock_layers(model: torch.nn.Module) -> List[int]:
    cfg = getattr(model, "config", None)
    tc = getattr(cfg, "text_config", cfg)
    ltypes = getattr(tc, "layer_types", None)
    if ltypes:
        idx = [i for i, lt in enumerate(ltypes) if "full" in str(lt)]
        if idx:
            return idx
    return [i for i, ly in enumerate(model.model.layers) if hasattr(ly, "self_attn")]


def find_gdn_layers(model: torch.nn.Module) -> List[int]:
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
    """Physically evicts non-kept KV positions from every TOCK layer (true VRAM/token budget reduction)."""
    tc = getattr(model.model, "config", getattr(model.config, "text_config", model.config))
    dst = DynamicCache(config=tc)
    idx_t = torch.tensor(sorted(set(int(i) for i in keep_indices)), device=device, dtype=torch.long)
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
            rec_t = raw_rec.get(0) if isinstance(raw_rec, dict) else (raw_rec[0] if isinstance(raw_rec, list) else raw_rec)
            conv_t = raw_conv.get(0) if isinstance(raw_conv, dict) else (raw_conv[0] if isinstance(raw_conv, list) else raw_conv)
            if isinstance(rec_t, torch.Tensor) and isinstance(conv_t, torch.Tensor):
                if hasattr(ly_d, "update_conv_state") and hasattr(ly_d, "update_recurrent_state"):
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
def prefill_with_anchor_scores(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    tock_layers: Sequence[int],
    device: torch.device,
) -> Tuple[Any, Dict[str, List[float]], Dict[str, float]]:
    """
    Runs ONE real eager prefill on prefix_ids [1, L] with streaming hooks on TOCK self_attn to extract:
      - Full DynamicCache
      - Direct attention received D_j = sum_{i >= j} A_{ij} (H2O Heavy-Hitter score, zero query peek!)
      - Pashigian-Gould 2-hop Anchor Spillover Externality:
          E_j = D_j + norm(sum_{i > j} A_{ij} * D_i)
      - Huff Gravity Long-Range Anchor Spillover:
          E_j^Huff = D_j + norm(sum_{i > j} A_{ij} * log(1 + i - j) * D_i)
      - Huff Gravity Entropy (mean attention entropy across TOCK layers)
    """
    ids = prefix_ids.to(device)
    L = int(ids.shape[1])
    pos = torch.arange(0, L, device=device, dtype=torch.long).unsqueeze(0)

    a_sum = torch.zeros((L, L), device=device, dtype=torch.float32)
    n_tock_att = 0
    entropies: List[float] = []

    def _attn_hook(_mod, _inp, output):
        nonlocal n_tock_att
        if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
            return
        a = output[1]  # [1, n_heads, L, L]
        a_mean = a[0].float().mean(dim=0)
        a_sum.add_(a_mean)
        n_tock_att += 1
        tail_a = a_mean[L // 2:].clamp(min=1e-12)
        ent = float((-(tail_a * tail_a.log()).sum(dim=-1)).mean().item())
        entropies.append(ent)

    handles = [model.model.layers[l_idx].self_attn.register_forward_hook(_attn_hook) for l_idx in tock_layers]
    try:
        out = model.model(input_ids=ids, position_ids=pos, use_cache=True)
    finally:
        for h in handles:
            h.remove()

    if n_tock_att != len(tock_layers):
        raise RuntimeError(f"Expected {len(tock_layers)} TOCK eager attention matrices, captured {n_tock_att}")

    pkv = out.past_key_values
    a_bar = a_sum / float(n_tock_att)  # [L, L], A_bar[i, j] = attention from query i to key j
    # Direct H2O score D_j = sum_{i >= j} A_bar[i, j]
    d_vec = a_bar.sum(dim=0)  # [L]

    # Pashigian-Gould Anchor Spillover Externality:
    # Strictly downstream (i > j) attention weighted by downstream inline token's own traffic D_i!
    strict_lower = torch.tril(a_bar, diagonal=-1)  # only i > j
    spill_1hop = strict_lower.t() @ d_vec          # [L]: sum_{i > j} A_bar[i, j] * D_i
    spill_norm = spill_1hop * (d_vec.mean() / spill_1hop.mean().clamp(min=1e-8))
    e_anchor = d_vec + spill_norm

    # Huff Gravity Long-Range Cross-Corridor Anchor Spillover: log(1 + (i - j)) reach weight
    idx_col = torch.arange(L, device=device, dtype=torch.float32)
    dist = (idx_col.unsqueeze(1) - idx_col.unsqueeze(0)).clamp(min=0.0)
    huff_w = torch.log1p(dist)
    huff_spill = (strict_lower * huff_w).t() @ d_vec
    huff_norm = huff_spill * (d_vec.mean() / huff_spill.mean().clamp(min=1e-8))
    e_huff = d_vec + huff_norm

    k25 = max(8, int(round(0.25 * L)))
    top_h2o_25 = set(torch.topk(d_vec, k25).indices.cpu().tolist())
    top_anc_25 = set(torch.topk(e_anchor, k25).indices.cpu().tolist())
    top_huf_25 = set(torch.topk(e_huff, k25).indices.cpu().tolist())
    jac_h2o_anc = len(top_h2o_25 & top_anc_25) / max(1, len(top_h2o_25 | top_anc_25))
    jac_h2o_huf = len(top_h2o_25 & top_huf_25) / max(1, len(top_h2o_25 | top_huf_25))

    scores = {
        "h2o_direct": d_vec.cpu().tolist(),
        "mall_anchor_spillover": e_anchor.cpu().tolist(),
        "huff_gravity_anchor": e_huff.cpu().tolist(),
        "mall_pure_spillover": spill_norm.cpu().tolist(),
    }
    diag = {
        "prefix_len": L,
        "n_tock_attns": n_tock_att,
        "huff_mean_entropy": round(sum(entropies) / max(1, len(entropies)), 4),
        "sink4_attn_share": round(float(d_vec[:4].sum().item() / max(1e-9, d_vec.sum().item())), 4),
        "corr_h2o_vs_pure_spill": round(float(torch.corrcoef(torch.stack([d_vec, spill_norm]))[0, 1].item()), 4),
        "jaccard_top25_h2o_vs_anchor": round(jac_h2o_anc, 4),
        "jaccard_top25_h2o_vs_huff": round(jac_h2o_huf, 4),
    }
    del out, a_sum, a_bar, strict_lower, dist, huff_w
    torch.cuda.empty_cache()
    return pkv, scores, diag


def select_keep_indices(L: int, keep_frac: float, policy: str, scores: Dict[str, List[float]], rng: random.Random) -> List[int]:
    k_keep = max(8, min(L, int(round(L * keep_frac))))
    if policy == "full_100":
        return list(range(L))
    if policy == "random_null":
        return sorted(rng.sample(range(L), k_keep))
    if policy == "lru_recency":
        return list(range(L - k_keep, L))
    if policy == "streamingllm_sink4_lru":
        sinks = list(range(min(4, k_keep)))
        rem = k_keep - len(sinks)
        tail = list(range(max(len(sinks), L - rem), L)) if rem > 0 else []
        return sorted(set(sinks + tail))
    if policy == "h2o_direct":
        d = scores["h2o_direct"]
        top = sorted(range(L), key=lambda i: (-d[i], i))[:k_keep]
        return sorted(top)
    if policy == "h2o_plus_recent20":
        # Matched anti-strawman control: 20% local window + 80% top H2O direct
        d = scores["h2o_direct"]
        n_rec = max(4, int(round(0.20 * k_keep)))
        rec_set = set(range(L - n_rec, L))
        rem_cands = [i for i in range(L) if i not in rec_set]
        rem_top = sorted(rem_cands, key=lambda i: (-d[i], i))[:max(0, k_keep - len(rec_set))]
        return sorted(rec_set | set(rem_top))
    if policy == "mall_anchor_spillover":
        e = scores["mall_anchor_spillover"]
        top = sorted(range(L), key=lambda i: (-e[i], i))[:k_keep]
        return sorted(top)
    if policy == "huff_gravity_anchor":
        e = scores["huff_gravity_anchor"]
        top = sorted(range(L), key=lambda i: (-e[i], i))[:k_keep]
        return sorted(top)
    if policy == "mall_anchor_plus_recent20":
        # Matched hybrid: 20% local window + 80% top Anchor-Spillover stores
        e = scores["mall_anchor_spillover"]
        n_rec = max(4, int(round(0.20 * k_keep)))
        rec_set = set(range(L - n_rec, L))
        rem_cands = [i for i in range(L) if i not in rec_set]
        rem_top = sorted(rem_cands, key=lambda i: (-e[i], i))[:max(0, k_keep - len(rec_set))]
        return sorted(rec_set | set(rem_top))
    if policy == "huff_gravity_plus_recent20":
        e = scores["huff_gravity_anchor"]
        n_rec = max(4, int(round(0.20 * k_keep)))
        rec_set = set(range(L - n_rec, L))
        rem_cands = [i for i in range(L) if i not in rec_set]
        rem_top = sorted(rem_cands, key=lambda i: (-e[i], i))[:max(0, k_keep - len(rec_set))]
        return sorted(rec_set | set(rem_top))
    if policy == "kill_top5pct_anchors":
        # Causal Dead-Mall Falsifier: keep 95%, evicting ONLY the top 5% highest-spillover anchors!
        e = scores["mall_anchor_spillover"]
        n_kill = max(4, int(round(0.05 * L)))
        killed = set(sorted(range(L), key=lambda i: (-e[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]
    if policy == "kill_top5pct_anchors_nosink4":
        # Strict non-sink Dead-Mall Falsifier: preserve tokens 0..3 (attention sinks), evict top 5% NON-SINK anchors!
        e = scores["mall_anchor_spillover"]
        n_kill = max(4, int(round(0.05 * L)))
        cands = [i for i in range(4, L)]
        killed = set(sorted(cands, key=lambda i: (-e[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]
    if policy == "kill_bot5pct_peripherals":
        # Matched Control: keep 95%, evicting ONLY the bottom 5% lowest-spillover peripheral inline tokens!
        e = scores["mall_anchor_spillover"]
        n_kill = max(4, int(round(0.05 * L)))
        killed = set(sorted(range(L), key=lambda i: (e[i], i))[:n_kill])
        return [i for i in range(L) if i not in killed]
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
) -> Tuple[str, float]:
    q = query_ids.to(device)
    q_len = int(q.shape[1])
    # Preserve true original RoPE position_ids!
    pos = torch.arange(orig_prefix_len, orig_prefix_len + q_len, device=device, dtype=torch.long).unsqueeze(0)
    bout = model.model(input_ids=q, position_ids=pos, past_key_values=cache, use_cache=True)
    pkv = bout.past_key_values
    logits0 = model.lm_head(bout.last_hidden_state[:, -1:, :])[0, 0, :].float()
    top2 = torch.topk(logits0, k=2).values
    margin = float((top2[0] - top2[1]).item())
    gen = [int(torch.argmax(logits0).item())]
    cur_pos = orig_prefix_len + q_len
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for _ in range(max_new_tokens - 1):
        if eos_id is not None and gen[-1] == eos_id:
            break
        nxt = torch.tensor([[gen[-1]]], device=device, dtype=torch.long)
        npos = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
        b2 = model.model(input_ids=nxt, position_ids=npos, past_key_values=pkv, use_cache=True)
        pkv = b2.past_key_values
        l2 = model.lm_head(b2.last_hidden_state[:, -1:, :])[0, 0, :]
        gen.append(int(torch.argmax(l2).item()))
        cur_pos += 1
        if len(gen) >= 4 and "\n" in tokenizer.decode(gen[-1:]):
            break
    raw = tokenizer.decode(gen, skip_special_tokens=True)
    m = re.search(r"\b([A-Z0-9]{6})\b", raw.upper())
    pred = m.group(1) if m else raw.strip()[:12]
    return pred, margin


@torch.no_grad()
def eval_continuation_nll_from_cache(
    model: torch.nn.Module,
    cache: Any,
    cont_ids: torch.Tensor,
    orig_prefix_len: int,
    device: torch.device,
) -> Tuple[float, int]:
    """Computes exact continuation NLL (nats/token) given evicted KV cache."""
    c = cont_ids.to(device)
    c_len = int(c.shape[1])
    if c_len < 2:
        return 0.0, 0
    inp = c[:, :-1]
    tgt = c[:, 1:]
    pos = torch.arange(orig_prefix_len, orig_prefix_len + c_len - 1, device=device, dtype=torch.long).unsqueeze(0)
    bout = model.model(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
    logits = model.lm_head(bout.last_hidden_state).float()
    loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), tgt.view(-1), reduction="sum")
    return float(loss.item()), int(tgt.numel())


def atomic_pvs_select_bay(bays: Sequence[Dict[str, Any]], query: str) -> Dict[str, Any]:
    tok_re = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
    q_toks = set(tok_re.findall(query.lower()))
    best_bay = bays[0]
    best_sc = -1
    for b in bays:
        h_toks = set(tok_re.findall(b["header"].lower()))
        sc = len(q_toks & h_toks)
        if sc > best_sc:
            best_sc = sc
            best_bay = b
    return best_bay


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/mnt/nvme/models/Qwen3.5-4B")
    ap.add_argument("--corpus-jsonl", default="/mnt/storage16tb/qwen_dyad_g1_ticktock/data/uncheatable_eval_dec2026_v1.jsonl")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    ap.add_argument("--n-prose-docs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    device = torch.device("cuda:0")
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=dtype,
        attn_implementation="eager",
        trust_remote_code=True,
    ).to(device).eval()
    model.requires_grad_(False)

    tock_layers = find_tock_layers(model)
    gdn_layers = find_gdn_layers(model)

    # Load post-cutoff Dec 2026 UncheatableEval prose docs
    docs = []
    with open(args.corpus_jsonl, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                obj = json.loads(ln)
                txt = obj.get("text") or obj.get("content") or ""
                if len(txt) > 600:
                    docs.append(txt)

    # =====================================================================
    # BENCHMARK A: K=16 Multi-Entity Fact Recall (2 docs x 16 = 32 queries!)
    # Tested in BOTH keep_gdn=False (pure TOCK KV cache physics!) AND keep_gdn=True (full hybrid!)
    # =====================================================================
    evict_policies = [
        ("full_100", 1.00),
        ("kill_bot5pct_peripherals", 0.95),
        ("kill_top5pct_anchors_nosink4", 0.95),
        ("kill_top5pct_anchors", 0.95),
        ("random_null_50", 0.50),
        ("lru_recency_50", 0.50),
        ("streamingllm_sink4_lru_50", 0.50),
        ("h2o_direct_50", 0.50),
        ("h2o_plus_recent20_50", 0.50),
        ("mall_anchor_spillover_50", 0.50),
        ("mall_anchor_plus_recent20_50", 0.50),
        ("huff_gravity_anchor_50", 0.50),
        ("huff_gravity_plus_recent20_50", 0.50),
        ("random_null_25", 0.25),
        ("lru_recency_25", 0.25),
        ("streamingllm_sink4_lru_25", 0.25),
        ("h2o_direct_25", 0.25),
        ("h2o_plus_recent20_25", 0.25),
        ("mall_anchor_spillover_25", 0.25),
        ("mall_anchor_plus_recent20_25", 0.25),
        ("huff_gravity_anchor_25", 0.25),
        ("huff_gravity_plus_recent20_25", 0.25),
    ]

    def base_pol_name(tag: str) -> str:
        for suf in ("_50", "_25"):
            if tag.endswith(suf):
                return tag[:-len(suf)]
        return tag

    bench_a_results: Dict[str, Any] = {}
    for gdn_mode_name, keep_gdn in [("pure_tock_kv_only", False), ("hybrid_tock_plus_gdn", True)]:
        hits_by_pol: Dict[str, List[bool]] = {tag: [] for tag, _ in evict_policies}
        hits_by_pol["stripmall_pvs_bay_25"] = []
        diag_list = []

        for doc_i in range(2):
            # Build 4 Strip-Mall Bays (4 entities per bay = 16 entities total, each bay = 25% of enclosed mall!)
            bays = []
            all_entities = []
            for bay_i in range(4):
                bay_lines = []
                bay_ents = []
                for e_j in range(4):
                    idx = bay_i * 4 + e_j
                    ent_id = f"{ENTITY_ROOTS[(doc_i * 16 + idx) % len(ENTITY_ROOTS)]}-{1000 + doc_i * 100 + idx * 7}"
                    code = "".join(rng.choice(CODE_ALPHABET) for _ in range(6))
                    bay_lines.append(f"RECORD {ent_id} AUTH_CODE={code}.")
                    bay_ents.append({"id": ent_id, "code": code, "bay": bay_i})
                # Interleave real post-cutoff prose filler (~250 tokens per bay -> ~1400 tok enclosed mall!)
                filler = docs[(doc_i * 4 + bay_i) % len(docs)][:1100]
                bay_text = "\n".join(bay_lines) + "\n" + filler + "\n"
                bay_header = " ".join(e["id"] for e in bay_ents)
                bays.append({"bay_i": bay_i, "header": bay_header, "text": bay_text, "ents": bay_ents})
                all_entities.extend(bay_ents)

            enclosed_text = "ARCHIVE START.\n" + "\n".join(b["text"] for b in bays)
            pref_ids = tokenizer(enclosed_text, return_tensors="pt", add_special_tokens=True)["input_ids"]
            L_pref = int(pref_ids.shape[1])

            full_pkv, scores, diag = prefill_with_anchor_scores(model, pref_ids, tock_layers, device)
            diag_list.append(diag)

            # Pre-bake Strip-Mall Bays (each bay is strictly ~25% of enclosed mall KV tokens!)
            bay_caches = []
            with torch.no_grad():
                for b in bays:
                    b_ids = tokenizer("ARCHIVE START.\n" + b["text"], return_tensors="pt", add_special_tokens=True)["input_ids"]
                    b_pos = torch.arange(0, int(b_ids.shape[1]), device=device, dtype=torch.long).unsqueeze(0)
                    bo = model.model(input_ids=b_ids.to(device), position_ids=b_pos, use_cache=True)
                    bay_caches.append((bo.past_key_values, int(b_ids.shape[1])))
                    del bo

            # Evaluate all 16 entities across all policies!
            for tag, frac in evict_policies:
                keep_idx = select_keep_indices(L_pref, frac, base_pol_name(tag), scores, random.Random(args.seed + doc_i * 100))
                for ent in all_entities:
                    q_txt = f"\nQuestion: What is the exact 6-character AUTH_CODE for {ent['id']}?\nAnswer: "
                    q_ids = tokenizer(q_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
                    ev_cache = clone_and_evict_kv_cache(model, full_pkv, tock_layers, gdn_layers, keep_idx, device, keep_gdn_state=keep_gdn)
                    pred, _ = eval_greedy_from_cache(model, tokenizer, ev_cache, q_ids, L_pref, device, max_new_tokens=8)
                    hits_by_pol[tag].append(pred == ent["code"])
                    del ev_cache

            # Evaluate Strip-Mall PVS Direct Bay (zero-oracle atomic-ID parking right outside target bay!)
            for ent in all_entities:
                q_txt = f"\nQuestion: What is the exact 6-character AUTH_CODE for {ent['id']}?\nAnswer: "
                q_ids = tokenizer(q_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
                sel_bay = atomic_pvs_select_bay(bays, q_txt)
                b_pkv, b_len = bay_caches[sel_bay["bay_i"]]
                ev_cache = clone_and_evict_kv_cache(model, b_pkv, tock_layers, gdn_layers, list(range(b_len)), device, keep_gdn_state=keep_gdn)
                pred, _ = eval_greedy_from_cache(model, tokenizer, ev_cache, q_ids, b_len, device, max_new_tokens=8)
                hits_by_pol["stripmall_pvs_bay_25"].append(pred == ent["code"])
                del ev_cache

            del full_pkv, bay_caches
            torch.cuda.empty_cache()

        pol_summary = {}
        for tag, arr in hits_by_pol.items():
            pol_summary[tag] = {"hits": sum(arr), "total": len(arr), "acc": round(sum(arr) / max(1, len(arr)), 4)}
        mcn_anchor_vs_h2o_25 = exact_mcnemar_p(hits_by_pol["h2o_direct_25"], hits_by_pol["mall_anchor_spillover_25"])
        mcn_huff_vs_h2o_25 = exact_mcnemar_p(hits_by_pol["h2o_direct_25"], hits_by_pol["huff_gravity_anchor_25"])
        mcn_ancrec_vs_h2orec_25 = exact_mcnemar_p(hits_by_pol["h2o_plus_recent20_25"], hits_by_pol["mall_anchor_plus_recent20_25"])
        mcn_anchor_vs_stream_25 = exact_mcnemar_p(hits_by_pol["streamingllm_sink4_lru_25"], hits_by_pol["mall_anchor_spillover_25"])
        mcn_strip_vs_best_enc_25 = exact_mcnemar_p(hits_by_pol["h2o_direct_25"], hits_by_pol["stripmall_pvs_bay_25"])
        bench_a_results[gdn_mode_name] = {
            "diagnostics": diag_list,
            "policies": pol_summary,
            "mcnemar_p_anchor_vs_h2o_25": round(mcn_anchor_vs_h2o_25, 6),
            "mcnemar_p_huff_vs_h2o_25": round(mcn_huff_vs_h2o_25, 6),
            "mcnemar_p_anchor_rec20_vs_h2o_rec20_25": round(mcn_ancrec_vs_h2orec_25, 6),
            "mcnemar_p_anchor_vs_streamingllm_25": round(mcn_anchor_vs_stream_25, 6),
            "mcnemar_p_stripmall_vs_h2o_25": round(mcn_strip_vs_best_enc_25, 6),
        }

    # =====================================================================
    # BENCHMARK B: Real Post-Cutoff Dec 2026 Prose Continuation NLL (16 docs)
    # =====================================================================
    prose_pols = [
        ("full_100", 1.00),
        ("kill_bot5pct_peripherals", 0.95),
        ("kill_top5pct_anchors_nosink4", 0.95),
        ("kill_top5pct_anchors", 0.95),
        ("random_null_50", 0.50),
        ("lru_recency_50", 0.50),
        ("streamingllm_sink4_lru_50", 0.50),
        ("h2o_direct_50", 0.50),
        ("h2o_plus_recent20_50", 0.50),
        ("mall_anchor_spillover_50", 0.50),
        ("mall_anchor_plus_recent20_50", 0.50),
        ("huff_gravity_anchor_50", 0.50),
        ("huff_gravity_plus_recent20_50", 0.50),
        ("random_null_25", 0.25),
        ("lru_recency_25", 0.25),
        ("streamingllm_sink4_lru_25", 0.25),
        ("h2o_direct_25", 0.25),
        ("h2o_plus_recent20_25", 0.25),
        ("mall_anchor_spillover_25", 0.25),
        ("mall_anchor_plus_recent20_25", 0.25),
        ("huff_gravity_anchor_25", 0.25),
        ("huff_gravity_plus_recent20_25", 0.25),
    ]
    prose_nll_sum = {tag: 0.0 for tag, _ in prose_pols}
    prose_tok_sum = {tag: 0 for tag, _ in prose_pols}
    prose_per_doc: Dict[str, List[float]] = {tag: [] for tag, _ in prose_pols}
    prose_diags = []

    for di in range(min(args.n_prose_docs, len(docs))):
        toks = tokenizer(docs[di], add_special_tokens=True)["input_ids"][:1024]
        if len(toks) < 256:
            continue
        split = len(toks) // 2
        pref = torch.tensor([toks[:split]], dtype=torch.long)
        cont = torch.tensor([toks[split:]], dtype=torch.long)
        full_pkv, scores, diag = prefill_with_anchor_scores(model, pref, tock_layers, device)
        prose_diags.append(diag)

        for tag, frac in prose_pols:
            keep_idx = select_keep_indices(split, frac, base_pol_name(tag), scores, random.Random(args.seed + di * 37))
            ev_cache = clone_and_evict_kv_cache(model, full_pkv, tock_layers, gdn_layers, keep_idx, device, keep_gdn_state=True)
            nll_s, n_t = eval_continuation_nll_from_cache(model, ev_cache, cont, split, device)
            prose_nll_sum[tag] += nll_s
            prose_tok_sum[tag] += n_t
            prose_per_doc[tag].append(nll_s / max(1, n_t))
            del ev_cache
        del full_pkv
        torch.cuda.empty_cache()

    prose_summary = {}
    base_nll = prose_nll_sum["full_100"] / max(1, prose_tok_sum["full_100"])
    for tag, _ in prose_pols:
        mean_nll = prose_nll_sum[tag] / max(1, prose_tok_sum[tag])
        prose_summary[tag] = {
            "mean_nll_nats": round(mean_nll, 6),
            "delta_nll_vs_full": round(mean_nll - base_nll, 6),
            "ppl_mult_vs_full": round(math.exp(min(20.0, mean_nll - base_nll)), 4),
            "n_tokens": prose_tok_sum[tag],
        }

    # Per-doc paired win counts (Anchor & Huff vs H2O at 25% KV)
    n_pd = len(prose_per_doc["full_100"])
    wins_anc_vs_h2o = sum(1 for a, h in zip(prose_per_doc["mall_anchor_spillover_25"], prose_per_doc["h2o_direct_25"]) if a < h)
    wins_huf_vs_h2o = sum(1 for a, h in zip(prose_per_doc["huff_gravity_anchor_25"], prose_per_doc["h2o_direct_25"]) if a < h)
    wins_ancrec_vs_h2orec = sum(1 for a, h in zip(prose_per_doc["mall_anchor_plus_recent20_25"], prose_per_doc["h2o_plus_recent20_25"]) if a < h)

    # Evaluate Pre-Registered Kill Gates!
    d_kill_anc = prose_summary["kill_top5pct_anchors"]["delta_nll_vs_full"]
    d_kill_anc_nosink = prose_summary["kill_top5pct_anchors_nosink4"]["delta_nll_vs_full"]
    d_kill_per = max(1e-6, prose_summary["kill_bot5pct_peripherals"]["delta_nll_vs_full"])
    dead_mall_ratio = d_kill_anc / d_kill_per
    dead_mall_nosink_ratio = d_kill_anc_nosink / d_kill_per
    g1_dead_mall = (dead_mall_ratio >= 5.0) and (
        bench_a_results["pure_tock_kv_only"]["policies"]["kill_top5pct_anchors"]["acc"]
        < bench_a_results["pure_tock_kv_only"]["policies"]["kill_bot5pct_peripherals"]["acc"]
    )
    g1b_nonsink_dead_mall = (dead_mall_nosink_ratio >= 5.0) and (
        bench_a_results["pure_tock_kv_only"]["policies"]["kill_top5pct_anchors_nosink4"]["acc"]
        < bench_a_results["pure_tock_kv_only"]["policies"]["kill_bot5pct_peripherals"]["acc"]
    )

    p_hyb = bench_a_results["hybrid_tock_plus_gdn"]["policies"]
    p_pure = bench_a_results["pure_tock_kv_only"]["policies"]
    # G2 (strict anti-strawman): Pashigian-Gould Anchor-Spillover OR Huff Gravity beats matched H2O_Direct AND StreamingLLM at 25% KV
    best_mall_pure_25 = max(p_pure["mall_anchor_spillover_25"]["acc"], p_pure["huff_gravity_anchor_25"]["acc"])
    best_mall_hyb_25 = max(p_hyb["mall_anchor_spillover_25"]["acc"], p_hyb["huff_gravity_anchor_25"]["acc"])
    g2_anchor_vs_h2o_recall = (
        best_mall_pure_25 >= max(p_pure["h2o_direct_25"]["acc"], p_pure["streamingllm_sink4_lru_25"]["acc"]) + 0.10
    ) or (
        best_mall_hyb_25 >= max(p_hyb["h2o_direct_25"]["acc"], p_hyb["streamingllm_sink4_lru_25"]["acc"]) + 0.10
    )
    best_mall_prose_25 = min(
        prose_summary["mall_anchor_spillover_25"]["mean_nll_nats"],
        prose_summary["huff_gravity_anchor_25"]["mean_nll_nats"],
    )
    g2_anchor_vs_h2o_prose = (
        best_mall_prose_25
        < min(prose_summary["h2o_direct_25"]["mean_nll_nats"], prose_summary["streamingllm_sink4_lru_25"]["mean_nll_nats"]) - 0.01
    )
    g2_pass = g2_anchor_vs_h2o_recall and g2_anchor_vs_h2o_prose

    enc_25_tags = (
        "lru_recency_25",
        "streamingllm_sink4_lru_25",
        "h2o_direct_25",
        "h2o_plus_recent20_25",
        "mall_anchor_spillover_25",
        "mall_anchor_plus_recent20_25",
        "huff_gravity_anchor_25",
        "huff_gravity_plus_recent20_25",
    )
    best_enc_pure_25 = max(p_pure[t]["acc"] for t in enc_25_tags)
    best_enc_hyb_25 = max(p_hyb[t]["acc"] for t in enc_25_tags)
    g3_strip_vs_enclosed = (
        (p_pure["stripmall_pvs_bay_25"]["acc"] >= best_enc_pure_25 + 0.15)
        or (p_hyb["stripmall_pvs_bay_25"]["acc"] >= best_enc_hyb_25 + 0.15)
    )

    report = {
        "schema_version": "pvft-mall-kv-01/v1",
        "experiment_id": "PVFT-MALL-KV-01",
        "model_dir": args.model_dir,
        "dtype": args.dtype,
        "gpu": torch.cuda.get_device_name(device),
        "n_tock_layers": len(tock_layers),
        "n_gdn_layers": len(gdn_layers),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "kill_gates": {
            "G1_DEAD_MALL_COEXTINCTION": {
                "verdict": "SURVIVED" if g1_dead_mall else "FALSIFIED",
                "prose_delta_nll_kill_top5_anchors": d_kill_anc,
                "prose_delta_nll_kill_bot5_peripherals": prose_summary["kill_bot5pct_peripherals"]["delta_nll_vs_full"],
                "damage_ratio_anchor_vs_peripheral": round(dead_mall_ratio, 2),
            },
            "G1B_NONSINK_DEAD_MALL_COEXTINCTION": {
                "verdict": "SURVIVED" if g1b_nonsink_dead_mall else "FALSIFIED",
                "prose_delta_nll_kill_top5_nonsink_anchors": d_kill_anc_nosink,
                "prose_delta_nll_kill_bot5_peripherals": prose_summary["kill_bot5pct_peripherals"]["delta_nll_vs_full"],
                "damage_ratio_nonsink_anchor_vs_peripheral": round(dead_mall_nosink_ratio, 2),
            },
            "G2_PASHIGIAN_GOULD_ANCHOR_BEATS_H2O_AND_STREAMINGLLM_AT_25PCT": {
                "verdict": "SURVIVED" if g2_pass else "FALSIFIED",
                "beats_on_recall": g2_anchor_vs_h2o_recall,
                "beats_on_prose_nll": g2_anchor_vs_h2o_prose,
                "prose_doc_wins_anchor_vs_h2o": f"{wins_anc_vs_h2o}/{n_pd}",
                "prose_doc_wins_huff_vs_h2o": f"{wins_huf_vs_h2o}/{n_pd}",
                "prose_doc_wins_ancrec20_vs_h2orec20": f"{wins_ancrec_vs_h2orec}/{n_pd}",
            },
            "G3_STRIPMALL_PVS_BAY_BEATS_ALL_ENCLOSED_25PCT": {
                "verdict": "SURVIVED" if g3_strip_vs_enclosed else "FALSIFIED",
                "stripmall_pure_acc": p_pure["stripmall_pvs_bay_25"]["acc"],
                "best_enclosed_pure_25_acc": best_enc_pure_25,
                "stripmall_hyb_acc": p_hyb["stripmall_pvs_bay_25"]["acc"],
                "best_enclosed_hyb_25_acc": best_enc_hyb_25,
            },
        },
        "benchmark_a_k16_recall": bench_a_results,
        "benchmark_b_dec2026_prose": {
            "n_docs": len(prose_diags),
            "mean_sink4_attn_share": round(sum(d["sink4_attn_share"] for d in prose_diags) / max(1, len(prose_diags)), 4),
            "mean_corr_h2o_vs_pure_spill": round(sum(d["corr_h2o_vs_pure_spill"] for d in prose_diags) / max(1, len(prose_diags)), 4),
            "mean_jaccard_top25_h2o_vs_anchor": round(sum(d["jaccard_top25_h2o_vs_anchor"] for d in prose_diags) / max(1, len(prose_diags)), 4),
            "mean_jaccard_top25_h2o_vs_huff": round(sum(d["jaccard_top25_h2o_vs_huff"] for d in prose_diags) / max(1, len(prose_diags)), 4),
            "mean_huff_entropy": round(sum(d["huff_mean_entropy"] for d in prose_diags) / max(1, len(prose_diags)), 4),
            "policies": prose_summary,
        },
    }

    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_p.write_bytes(raw)
    print(json.dumps({
        "status": "COMPLETE",
        "elapsed_s": report["elapsed_s"],
        "out_json": str(out_p),
        "sha256": sha256_bytes(raw),
        "kill_gates": {k: v["verdict"] for k, v in report["kill_gates"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
