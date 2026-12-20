# Atlas KV Geometry & Eviction Falsifier (`PVFT-D4-E8-POLYTOPE-KV-01`, `PVFT-MALL-KV-01`, `PVFT-INVERSE-ANCHOR-KV-01`)

`SPDX-License-Identifier: LicenseRef-MITNC-1.0`

## Plain-English Overview (Who / What / Where / When / Why / What-Not)

- **Who:** Atlas 3D Support Solutions (`Atlas3DSS`), testing KV-cache quantization and eviction claims under an `S=0` zero-trust prior ("assume crap until live silicon proves otherwise").
- **What:** Three pre-registered, zero-weight-edit falsification studies on a frozen LLM KV cache covering 92 total experimental arms:
  1. `PVFT-D4-E8-POLYTOPE-KV-01` (`40` arms): spherical polytopes, Conway-Sloane `D4`/`E8` lattices, Fischer $\ell_1$-pyramid vector quantization (`PVQ`), and gnomonic cube-map projection.
  2. `PVFT-MALL-KV-01` (`23` arms): shopping-mall anchor-spillover KV eviction (Pashigian-Gould 2-hop, Huff gravity) vs. direct bay routing (`Strip-Mall PVS Bay`).
  3. `PVFT-INVERSE-ANCHOR-KV-01` (`29` arms): position-bias deconfound of the `0.11×` inverse-eviction anomaly discovered in Study 2.
- **Where:** Live `Tesla V100-PCIE-32GB` GPU running frozen `Qwen3.5-4B` (`fp32`, 8 full-attention TOCK layers + 24 GDN linear-attention layers), plus CPU-only unit tests for lattice math and sealed SHA-256 verification.
- **When:** Executed and sealed December 19-20, 2026 (`att-7726e764`, `att-efaa49f5`, `att-bb08e441`; Brine Pool ledger timestamp `2026-12-20T00:26:00Z`).
- **Why:** Only `1 / 13` strict pre-registered compound gates survived (`G3` Strip-Mall Direct Bay at `25%` KV: `43.8%` Hybrid vs. `9.4%` best enclosed `25%`, and `31.2%` Pure-TOCK vs. `28.1%` uncompressed `100%` Pure-TOCK, McNemar `p = 0.0391`). Publishing the killed hypotheses alongside the four narrow mechanisms that held (`Strip-Mall PVS Bay`, position-normalized mean attention `M_j = D_j / (L - j)`, raw `24-Cell`, and matched-density `Hadamard + E8` / `PVQ K=16`) prevents wasting engineering effort on redundant projections and position-biased eviction heuristics.
- **What-Not:** Not a production inference engine, not a trained or fine-tuned model, not a kernel benchmark (wall-clock latency and fused CUDA kernels are out of scope), and not a general claim across all model families or long contexts (`> 2K` tokens). All killed hypotheses are logged in [results/brine_pool_kv_falsifications_20261219.json](results/brine_pool_kv_falsifications_20261219.json).

---

## Engineering Specification

### Target System & Hardware

- **Model under test:** Frozen `Qwen3.5-4B` (`fp32`, zero weight edits; `8` full-attention TOCK layers + `24` GDN linear-attention layers).
- **Measured GPU hardware:** `Tesla V100-PCIE-32GB` (`973.73 s` Study 1, `563.93 s` Study 2, `732.56 s` Study 3).
- **CPU verification path:** No GPU required to verify Conway-Sloane `D4`/`E8` second moments, Walsh-Hadamard orthogonality, gnomonic cube-map equivalence, PVQ combinatorial rates, sealed JSON verdicts, and `SHA256SUMS.txt`.
- **Software stack:** Python `>= 3.10` (`pyproject.toml`, `requirements.txt`), `torch>=2.4.0`, `transformers>=5.0.0`. Verified environment: Python `3.12.3`, `torch 2.9.1+cu128`, `transformers 5.13.0`.

### Data Provenance & Known Limitations

- **Prose continuation corpus (`Benchmark B`):** Drawn from a local post-cutoff `UncheatableEval Dec 2026` JSONL file (`uncheatable_eval_dec2026_v1.jsonl`, filtering documents with `len(text) > 600`). Each of the `16` held-out documents is truncated to `<= 1,024` tokens and split 50/50 into a prefix (`<= 512` tokens) and continuation (`<= 512` tokens), yielding `3,138` scored continuation tokens across all 16 documents.
- **Multi-entity exact recall (`Benchmark A`, `K=16`):** Deterministically constructed in-script (seed `20261219`) from `32` entity roots (`ENTITY_ROOTS`) and random 6-character alphanumeric codes (`CODE_ALPHABET`), producing `2` archive documents × `16` entities = `32` exact-match queries interleaved with `UncheatableEval Dec 2026` prose filler (`1,000-1,100` chars per 4-entity block; enclosed prefix lengths `1,670` and `1,761` tokens in Study 2). Evaluated in both `pure_tock_kv_only` (GDN state zeroed) and `hybrid_tock_plus_gdn` (GDN state preserved) modes.
- **Known limitations:**
  1. Single frozen 4B hybrid architecture (`Qwen3.5-4B`) in `fp32`; behavior on pure full-attention transformers, larger scales, or `bf16`/`fp16` activations was not measured in the sealed runs.
  2. Small evaluation sample sizes (`N=16` prose documents / `3,138` continuation tokens; `N=32` recall queries) and short prefixes (`512-1,761` tokens).
  3. Recall uses synthetic `RECORD <ID> AUTH_CODE=<CODE>` prompts and atomic ID token matching for Strip-Mall bay selection (`atomic_pvs_select_bay`).
  4. External model weights (`Qwen3.5-4B`) and the `UncheatableEval Dec 2026` JSONL file are not redistributed in this repository; users must supply local paths to re-run the GPU sweeps.

### Step-by-Step How to Install & Reproduce

```sh
# 1. Clone the repository and create an isolated Python >= 3.10 environment
git clone https://github.com/Atlas3DSS/atlas-sacred-wuu-kv-falsifier.git
cd atlas-sacred-wuu-kv-falsifier
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Verify sealed SHA-256 hashes (all evidence JSONs, scripts, tests, docs)
sha256sum -c SHA256SUMS.txt

# 3. Run CPU math invariants & sealed evidence unit tests (no GPU required)
python3 -B -m unittest discover -s tests -v

# 4. Run standalone Conway-Sloane D4/E8 + Hadamard self-test on CPU
python3 -B scripts/pvft_d4_e8_polytope_kv_v100.py --selftest-only

# 5. Re-run live GPU studies (requires local Qwen3.5-4B + UncheatableEval Dec 2026 JSONL)
python3 -B scripts/pvft_d4_e8_polytope_kv_v100.py \
  --model-dir /path/to/Qwen3.5-4B \
  --corpus-jsonl /path/to/uncheatable_eval_dec2026_v1.jsonl \
  --out-json out_polytope.json

python3 -B scripts/pvft_mall_kv_eviction_v100.py \
  --model-dir /path/to/Qwen3.5-4B \
  --corpus-jsonl /path/to/uncheatable_eval_dec2026_v1.jsonl \
  --out-json out_mall.json

python3 -B scripts/pvft_inverse_anchor_kv_v100.py \
  --model-dir /path/to/Qwen3.5-4B \
  --corpus-jsonl /path/to/uncheatable_eval_dec2026_v1.jsonl \
  --out-json out_inverse.json
```

---

## Detailed Evidence, Tables & Technical Proofs

<details>
<summary><strong>Summary of Pre-Registered Verdicts (3 Studies, 92 Arms)</strong></summary>

Three pre-registered, zero-weight-edit falsification studies executed on live frozen `Qwen3.5-4B` (`fp32`, 8 full-attention TOCK layers + 24 GDN linear-attention layers, Tesla V100-PCIE-32GB) against post-cutoff `UncheatableEval Dec 2026` prose (16 held-out documents, 512-token prefix -> 512-token continuation) and `K=16` multi-entity exact recall (`32` queries evaluated in both `pure_tock_kv_only` and `hybrid_tock_plus_gdn` modes).

Every hypothesis started under an `S=0` prior ("assume crap until live silicon proves otherwise"). Most compound gates failed. The failures exposed four specific mechanisms and isolated the exact primitives that actually hold on real KV tensors.

| Study | Receipt | Runtime (V100) | Arms | Strict Pre-Registered Gates | What Survived / What Broke |
|---|---|---:|---:|---|---|
| **`PVFT-D4-E8-POLYTOPE-KV-01`** | `att-7726e764` | `973.73 s` | `40` | `0 / 6` strict compound gates | **Dead:** Gnomonic Cube-Map (`G6`, 0.0000 gain over `absmax` scalar `Z` at higher bitrate), standalone Half-Cube/Pyramid (`0/32` recall). **Real mechanisms:** Raw `24-Cell` (`1.136 b/d`, no Hadamard) beat `Hadamard+Cube` `16/16` prose docs (`1.7557` vs `1.8454`); `Hadamard+E8` (`det=1`) cut `b=2` K/V MSE `-15.32%` & excess NLL `-39%` (`11/16` docs, Hybrid recall `11/32` vs `6/32`) at lower entropy (`1.184` vs `1.286 b/d`); raw Fischer `PVQ` $\ell_1$-pyramid (`1.840 b/d`) cut K/V MSE `-49%/-64%` vs `blk8` raw `Z` (`15/16` docs) and beat `PVQ+Hadamard`. |
| **`PVFT-MALL-KV-01`** | `att-efaa49f5` | `563.93 s` | `23` | `1 / 4` (`G3` SURVIVED; `G1, G1B, G2` FALSIFIED) | **Dead:** Enclosed-mall anchor-subsidy eviction (`G1` `1.53× < 5×`; `G1B` non-sink `0.11×` opposite sign; `G2` 2-hop Pashigian-Gould spillover lost `13/16` docs to `H2O` and `15/16` w/ recency). **Survived:** Strip-Mall Direct Bay (`PVS` isolated `25%` KV bay) scored **`43.8%` Hybrid** vs `9.4%` best enclosed `25%` (`+34.4 pp`, `4.67×`) and **`31.2%` Pure-TOCK** vs `12.5%` (McNemar `p = 0.0391`), beating uncompressed `100%` Pure-TOCK (`28.1%`). |
| **`PVFT-INVERSE-ANCHOR-KV-01`** | `att-bb08e441` | `732.56 s` | `29` | `0 / 3` inverse gates (`G1: FALSIFIED_POSITION_BIAS`) | **Deconfounded:** Normalizing cumulative attention by downstream query count $M_j = D_j / (L - j)$ flipped position correlation from `-0.5935` to `+0.3895` and reversed 5% eviction damage ratio `13.8×` (`0.173× -> 2.393×`). The `0.11×` opposite signal was cumulative early-position bias. **Fix fell out directly:** `sink4_posnorm_high_25` achieved the lowest `25%`-KV prose NLL (`1.80763`), beating `H2O` (`1.83863`), `SnapKV-obs16` (`1.82967`), and `StreamingLLM` (`1.81952`). |

</details>

<details>
<summary><strong>Study 1: Inscribed Polytopes, <code>D4</code>/<code>E8</code> Lattices, L1-Pyramid (<code>PVQ</code>), and Gnomonic Cube-Map (<code>PVFT-D4-E8-POLYTOPE-KV-01</code>)</strong></summary>

Conway-Sloane (1982) invariants verified on `200,000` uniform vectors before touching the model: `G(Z4)=0.083382` vs `G(D4)=0.076949` (`-7.72%`, 0 parity errors); `G(Z8)=0.083451` vs `G(E8)=0.071648` (`-14.14%`, 0 coset/parity errors); `Hadamard_256` orthogonality error `0.0`.

Selected arms from the full 40-arm sweep ([results/pvft_d4_e8_polytope_kv_01_results.json](results/pvft_d4_e8_polytope_kv_01_results.json)):

| Arm | Pure-TOCK `K=16` | Hybrid `K=16` | Prose NLL (16 docs) | $\Delta$NLL | K Rel MSE | V Rel MSE | Empirical b/d |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_fp32` | `8/32` | `12/32` | `1.69291` | `+0.00000` | `0.0000` | `0.0000` | `32.000` |
| `sph_halfcube_4d` (8 verts) | `0/32` | `0/32` | `2.11949` | `+0.42659` | `0.4203` | `0.4516` | `0.749` |
| `sph_cube_4d` (16 verts) | `0/32` | `0/32` | `2.01314` | `+0.32024` | `0.3297` | `0.3740` | `0.999` |
| `sph_had_cube_4d` (QuaRot 1-bit) | `0/32` | `4/32` | `1.84535` | `+0.15245` | `0.2721` | `0.2675` | `0.997` |
| **`sph_24cell_4d` (`4-Cube ∪ 2×J₁`, raw)** | `0/32` | **`7/32`** | **`1.75570`** | **`+0.06280`** | **`0.1900`** | **`0.1730`** | `1.136` |
| `sph_had_24cell_4d` | `0/32` | `9/32` | `1.76743` | `+0.07452` | `0.1988` | `0.1963` | `1.142` |
| `had_Z_b2` (per-256 scale) | `9/32` | `6/32` | `1.74602` | `+0.05312` | `0.3479` | `0.3509` | `1.286` |
| `had_D4_b2` ($\det=2$, matched density) | `7/32` | `7/32` | `1.72577` | `+0.03287` | `0.3136` | `0.3159` | `1.240` |
| **`had_E8_b2` ($\det=1$, matched density)** | `6/32` | **`11/32`** | **`1.72532`** | **`+0.03241`** | **`0.2947`** | **`0.2970`** | **`1.184`** |
| `had_Z_b3` | `8/32` | `17/32` | `1.69451` | `+0.00161` | `0.0628` | `0.0632` | `2.326` |
| `had_E8_b3` ($\det=1$, matched density) | `8/32` | `10/32` | `1.69368` | `+0.00077` | `0.0542` | `0.0546` | `1.777` |
| `blkZ_raw_d8_b2` (matched blk-8 scale) | `7/32` | `9/32` | `1.74285` | `+0.04994` | `0.1503` | `0.1902` | `1.805` |
| `cubemap_raw_d8_b2` (Gnomonic face) | `7/32` | `9/32` | `1.74285` | `+0.04994` | `0.1503` | `0.1902` | `2.250` |
| `blkZ_had_d8_b2` | `8/32` | `10/32` | `1.70489` | `+0.01198` | `0.1132` | `0.1117` | `1.856` |
| `pvq_raw_d8_k6` (Fischer $\ell_1$ PVQ) | `2/32` | `9/32` | `1.70699` | `+0.01409` | `0.0762` | `0.0686` | `1.840` |
| `pvq_raw_d8_k16` (Fischer $\ell_1$ PVQ) | `8/32` | `15/32` | `1.69450` | `+0.00160` | `0.0131` | `0.0120` | `2.982` |
| `blkZ_had_d8_b3` | `8/32` | `13/32` | `1.69368` | `+0.00078` | `0.0206` | `0.0204` | `2.923` |

### Exact Failure Modes & Confounds Caught
1. **Gnomonic Cube-Map (`G6`) is mathematically redundant with `absmax` scalar quant:** `cubemap_raw_d8_b2` produced byte-identical NLL (`1.74285`) and MSE (`0.1503`) to `blkZ_raw_d8_b2` at higher bitrate (`2.250` vs `1.805 b/d`) because per-block `absmax` already pins the dominant coordinate to exact `±1.0`.
2. **Dead-zone confound on unrotated `raw_Z_b2`:** Unrotated centered `raw_Z_b2` lacks a zero level (`{-1.5, -0.5, +0.5, +1.5}`), causing `NLL = 9.8673` when an axis outlier inflates `absmax`. `D4` and `E8` include the origin `(0,...,0)`, explaining most of their `16/16` raw-axis win over `raw_Z_b2`. Only the Hadamard-rotated comparison (`had_E8` vs `had_Z`) isolates pure lattice shaping gain (`-15.32%` MSE at `b=2`, `-13.68%` at `b=3`).
3. **Native $\ell_1$ KV sparsity vs rare-entity recall:** Raw `pvq_raw_d8_k6` (`1.840 b/d`, no Hadamard) beat `pvq_had_d8_k6` on MSE (`0.0762/0.0686` vs `0.0872/0.0883`) and beat `blkZ_raw_d8_b2` on `15/16` prose docs, confirming real KV blocks are heavy-tailed in native coordinates. However, `K=6` pulses over 8 dims zeroes out small coordinates and cut Pure-TOCK `K=16` recall from `7/32` to `2/32`; `K=16` (`2.982 b/d`) restored `8/32` Pure-TOCK and `15/32` Hybrid at half `blkZ_had_d8_b3`'s MSE.
4. **Native axis-pole outliers (`24-Cell`):** At `~1.14 b/d`, adding the `8` cross-polytope axis poles to the `16`-vertex 4-cube (`sph_24cell_4d`, no Hadamard) beat `Hadamard + 4-Cube` (`1.7557` vs `1.8454`, `16/16` docs) and beat `Hadamard + 24-Cell` (`1.7674`).

</details>

<details>
<summary><strong>Studies 2 & 3: Mall KV Eviction (<code>PVFT-MALL-KV-01</code>) & Opposite-Signal Deconfound (<code>PVFT-INVERSE-ANCHOR-KV-01</code>)</strong></summary>

Full sealed JSON reports: [results/pvft_mall_kv_01_4b_results.json](results/pvft_mall_kv_01_4b_results.json) and [results/pvft_inverse_anchor_kv_01_results.json](results/pvft_inverse_anchor_kv_01_results.json).

| Policy (`25%` KV budget unless noted) | Pure-TOCK `K=16` | Hybrid `K=16` | Prose NLL (16 docs) | $\Delta$NLL |
|---|---:|---:|---:|---:|
| `full_100` (`100%` KV, Mall / Inverse) | `9/32` / `8/32` | `15/32` / `19/32` | `1.69291` | `+0.00000` |
| `kill_bot5_raw_nosink4` (`95%` KV) | `8/32` | `17/32` | `1.70511` | `+0.01221` |
| `kill_top5_raw_nosink4` (`95%` KV) | `6/32` | `15/32` | `1.69501` | `+0.00211` (`0.173×`) |
| `kill_bot5_posnorm_nosink4` (`95%` KV) | `7/32` | `16/32` | `1.69880` | `+0.00590` |
| `kill_top5_posnorm_nosink4` (`95%` KV) | `9/32` | `16/32` | `1.70701` | `+0.01411` (`2.393×`) |
| `mall_anchor_spillover_25` (Pashigian-Gould 2-hop) | `4/32` | `3/32` | `1.84716` | `+0.15425` |
| `h2o_direct_25` (raw cumulative $D_j$) | `3/32` | `3/32` | `1.83863` | `+0.14572` |
| `sink4_snapkv_obs16_25` | `0/32` | `0/32` | `1.82967` | `+0.13677` |
| `streamingllm_sink4_lru_25` | `0/32` | `1/32`-`2/32` | `1.81952` | `+0.12662` |
| **`sink4_posnorm_high_25` ($M_j = D_j / (L - j)$)** | `0/32` | `0/32` | **`1.80763`** | **`+0.11472`** |
| **`stripmall_pvs_bay_25` (isolated `25%` bay via atomic ID)** | **`10/32` (`31.2%`)** | **`14/32` (`43.8%`)** | N/A *(fact-routing bay)* | - |

### Engineering Takeaways
1. **Cumulative prefix attention ($D_j = \sum_{i \ge j} A_{ij}$) is early-position biased (`r = -0.5935`).** Adding 2-hop anchor spillover (`corr = 0.9801` with `H2O`) compounds that bias and loses `13/16` prose docs to `H2O` (`15/16` with matched recency). Dividing by downstream query count ($M_j = D_j / (L - j)$) reverses the 5% eviction damage ratio `13.8×` (`0.173× -> 2.393×`) and drops `25%`-KV prose NLL to `1.80763` (lowest of all tested enclosed policies).
2. **In-corridor KV eviction does not preserve exact multi-entity recall at `25%` budget.** Every enclosed eviction policy (`LRU`, `StreamingLLM`, `H2O`, `SnapKV-obs16`, `Anchor-Spillover`, `PosNorm`, `Peakiness`, `Invert`) collapsed to `0/32-4/32` (`0-12.5%`). Direct bay routing (`stripmall_pvs_bay_25`) reached `14/32` (`43.8%`) Hybrid and `10/32` (`31.2%`) Pure-TOCK at the same `25%` KV size, exceeding uncompressed `100%` Pure-TOCK (`9/32 = 28.1%`) by removing `75%` distractor bays.

</details>

<details>
<summary><strong>Brine Pool Ledger &amp; References</strong></summary>

All killed hypotheses are recorded in [results/brine_pool_kv_falsifications_20261219.json](results/brine_pool_kv_falsifications_20261219.json).

### References
- Conway & Sloane (1982), *Fast Quantizing and Decoding Algorithms for Lattice Quantizers and Codes*, IEEE Trans. Info. Theory 28(2):227-232.
- Fischer (1986), *A Pyramid Vector Quantizer*, IEEE Trans. Info. Theory 32(4):568-583.
- Pashigian & Gould (1998), *Internalizing Externalities: The Pricing of Space in Shopping Malls*, J. Law & Econ. 41(1):115-142.
- Huff (1964), *Defining and Estimating a Trading Area*, J. Marketing 28(3):34-38.
- Xiao et al. (2023), *Efficient Streaming Language Models with Attention Sinks*; Zhang et al. (2023), *H2O*; Li et al. (2024), *SnapKV*; Ashkboos et al. (2024), *QuaRot*; Tseng et al. (2024), *QuIP#*.

</details>
