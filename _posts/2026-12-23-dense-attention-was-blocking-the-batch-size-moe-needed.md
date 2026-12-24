---
title: "Dense Attention Was Blocking the Batch Size MoE Needed"
date: 2026-12-23 22:00:00 -0800
categories: [Systems, Inference]
tags: [attention, mla, moe, sparse-attention, kv-cache, gpu-architecture, roofline, llm-serving]
mermaid: true
math: true
---

{% include katex.html %}

Compare two numbers inside a single decode step of a 671-billion-parameter Mixture-of-Experts (MoE) model running at a 128K-token context window.

Each generated token activates 37 billion feed-forward and projection parameters.[^1] Multiplying one token vector against 37 billion weights costs $2 \times 37 \times 10^9 = 74\text{ GFLOP}$, regardless of whether the prompt was 500 tokens long or 131,072 tokens long.

Now count the attention FLOPs if every one of its 61 layers attends densely across all 131,072 cached tokens using absorbed Multi-head Latent Attention (MLA, 128 heads, 576-element query-key dot product, 512-element value accumulation):

$$\text{FLOPs}_{\text{attn}}(L = 131{,}072) = 61 \times 131{,}072 \times (2 \times 128 \times 576 + 2 \times 128 \times 512) = 2{,}227\text{ GFLOP}$$

At 128K context, dense attention burns **2.23 TFLOP per generated token**. That is **thirty times more arithmetic** than all 37 billion active neural-network weights combined. And if you had built an equivalent dense-context model with standard Grouped-Query Attention (GQA-8, BF16, 126 layers like Llama-3.1-405B) instead of MLA, a single 128K request would allocate **63.0 GiB of KV cache** and demand 63 GiB of HBM reads for *every* output token.

That imbalance explains an architectural shift across almost every frontier release of the past eighteen months. Pure, every-layer, all-tokens dense softmax attention is disappearing from production models:

| Model family | Backbone | How it routes around dense attention |
| --- | --- | --- |
| **DeepSeek-V3.2** (671B / 37B active)[^2] | 256 routed experts, top-8 | **MLA** ($d_{\text{eff}} = 576$) gated by an **FP8 Lightning Indexer** selecting $\text{Top-}k = 2{,}048$ tokens |
| **Kimi K2** (1.04T / 32B active)[^3] & **Kimi Linear**[^4] | 384 routed experts, top-8 | **MLA** with head count halved ($128 \to 64$); **Kimi Linear** pairs 3:1 **Kimi Delta Attention** with MLA |
| **Qwen3-Next-80B-A3B** (80B / 3B active)[^5] | 512 routed experts, top-10 | **3:1 hybrid**: 36 fixed-state **Gated DeltaNet** linear layers + 12 wide-head ($d_h = 256$) GQA layers |
| **Gemma 3** (27B)[^6] | Dense FFN | **5:1 interleaved**: 5 local sliding-window layers ($w = 1{,}024$) per 1 global GQA layer |
| **GPT-OSS-120B** (117B / 5.1B active)[^7] | 128 routed experts, top-4 | **1:1 alternating**: tight 128-token banded sliding windows interleaved with global GQA + sinks |

People often talk about MoE, MLA, sliding windows, and token indexers as independent efficiency tricks. I think treating them separately misses the real systems story. They form one closed hardware loop. Fine-grained MoE requires concurrent decode batches in the thousands so routed experts hit Tensor Core matrix tiles instead of bandwidth-starved vector products. Dense attention was the capacity and bandwidth wall stopping serving engines from ever reaching those batch sizes.

```mermaid
flowchart LR
    subgraph OLD["The Dense GQA + Fine-Grained MoE Deadlock"]
        D1["Dense GQA KV Cache (31-63 GiB / 128K seq)"] --> D2["HBM Exhausted at Small Batch (B = 16-64)"]
        D2 --> D3["256-512 Routed Experts Get 1-2 Tokens Each"]
        D3 --> D4["MoE Degenerates to GEMV (1-2 FLOP/byte)"]
    end

    subgraph NEW["The Co-Designed Escape Loop"]
        M1["MLA Absorbed Heads (d_eff = 576, 425 OP/B)"] --> M3["KV Drops to 1.5-5.9 GiB / 128K seq"]
        M2["SWA + Gated DeltaNet + FP8 Lightning Indexer"] --> M3
        M3 --> M4["Cluster Batch Scales to B = 2,048-3,300+"]
        M4 --> M5["Every Routed Expert Hits M >= 64 Tensor Core Tiles"]
    end
```

## Fine-grained MoE created a batch-size hunger dense attention could not feed

In [Prefill and Decode Want Different Computers]({% post_url 2026-08-16-prefill-and-decode-want-different-computers %}), I wrote down the batch-1 decode problem for a dense layer: multiplying a $(1 \times d)$ activation vector against a $(d \times d)$ weight matrix has an arithmetic intensity of $1\text{ FLOP/byte}$ in BF16. On an NVIDIA B200 GPU delivering $2{,}250\text{ TFLOPS}$ of BF16 Tensor Core compute against $8.0\text{ TB/s}$ of HBM3e bandwidth (a ridge point of $281\text{ FLOP/byte}$, or $562.5\text{ OP/byte}$ in FP8),[^8] a batch-1 GEMV leaves more than 99% of your arithmetic silicon dark.

Batching fixes a *dense* FFN fast. Group $B = 280$ concurrent decode tokens together and every token multiplies against the *same* FFN weight matrix, pushing $(B \times d) \times (d \times d)$ straight to the BF16 compute roof.

Fine-grained Mixture-of-Experts breaks that math by a factor of $E / k$.

Suppose a model has $E$ routed experts per layer and activates top-$k$ experts per token. Under balanced routing across a global batch of $B$ decoding tokens in an Expert-Parallel (EP) group, the expected number of tokens landing on any single expert is not $B$. It is:

$$M_{\text{expert}} = B \cdot \frac{k}{E}$$

On Hopper (`wgmma.mma_async`) and Blackwell (`tcgen05.mma`), Tensor Core matrix instructions operate on hardware tile heights of $M_{\text{tile}} = 64$ (or $128$) rows. If an expert receives 4 tokens, the compiler pads 60 rows of zeros into the MMA tile and wastes 93.75% of its math pipes while still paying HBM bandwidth to stream the expert's entire weight matrix. To give every routed expert at least $M_{\text{expert}} = 64$ real tokens per step, the global concurrent decode batch must satisfy:

$$B_{\min} = 64 \cdot \frac{E}{k}$$

Plug in the expert ratios from the past two years of frontier models and watch where $B_{\min}$ lands:

| Architecture | Routed experts ($E$) | Active ($k$) | Dilution ($E / k$) | $B_{\min}$ for $M_{\text{expert}} = 64$ |
| --- | --- | --- | --- | --- |
| Mixtral 8x7B (2024 coarse MoE) | 8 | 2 | $4\times$ | **256** |
| GPT-OSS-120B | 128 | 4 | $32\times$ | **2,048** |
| DeepSeek-V3 / V3.2 | 256 | 8 | $32\times$ | **2,048** |
| Kimi K2 | 384 | 8 | $48\times$ | **3,072** |
| Qwen3-Next-80B-A3B | 512 | 10 | $51.2\times$ | **3,277** |

Fine-grained experts won on perplexity per FLOP because $\binom{256}{8} \approx 4.1 \times 10^{14}$ expert combinations express far richer domain specialization than $\binom{8}{2} = 28$. But they pushed the minimum efficient decode batch size from a few hundred sequences to **2,000–3,300 concurrent sequences**.

Now try fitting $B = 2{,}048$ long-context agent sessions ($L = 131{,}072$) alongside dense GQA. At 63 GiB of BF16 KV cache per sequence (or 31.5 GiB in FP8), 2,048 sessions require **64.5 to 129 TiB of HBM just for KV state**. Even an entire 72-GPU GB200 NVL72 rack only carries 13.5 TB of HBM3e.[^8] Long before MoE's expert GEMMs ever reach Tensor Core saturation, dense attention's KV cache runs the cluster out of memory and drowns HBM bandwidth in batch-1 per-request KV scans.

Unlike model weights, KV cache is private to each sequence (outside shared system prefixes). Increasing batch size $B$ increases weight reuse, **never** KV-cache reuse. Dense attention had to yield so MoE could eat.

## Why bigger head dimensions alone fail in GQA, and why MLA fixes the algebra

A natural instinct among kernel engineers is to widen the attention head dimension $d_h$ from 128 to 256 (as Gemma 3 and Qwen3-Next's full-attention layers do). Wider heads help hardware utilization: a 256-element inner dimension feeds sixteen consecutive $K = 16$ Tensor Core MMA steps in SRAM before writing accumulators back, reducing warp synchronization and register spill overhead.

Don't confuse tile efficiency with arithmetic intensity, though. In standard GQA during single-token decode, widening $d_h$ does **zero** to improve HBM arithmetic intensity.

Write out the FLOPs and HBM bytes per cached token for one GQA layer with $n_q$ query heads, $n_{kv}$ key-value heads, group ratio $g = n_q / n_{kv}$, head dimension $d_h$, and $b$ bytes per cached element. For each cached token, $QK^T$ performs $2 n_q d_h$ FLOPs and $PV$ performs $2 n_q d_h$ FLOPs, while streaming $2 n_{kv} d_h b$ bytes of $K$ and $V$ from HBM:

$$I_{\text{GQA}} = \frac{4 n_q d_h}{2 n_{kv} d_h b} = \frac{2g}{b}$$

$d_h$ cancels right out of the fraction. Double $d_h$ from 128 to 256 and you double both the numerator FLOPs and the denominator KV bytes. With $g = 8$ (`n_q = 64, n_kv = 8`, or Qwen3-Next's `n_q = 16, n_kv = 2` at $d_h = 256$), decode attention is stuck at **$8.0\text{ FLOP/byte}$ in BF16** and **$16.0\text{ OP/byte}$ in FP8**, more than $35\times$ below a B200's FP8 ridge point ($562.5\text{ OP/byte}$). The only knob left in $2g / b$ is cranking $g$ up to $n_q$ by setting $n_{kv} = 1$ (Multi-Query Attention), which collapses every head's keys and values onto a single 128-dimensional subspace and visibly degrades quality.

Multi-head Latent Attention (MLA), introduced in DeepSeek-V2[^9] and scaled up in DeepSeek-V3 and Kimi K2, breaks that cancellation through **weight absorption**.

Instead of caching $n_{kv}$ separate key and value heads, MLA projects the hidden state $\mathbf{h}_t$ down into one shared compressed latent vector $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c = 512$), paired with one shared decoupled Rotary Position Embedding (RoPE) key $\mathbf{k}_t^R \in \mathbb{R}^{d_h^R}$ ($d_h^R = 64$). During training and prefill, per-head matrices $W_i^{UK} \in \mathbb{R}^{d_h^C \times d_c}$ and $W_i^{UV} \in \mathbb{R}^{d_h^V \times d_c}$ ($d_h^C = d_h^V = 128$) decompress $\mathbf{c}_t^{KV}$ into $n_h = 128$ distinct content heads.

During autoregressive decode, you never materialize those 128 key and value heads. Because linear projections associate, each head's key decompression matrix $W_i^{UK}$ absorbs directly into its query vector ($\tilde{\mathbf{q}}_{t,i}^C = (W_i^{UK})^T \mathbf{q}_{t,i}^C \in \mathbb{R}^{512}$), and each head's value decompression matrix $W_i^{UV}$ absorbs into the output projection $W_i^O$.

Here is a self-contained NumPy verification proving that uncompressed 128-dim multi-head attention and absorbed 576-dim single-cache-head MLA produce identical outputs to machine precision, alongside the exact roofline intensities:

```python
import numpy as np

rng = np.random.default_rng(0)
L, d_model, n_h, d_c, d_hc, d_hr, d_hv = 64, 256, 8, 64, 16, 8, 16

q_c  = rng.standard_normal((1, n_h, d_hc))
q_r  = rng.standard_normal((1, n_h, d_hr))
c_kv = rng.standard_normal((1, L, d_c))          # 1. Single cached latent per token (512 in V3).
k_r  = rng.standard_normal((1, L, d_hr))         # 2. Single shared RoPE key per token (64 in V3).
W_uk = rng.standard_normal((n_h, d_hc, d_c))
W_uv = rng.standard_normal((n_h, d_hv, d_c))
W_o  = rng.standard_normal((n_h, d_model, d_hv))

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

scale = (d_hc + d_hr) ** -0.5

# 3. Path A: Decompress per-head K and V (standard MHA view, small d_hc = 128).
k_c = np.einsum("bld,nhd->bnlh", c_kv, W_uk)
v_c = np.einsum("bld,nvd->bnlv", c_kv, W_uv)
p_a = softmax((np.einsum("bnh,bnlh->bnl", q_c, k_c) + np.einsum("bnr,blr->bnl", q_r, k_r)) * scale)
out_a = np.einsum("bnv,nmv->bm", np.einsum("bnl,bnlv->bnv", p_a, v_c), W_o)

# 4. Path B: Weight-absorbed decode (n_h queries widened to d_c + d_hr = 576 against ONE cached vector).
q_full = np.concatenate([np.einsum("bnh,nhc->bnc", q_c, W_uk), q_r], axis=-1)
kv_one = np.concatenate([c_kv, k_r], axis=-1)
p_b = softmax(np.einsum("bnd,bld->bnl", q_full, kv_one) * scale)
latent_out = np.einsum("bnl,blc->bnc", p_b, c_kv)
out_b = np.einsum("bnc,nmc->bm", latent_out, np.einsum("nmv,nvc->nmc", W_o, W_uv))

assert np.max(np.abs(out_a - out_b)) < 1e-12
```

Look at what happened to the shapes in Path B. During decode, MLA behaves like **MQA ($n_{kv} = 1$) with a massive effective head dimension ($d_{\text{eff}} = 512 + 64 = 576$ for $QK^T$, and $512$ for $PV$)**, shared across **all $n_h = 128$ query heads at once**.

In [The KV Cache Has No ABI]({% post_url 2026-08-18-the-kv-cache-has-no-abi %}), we dissected vLLM's `fp8_ds_mla` cache entry down to the byte: 512 bytes of FP8 latent, 16 bytes of FP32 tile scales, and 128 bytes of BF16 RoPE key, totaling **656 bytes per token per layer**. Against those 656 bytes loaded from HBM, all 128 absorbed query heads execute:

$$\text{FLOPs}_{\text{MLA}} = 2 \times 128 \times 576 + 2 \times 128 \times 512 = 278{,}528\text{ FLOPs}$$

Divide $278{,}528$ operations by $656$ bytes and decode attention jumps from GQA's $16\text{ OP/byte}$ to **$424.6\text{ OP/byte}$** (or $241.8\text{ FLOP/byte}$ in pure BF16 against B200's $281.2\text{ FLOP/byte}$ BF16 ridge point). Even with batch size 1 per sequence, 128 absorbed query heads turn single-request KV scanning into a dense $(128 \times 576)$ matrix multiply on Tensor Cores while shrinking the 128K-context KV footprint from Llama-3.1-405B's 63.0 GiB down to **4.88 GiB**.

## Why MLA still needed sliding windows and the Lightning Indexer

Solving arithmetic intensity exposed the hidden second wall: **raw operation count**.

When GQA ran at $8\text{ FLOP/byte}$, attention FLOPs were tiny ($32{,}768\text{ FLOPs/token/layer}$), and the kernel stalled waiting on HBM. When absorbed MLA compressed the cache into a 576-wide shared latent and multiplied 128 query heads against it, attention became Tensor-Core-dense, **raising FLOPs per cached token by $8.5\times$** (to $278{,}528\text{ FLOPs/token/layer}$).

That is where the 2.23 TFLOP/token figure from the opening comes from. Once you hit 128K context, running absorbed 128-head MLA across every historical token on every layer costs $30\times$ more compute than the model's 37B active MoE weights, and prefill still scales quadratically at $O(L^2)$. Moonshot AI hit this exact wall when scaling Kimi K2 to 1.04 trillion parameters and explicitly halved MLA's head count from 128 to 64 solely to cut long-context attention FLOPs in half.[^3]

Frontier teams took two complementary routes out of that $O(L^2)$ prefill and $O(L)$ decode trap, and both routes exploit the same empirical property of transformer attention maps: **most heads do local syntax assembly, while only a sparse handful of historical tokens carry global semantic retrieval.**

### Route 1: Architectural layer splitting (Sliding Windows and Gated DeltaNet)

If 75% to 85% of layers only ever attend to recent tokens or maintain a running summary, giving them an unbounded global KV cache wastes gigabytes per request for zero quality gain.

- **Interleaved Sliding Window Attention (SWA).** Gemma 3 runs five local sliding-window layers ($w = 1{,}024$ tokens) for every one global GQA layer (a 5:1 ratio, up from Gemma 2's 1:1).[^6] On those five local layers, the KV cache is a fixed 1,024-slot ring buffer where token 1,025 overwrites slot 1. At $L = 131{,}072$, 83% of the model's layers stop growing past 1K tokens, slashing a 31.0 GiB full-context KV cache down to **5.37 GiB** while every sixth layer still provides an exact, uncompressed global crossbar. OpenAI's GPT-OSS-120B takes an even tighter cut, alternating 1:1 between global GQA and a **128-token** local window stabilized by learned softmax sink logits so unneeded attention mass can dump cleanly without perturbing values.[^7]
- **Hybrid Linear / Delta-Rule Recurrence.** Qwen3-Next-80B-A3B (and Kimi Linear's KDA[^4]) replaces three out of every four layers not with a sliding window, but with **Gated DeltaNet**.[^5] Standard linear attention ($S_t = S_{t-1} + \mathbf{v}_t \mathbf{k}_t^T$) struggled at long context because superposing outer products without erasing stale associations turns the state matrix into noisy mush. Gated DeltaNet applies a data-dependent decay gate alongside a Householder-style delta update ($S_t = \alpha_t S_{t-1}(I - \beta_t \mathbf{k}_t \mathbf{k}_t^T) + \beta_t \mathbf{v}_t \mathbf{k}_t^T$) that explicitly *overwrites* the key's subspace before writing the new value. Across all 36 Gated DeltaNet layers in Qwen3-Next, the recurrent state occupies a fixed **36 MiB total** regardless of whether the sequence is 4K or 1M tokens long, leaving only 12 wide-head ($d_h = 256$, FP8) GQA layers to allocate a 1.50 GiB KV cache at 128K context.

### Route 2: Learned dynamic sparsity (DeepSeek-V3.2's Lightning Indexer)

Rigid layer ratios still force global layers to scan all $L$ tokens, and pure sliding windows go blind if a function signature sits 80,000 tokens back. DeepSeek-V3.2's **DeepSeek Sparse Attention (DSA)** replaces dense global scans with a cheap hardware-aligned filter called the **Lightning Indexer**.[^2]

Before running the heavy 128-head, 576-dim absorbed MLA kernel, the Lightning Indexer scores every preceding token $s \le t$ using $H^I = 64$ lightweight indexer query heads of dimension $d^I = 128$ against a **single shared FP8 indexer key** $\mathbf{k}_s^I \in \mathbb{R}^{128}$:

$$I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \operatorname{ReLU}\!\left(\mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I\right)$$

Look at the compiler and hardware choices baked into that single equation:

1. **No per-head softmax inside the scan.** On an H100 SXM, FP8 Tensor Cores deliver $1{,}979\text{ TFLOPS}$, while the special-function units executing base-2 exponentials (`MUFU.EX2`) top out around $3.9\text{ TFLOPS}$, a $500\times$ throughput gap that forced FlashAttention-3 into two-stage warp-specialized ping-pong scheduling just to hide softmax behind `WGMMA`.[^12] Replacing per-head softmax with `ReLU` removes `MUFU.EX2` and online-softmax accumulator rescaling from the full-context scan altogether, keeping the $64 \times 128$ scoring pass inside FP8 Tensor Core pipes and integer/vector predicates.
2. **One shared 128-byte FP8 key per token.** Caching $\mathbf{k}_s^I$ adds only ~132 bytes per token (128 FP8 bytes + 4-byte scale) on top of the 656-byte MLA struct.
3. **Local window + Top-$k$ gather ($k = 2{,}048$) into full MLA.** Trained via KL-divergence distillation against a dense teacher's attention distribution, the indexer selects the 2,048 highest-scoring positions (often pinning a small local sliding window so immediate syntax never drops out). The main 576-dim absorbed MLA kernel then gathers *only* those 2,048 656-byte entries:

```python
import numpy as np

def dsa_decode_step(q_mla, kv_mla, c_kv, q_idx, w_idx, k_idx, top_k=2048, local_w=128):
    # 1. Cheap full-context scan: [H_I=64, d_I=128] x [L, d_I=128]^T -> ReLU -> weighted sum.
    #    Runs in FP8 Tensor Cores with zero MUFU.EX2 exponentials across all L tokens.
    L = k_idx.shape[0]
    raw_scores = np.maximum(0.0, q_idx @ k_idx.T)            # [64, L]
    index_scores = w_idx @ raw_scores                        # [L]

    # 2. Pin recent sliding-window tokens + select global Top-k winners.
    if L > top_k:
        pinned = np.copy(index_scores)
        pinned[max(0, L - local_w):] = np.inf
        selected = np.argpartition(pinned, -top_k)[-top_k:]
        selected.sort()
    else:
        selected = np.arange(L)

    # 3. Gather only the k = 2,048 winning 576-wide MLA latents and run exact softmax there.
    kv_sub = kv_mla[selected]                                # [2048, 576] instead of [L, 576]
    c_sub  = c_kv[selected]                                  # [2048, 512]
    logits = (q_mla @ kv_sub.T) * (192 ** -0.5)              # [128, 2048]
    probs  = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs @ c_sub                                     # [128, 512] absorbed head output
```

Run the per-layer budget at $L = 131{,}072$ tokens and the reason DSA works without losing dense-attention recall jumps right off the page:

| Metric per layer at $L = 131{,}072$ (decode) | Dense MLA (DeepSeek-V3) | DSA: FP8 Lightning Indexer + Top-2,048 MLA (V3.2) | Reduction |
| --- | --- | --- | --- |
| KV + Indexer cache per 128K sequence (61L) | 4.88 GiB | 5.87 GiB | $0.83\times$ (19% larger cache) |
| HBM bytes read per decoded token | 82.00 MiB | 17.78 MiB (16.50 MiB seq FP8 + 1.28 MiB gather) | **$4.61\times$ less HBM traffic** |
| Heavy BF16/FP8 MLA FLOPs | 36.51 GFLOP | 0.57 GFLOP | **$64.0\times$ fewer MLA FLOPs** |
| Indexer FP8 Tensor Core ops | 0 | 2.15 GOP (in 2x-throughput FP8 pipes) | **$13.4\times$ fewer total ops** |

You pay a 19% storage tax for the 128-byte FP8 index so that at decode time you cut HBM bandwidth by $4.6\times$ and heavy MLA compute by $64\times$. That drops total attention work across all 61 layers from $2{,}227\text{ GFLOP/token}$ down to $34.8\text{ GFLOP}$ of sparse MLA plus $131\text{ GOP}$ of FP8 indexing, putting attention right back below the 74 GFLOP active MoE FFN budget. And because each 128K session takes under 6 GiB (or 1.5 GiB in Qwen3-Next's 3:1 Gated DeltaNet hybrid), a serving pod can finally pack the $B = 2{,}048\text{–}3{,}300$ concurrent requests that keep 256 to 512 routed MoE experts saturated.

## How LLMs and GPUs will co-evolve for 10-trillion-parameter models

Extrapolate the trajectory from DeepSeek-V3 (671B) and Kimi K2 (1.04T) by one order of magnitude to a **10-trillion-parameter ($10\text{T}$) frontier model** in the 2027–2029 window.

Assume the same fine-grained sparsity scaling holds: $P_{\text{total}} = 10\text{T}$ parameters, $P_{\text{active}} \approx 100\text{B}$ active per token (1% active), split across roughly 100 layers with $E = 2{,}048$ routed experts (top-8 active).

Check the physical baseline before proposing any architecture:

- **Weight storage alone** takes **10.0 TB in FP8**, or **5.63 TB in block-scaled NVFP4 / MXFP4** (4 bits per weight plus per-16-element FP8 block scales, $0.5625\text{ B/param}$).
- **One Vera Rubin NVL72 rack** (72 Rubin GPUs, each with 288 GB of HBM4 at $19.2\text{–}22\text{ TB/s}$ and $50\text{ PFLOPS}$ of NVFP4 inference compute, wired over $3.6\text{ TB/s}$ NVLink 6) aggregates **20.7 TB of HBM4** and ~54 TB of Vera CPU LPDDR5X.[^10] NVIDIA's multi-rack **Rubin Ultra / NVL576** topology ties eight 72-GPU racks (576 GPUs) into one scale-up domain.
- **The MoE batch-size trap explodes.** With $E = 2{,}048$ and $k = 8$ ($E/k = 256$), hitting $M_{\text{expert}} = 64$ tokens per expert requires a global concurrent batch of **$B_{\min} = 64 \times 256 = 16{,}384$ active sequences** inside one Expert-Parallel domain.

If you try to serve a $10\text{T}$ model by simply scaling up today's HBM-only GPUs and software kernels, four physical walls hit at once: KV capacity at $B = 16{,}384$, wasted HBM capex on cold experts, copper SerDes reach across multi-rack All-to-All dispatch, and synchronous routing stalls. Here are four concrete hypotheses on how $10\text{T}$ LLM architectures and post-Rubin GPUs will co-evolve to break them.

```mermaid
flowchart TB
    subgraph LLM10T["10T Parameter LLM Architecture (~100B Active, E = 2,048)"]
        L1["85-90% Fixed-State Layers (Gated DeltaNet / Local SWA)"]
        L2["10-15% Sparse Latent Retrieval Layers (FP4 Indexer + Absorbed MLA)"]
        L3["Lookahead Multi-Layer Router (Predicts Expert IDs 2-3 Layers Ahead)"]
    end

    subgraph GPU10T["Post-Rubin Package & Multi-Rack Silicon"]
        G1["Hardware Indexer + Sparse TMA Gather-MMA into Tensor Memory"]
        G2["4-Tier Memory: 3D-SRAM (Hot/Shared) -> HBM4E (KV/Active) -> HBF 4TB/GPU (Cold Experts)"]
        G3["Co-Packaged Optics (CPO) + In-Switch AllToAllv across 576+ Endpoints"]
    end

    L1 --> G2
    L2 --> G1
    L3 --> G2
    L3 --> G3
```

### 1. The KV cache becomes a hardware-indexed database, and Tensor Cores gain sparse TMA gather-MMA

At $B = 16{,}384$ concurrent agentic sessions of 128K to 1M tokens, even DeepSeek-V3.2's 5.87 GiB per 128K session would consume **96 TiB of HBM** across a pod just for KV caches. Dense attention will not survive even in every fourth layer.

Expect $10\text{T}$ models to push 85% to 90% of layers into constant-memory delta-rule recurrences (Gated DeltaNet / KDA) or tiny $w \le 512$ sliding windows, reserving only 8 to 12 global retrieval layers across a 100-layer stack. On those global layers, the Lightning Indexer itself will drop from FP8 to **NVFP4 or 2-bit asymmetric binary codes** (~32–64 bytes/token), treating long-context history the way vector databases treat billion-scale ANN search: rough sub-byte filtering followed by exact latent gather.

Current GPUs execute Top-$k$ sparse attention awkwardly. An FP8 indexer writes $L$ scores out, a separate radix/bitonic Top-$k$ kernel finds 2,048 indices, and the Tensor Memory Accelerator (TMA) issues scattered 656-byte gathers whose irregular addresses trash HBM row-buffer locality. Post-Rubin GPUs should fuse that pipeline directly in silicon: **streaming hardware Top-$k$ queues attached to Tensor Memory (`TMEM`) paired with a multi-row scatter-gather TMA engine** that sorts and coalesces winning page indices in flight before feeding `tcgen05`-class MMA pipelines, without ever round-tripping score vectors or index arrays through HBM.

### 2. GPUs split into a four-tier memory hierarchy: 3D-SRAM, HBM4E, and High Bandwidth Flash (HBF)

Storing 5.6 to 10 TB of read-only MoE weights inside premium HBM4E stacks is an economic mistake. In a 2,048-expert model, expert popularity follows a steep power law: shared experts, routers, attention projections, and the top 5% of routed experts run hot on every batch, while the long tail of specialized experts (say, obscure Fortran intrinsics or rare organic-chemistry nomenclature) sits cold for dozens of steps.

Instead of uniform HBM capacity, $10\text{T}$-era inference packages will stratify across four physical tiers:

- **On-package / 3D-stacked SRAM (tens of PB/s across a rack).** Holds persistent hot weights (shared experts, routers, speculative draft heads) and the fixed-size recurrent state matrices ($S_t$) of Gated DeltaNet layers, which get read and overwritten on every single token. This is the exact architectural role NVIDIA carved out by pairing Groq 3 LPX SRAM racks with Vera Rubin.[^10]
- **HBM4 / HBM4E (20–32+ TB/s per GPU, ~288–512 GB).** Reserved strictly for high-churn working sets: active MLA latent pages, top-tier hot routed experts, and All-to-All activation buffers.
- **High Bandwidth Flash (HBF, 1–3 TB/s per stack, up to 4 TB per GPU over UCIe).** SanDisk and SK hynix recently standardized HBF through the Open Compute Project by stacking 3D NAND dies onto a parallel logic base die.[^11] Flash has terrible write endurance and microsecond read latency, making it useless for activations or KV writes, and **ideal for read-only cold MoE expert weights**. Two to four terabytes of on-package HBF lets a small 8-to-16-GPU sub-cluster hold an entire $10\text{T}$ model's expert table locally without burning 72 GPUs of HBM4 just for weight capacity.
- **CPU-attached LPDDR5X/6 via CXL / NVLink-C2C (50+ TB/rack).** Holds paused agentic KV checkpoints and multi-million-token archival context pages awaiting Lightning Indexer promotion.

### 3. Co-Packaged Optics (CPO) and in-switch `AllToAllv` replace copper MoE domains

Look at the interconnect budget of a 100-layer $10\text{T}$ MoE step. Inside a 15-millisecond token-to-token SLA, each layer gets **150 microseconds** total for attention, router dispatch, expert GEMM, and combine.

Across 256 to 576 GPUs (`NVL576`), MoE dispatch is not a clean ring `AllReduce`. It is an irregular, dynamic **`AllToAllv`**: every GPU scatters tokens to 8 remote experts and gathers weighted outputs back, twice per layer. Passive copper NVLink flyover cables hit a hard physical wall at ~1.5–2 meters of reach inside a single 72-GPU rack before 224G SerDes equalization power (`~25 pJ/bit`) and signal attenuation force a drop down to slower 100–200 GB/s scale-out NICs. Spanning a $B = 16{,}384$ EP domain across eight racks over electrical scale-out links adds tens of microseconds of serialization latency per layer, blowing half the 150-microsecond layer budget on wire stalls.

Accommodating $10\text{T}$ MoE makes **Co-Packaged Optics (CPO)** mandatory on the scale-up switch tray and eventually on the GPU package substrate itself, stretching $3.6\text{–}7.2\text{ TB/s}$ per-GPU NVLink domains across tens of meters at `<5 pJ/bit`. Equally important, switch ASICs will evolve beyond NVIDIA SHARP's dense `AllReduce` trees to implement **hardware in-network MoE dispatch and combine**: routing packets tagged with `(expert_id, token_id, fp4_payload)` directly inside the optical switch fabric and accumulating weighted expert outputs in switch SRAM on the return path.

### 4. LLMs co-design around lookahead and topology-pinned routing

Hardware tiers with microsecond latency (like HBF flash reads or multi-rack optical hops) fail if the runtime only discovers which experts layer $\ell$ needs *after* layer $\ell - 1$ finishes its RMSNorm. I argued in [Heterogeneity Moved Inside the Chip]({% post_url 2026-08-26-heterogeneity-moved-inside-the-chip %}) that compilers and runtimes cannot hide wake-up or transfer latency unless the workload exposes phase structure ahead of time.

At $10\text{T}$ scale, model architectures will stop treating the MoE router as a zero-lookahead function of the current layer's hidden state $\mathbf{h}^{(\ell)}$. Expect $10\text{T}$ models to train **lookahead routers** that predict layer $\ell + 2$ or $\ell + 3$'s expert assignments from layer $\ell$'s residual stream, giving the runtime a 300-to-450-microsecond window to prefetch cold expert tiles from HBF into HBM4E and pre-schedule optical switch slots before the token arrives. Combine lookahead routing with **hierarchical node-pinned routing** (generalizing DeepSeek-V3's 4-node routing cap[^1] so each token's top-8 experts are constrained to at most two optical switch leaves), and an irregular 576-GPU scatter-gather turns back into a deterministic, compiler-pipelined DMA schedule.

Dense attention treated every past token and every layer as equally worth an HBM round-trip. That luxury only existed while FFN layers were dense and batches were small. Once MoE decoupled parameter count from active FLOPs, attention had to get out of the memory bus's way: first by absorbing wide latent heads onto Tensor Cores, then by delegating local state to sliding windows and delta-rule recurrences, and finally by putting an FP8 indexer in front of whatever global context remained. At 10 trillion parameters, the transformer is no longer a uniform stack of matrix multiplies. It is a tiered memory and routing system, and the silicon underneath it is reshaping itself to match.

---

## References

[^1]: **DeepSeek-AI, *"DeepSeek-V3 Technical Report,"* arXiv:2412.19437 (December 2024).** Specifies the 671B-total / 37B-active architecture across 61 layers ($d_{\text{model}} = 7168$, 256 routed experts + 1 shared expert, top-8 active, node-limited routing cap of $M = 4$ nodes) and Multi-head Latent Attention dimensions ($n_h = 128$, $d_c = 512$, $d_h^C = d_h^V = 128$, $d_h^R = 64$). ([arXiv](https://arxiv.org/abs/2412.19437))

[^2]: **DeepSeek-AI, *"DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models,"* arXiv:2512.02556 (December 2025).** Introduces DeepSeek Sparse Attention (DSA) and the FP8 Lightning Indexer ($H^I = 64$, $d^I = 128$, ReLU scoring over shared keys, and $\text{Top-}k = 2{,}048$ fine-grained token selection into MLA), cutting long-context attention complexity from $O(L^2)$ to $O(Lk)$. ([arXiv](https://arxiv.org/abs/2512.02556))

[^3]: **Moonshot AI, *"Kimi K2: Open Agentic Intelligence,"* arXiv:2507.20534 (July 2025).** Details the 1.04T-total / 32B-active MoE architecture (384 routed experts, top-8 + 1 shared) paired with MLA using 64 attention heads (halved from DeepSeek-V3's 128 heads specifically to bound long-context inference compute overhead). ([arXiv](https://arxiv.org/abs/2507.20534))

[^4]: **Moonshot AI, *"Kimi Linear: An Expressive, Efficient Attention Architecture,"* arXiv:2510.26692 (October 2025).** Introduces Kimi Delta Attention (KDA), a fine-grained gated delta-rule linear attention mechanism interleaved 3:1 with full MLA layers to eliminate linear KV-cache growth on 75% of layers. ([arXiv](https://arxiv.org/abs/2510.26692))

[^5]: **Qwen Team, *"Qwen3-Next-80B-A3B"* (2025).** Hybrid architecture combining 512 fine-grained MoE experts (top-10 routed + 1 shared, 80B total / 3B active) with a 3:1 layer split between fixed-state Gated DeltaNet blocks (36 layers) and wide-head ($d_h = 256$, $n_q = 16$, $n_{kv} = 2$) gated full-attention blocks (12 layers). ([Hugging Face Model Card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct))

[^6]: **Gemma Team, Google DeepMind, *"Gemma 3 Technical Report,"* arXiv:2503.19786 (March 2025).** Replaces Gemma 2's 1:1 local-to-global ratio with a 5:1 interleaved schedule (five 1,024-token sliding-window layers per one global GQA layer) to bound KV-cache memory at 128K context without sacrificing long-range recall. ([arXiv](https://arxiv.org/abs/2503.19786))

[^7]: **OpenAI, *"gpt-oss-120b & gpt-oss-20b Model Card,"* arXiv:2508.10925 (August 2025).** Specifies the 117B-total / 5.1B-active MoE transformer (36 layers, 128 experts, top-4 active) alternating 1:1 between 128-token banded sliding-window layers and global GQA layers with learned softmax attention sinks and MXFP4 expert quantization. ([arXiv](https://arxiv.org/abs/2508.10925))

[^8]: **NVIDIA Blackwell Architecture Technical Brief (2024–2025).** B200 SXM specifications ($2.25\text{ PFLOPS}$ dense BF16, $4.5\text{ PFLOPS}$ dense FP8, 180–192 GB HBM3e at $8.0\text{ TB/s}$, 5th-gen Tensor Core `tcgen05.mma` and Tensor Memory `TMEM`) and GB200 NVL72 rack topology. ([NVIDIA Blackwell](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/))

[^9]: **DeepSeek-AI, *"DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model,"* arXiv:2405.04434 (May 2024).** Original derivation of Multi-head Latent Attention (MLA), joint low-rank KV compression, decoupled RoPE, and associative weight absorption ($W^{UK}$ into $W^{UQ}$, $W^{UV}$ into $W^O$) during autoregressive decoding. ([arXiv](https://arxiv.org/abs/2405.04434))

[^10]: **NVIDIA Vera Rubin Platform & NVL72 / Rubin Ultra Roadmap Announcements (GTC 2025–2026).** Rubin GPU specifications (288 GB HBM4 at $19.2\text{–}22\text{ TB/s}$, $50\text{ PFLOPS}$ NVFP4 inference, $3.6\text{ TB/s}$ NVLink 6), Vera Rubin NVL72 rack capacity (20.7 TB HBM4 + ~54 TB Vera CPU LPDDR5X), multi-rack NVL576 domains, and Groq 3 LPX SRAM decode integration. ([NVIDIA Newsroom](https://nvidianews.nvidia.com/))

[^11]: **SanDisk & SK hynix, *High Bandwidth Flash (HBF) Architecture & Open Compute Project (OCP) Standardization* (2025–2026).** Stacks 3D NAND arrays onto a parallel TSV logic base die over UCIe to provide up to 512 GB per stack and 4 TB per GPU package at $0.4\text{–}3.0\text{ TB/s}$ for read-intensive AI inference weights. ([SK hynix Press Release](https://news.skhynix.com/))

[^12]: **Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao, *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision,"* arXiv:2407.08608 (July 2024).** Quantifies the Hopper H100 throughput gap between Tensor Core matrix multiply ($989\text{ TFLOPS}$ FP16, $1{,}979\text{ TFLOPS}$ FP8) and Special Function Unit exponential `MUFU.EX2` (~$3.9\text{ TFLOPS}$), motivating warp-specialized ping-pong overlap in softmax attention. ([arXiv](https://arxiv.org/abs/2407.08608))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Carbon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above. The MLA weight-absorption equivalence, roofline arithmetic intensities, KV-cache footprints, and MoE batch thresholds were verified locally with NumPy.*
