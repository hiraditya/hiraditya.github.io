---
title: "Looped Transformers Are How We Get to 10T"
date: 2026-12-26 09:00:00 -0800
categories: [Systems, Inference]
tags: [looped-transformers, recurrent-depth, moe, gpu-architecture, hbm, roofline, latent-reasoning, llm-serving]
mermaid: true
math: true
---

{% include katex.html %}

Look at four generations of NVIDIA datacenter silicon across six years, comparing peak dense low-precision Tensor Core compute against HBM capacity and bandwidth per GPU:[^1]

| Accelerator (year) | Peak dense low-precision compute | HBM capacity | HBM bandwidth | Dense ridge point |
| --- | ---: | ---: | ---: | ---: |
| **A100 SXM** (2020) | 624 TOPS (INT8, 1.0×) | 80 GB (1.0×) | 2.04 TB/s (1.0×) | **306 OP/byte** |
| **H100 SXM** (2022) | 1,979 TFLOPS (FP8, 3.2×) | 80 GB (1.0×) | 3.35 TB/s (1.6×) | **591 OP/byte** |
| **B200 SXM** (2024) | 9,000 TFLOPS (NVFP4, 14.4×) | 180 GB (2.25×) | 8.00 TB/s (3.9×) | **1,125 OP/byte** |
| **Rubin** (2026) | 35,000 TFLOPS (NVFP4, 56.1×) | 288 GB (3.6×) | 22.0 TB/s (10.8×) | **1,591 OP/byte** |

Read those multipliers side by side. Between 2020 and 2026, even on strict dense math without sparsity tricks, per-GPU low-precision compute grew **56.1×**. Include Rubin's headline **50,000 TFLOPS** NVFP4 inference ceiling (which relies on its third-generation Transformer Engine's hardware adaptive compression), and the compute jump reaches **80.1×** with a **2,273 OP/byte** ridge point. Part of that jump is narrower operands: the A100 row is INT8 and the Rubin row is 4-bit NVFP4. Over the exact same six years, memory bandwidth grew **10.8×** and HBM capacity per package grew **3.6×**.

That 16-to-1 dense gap (widening to 22-to-1 at Rubin's compressed inference ceiling) between FLOPS growth and HBM capacity growth is not a temporary packaging hiccup. Transistor density and sub-byte Tensor Core formats (`BF16 -> FP8 -> NVFP4`) keep multiplying arithmetic throughput per square millimeter, while HBM stacks remain pinned by reticle-edge interposer shoreline, TSV thermal dissipation, and DRAM cell physics. Every new GPU generation hands us a surplus of cheap FLOPS bolted onto a comparatively small HBM pool.

Yet for the past five years, frontier LLM scaling pushed in the exact opposite direction. Mixture-of-Experts (MoE) scaled total parameter count aggressively while keeping active FLOPs per token small, trading cheap compute for expensive HBM capacity. In [Dense Attention Was Blocking the Batch Size MoE Needed]({% post_url 2026-12-23-dense-attention-was-blocking-the-batch-size-moe-needed %}), we priced a brute-force 10-trillion-parameter (10T) unlooped MoE model: 10.0 TB of weights in FP8, or 5.63 TB in block-scaled NVFP4, before allocating a single gigabyte for KV caches. Even on a 288 GB Rubin GPU, storing 10T physical parameters in NVFP4 takes 20 GPUs just to hold the weights, and filling 2,048 routed experts to Tensor Core tile height ($$M = 64$$) demands 16,384 tokens per decode step.

**Looped transformers** (recurrent-depth models that route hidden states through the same weight-shared block of layers $$k$$ times per token) flip that hardware mismatch on its head.

MoE scales *knowledge capacity* without scaling FLOPs per token. Looping scales *effective depth and serial reasoning FLOPs* without scaling HBM weight capacity. If GPU compute keeps outpacing HBM capacity by an order of magnitude every two generations, looped transformers are the cleanest architectural path to 10T-class intelligence on hardware we can actually build and afford to serve.

```mermaid
flowchart TB
    subgraph HW["Silicon Scaling Asymmetry (2020-2026)"]
        H1["Tensor Core Compute: 56.1x dense (up to 80.1x adaptive NVFP4)"]
        H2["HBM Bandwidth: 10.8x (22 TB/s HBM4)"]
        H3["HBM Capacity: 3.6x (288 GB / GPU)"]
    end

    subgraph AXES["Three Orthogonal Scaling Knobs for 10T Models"]
        A1["MoE (2.5-5T physical params): Knowledge capacity without FLOP bloat"]
        A2["MLA + Lightning Indexer + Gated DeltaNet: Bounded KV state"]
        A3["Looped Depth (k = 2-4): Serial reasoning FLOPs without HBM weight growth"]
    end

    H3 -->|"Forces weight compression"| A3
    H1 -->|"Absorbs surplus FLOPs"| A3
    H2 -->|"Closed by Continuous Depth-wise Batching"| A3
    A1 --> OUT["10T-Effective Model in 1.4-2.8 TB NVFP4"]
    A2 --> OUT
    A3 --> OUT
```

## Looped transformers moved from theory to frontier production in 2025–2026

Weight-tied depth recurrence is not new. Mostafa Dehghani et al. introduced the **Universal Transformer** in 2018, tying layer weights across recurrent depth steps with Adaptive Computation Time and arguing that the model is Turing complete given sufficient memory.[^2] In 2023, Angeliki Giannou et al. proved in *Looped Transformers as Programmable Computers* that a shallow 9-to-13-layer transformer with hand-constructed weights, placed inside a loop, can act as a general-purpose single-instruction computer, executing linear algebra, conditional branches, and even in-context backpropagation on a token scratchpad.[^3]

For years, frontier labs ignored those papers for one practical reason: strict layer tying trained from scratch trailed unshared models at iso-FLOPs. Different depths in a transformer learn different jobs. Early layers normalize token embeddings and syntax, middle layers handle multi-hop composition, and final layers project back toward vocabulary logits. Forcing one weight tensor to play all three roles at once hurt perplexity.

Over the past two years, five efforts worked around that problem and carried looped transformers from small research models to frontier scale:

| Model / Architecture | Scale (physical -> effective) | Loop topology | Key engineering mechanism |
| --- | --- | --- | --- |
| **Huginn-0125, 3.5B** (Geiping et al., Feb 2025)[^4] | 3.5B physical, variable unroll | Prelude + recurrent core + coda | Scales continuous latent test-time depth without verbal CoT supervision |
| **Relaxed Recursive & MoR** (KAIST / Google / Mila, 2024–2025)[^5][^6] | RRT: Gemma 2B uptrained to 1B; MoR: 135M–1.7B from scratch | Shared block + depth-wise LoRA | Per-loop LoRA specialization, token-level adaptive depth routing, Continuous Depth-wise Batching |
| **Ouro-1.4B / 2.6B** (ByteDance Seed, Oct 2025)[^7] | 1.4B -> ~4B dense; 2.6B -> 8B–12B dense | 4 recurrent passes (7.7T tokens) | Entropy-regularized early-exit objective baked directly into pretraining |
| **GLM-5.4** (Zhipu AI / Z.ai, Nov 2026)[^8] | ~744B physical (78L -> 106L) | 26 prelude + 28 middle ($$k = 2$$) + 24 coda | Continued-trained from GLM-5; gated progressive updates, hybrid KV cache, sparse index reuse |
| **Grok 4.8 / 3.6T** (xAI, Dec 2026)[^9] | 1.8T looped (in RL); 3.6T looped ($$k = 2$$) in pretraining | $$k = 2$$ for the 3.6T; nothing else disclosed | Disclosed only in Elon Musk's X posts; the looped 1.8T replaced an unlooped 1.7T as Grok 4.8 |

The two frontier-scale models are **GLM-5.4** and **Grok**. Only GLM-5.4 has published enough, in its blog and released code, to show what looping costs past 500B parameters.

### GLM-5.4: Prelude–Loop–Coda without exploding the KV cache

Zhipu AI did not gamble a full pretraining budget on strict from-scratch weight tying. They started from the pre-trained ~744B **GLM-5** base model (40B active, 78 physical layers) and converted it via continued training into a three-stage sandwich:[^8]

1. **26 Prelude layers** (`loop_prelude_layers: 26`) run once to lift raw tokens into deep semantic representations.
2. **28 Middle layers** (`loop_layers: 28`, `loop_cycles: 2`) loop twice ($$k = 2$$), refining the hidden state over the same parameters.
3. **24 Coda layers** (`loop_coda_layers: 24`) run once to collapse the refined latent state back into output logits.

That turns 78 physical layers into **106 effective layers** (1.36× deeper reasoning compute) with almost no extra weight HBM. Z.ai says the result reaches "intelligence levels comparable to 2T-3T parameter models."[^8]

More interesting than the layer count are the three changes Z.ai made at 750B scale "to balance performance gains with deployment costs." The gates address stability. The other two keep the second pass from doubling KV memory and indexing work:

- **Gated progressive updates.** When you turn an existing model's middle layers into a loop and feed the block output straight back in, Z.ai found that activation norms blow up across iterations. GLM-5.4 adds one gate per iteration. In the released code each gate is a single linear projection to one scalar per token, $$\beta_r = \sigma\!\left(\mathbf{w}_r^{\top}\,\mathrm{RMSNorm}(\mathbf{h}^{(r)}) + b_r\right)$$, and it interpolates between the loop's input and the output of the whole 28-layer block $$F_\theta$$:[^10]

$$\mathbf{h}^{(r+1)} = \mathbf{h}^{(r)} + \beta_r\!\left(\mathbf{h}^{(r)}\right)\left(F_\theta\!\left(\mathbf{h}^{(r)}\right) - \mathbf{h}^{(r)}\right)$$

Z.ai reports that the trained gates split the work. The first pass writes conservatively with small gate values, the second opens the gates to write full updates, and harder tokens get larger first-pass steps.[^8]

- **Hybrid KV caching.** If pass 2 allocated a brand-new full-context KV cache across all 28 looped layers, a 1M-token session's KV memory would bloat right when you were trying to save HBM. GLM-5.4 lets pass 2 reuse the sparse KV that pass 1 selected and keeps only its own new KV inside a 128-token sliding window (`loop_swa_window: 128`).
- **Sparse-attention index reuse.** Running a sparse attention indexer twice across a 1M-token context wastes both latency and HBM reads. Pass 2 reuses the sparse token indices discovered on pass 1, focusing its extra compute on refining representations over the tokens already proven relevant.

### Grok: a looped 1.8T replaced an unlooped 1.7T

On December 18, 2026, Elon Musk wrote that an unlooped 1.7T model would ship the following week as Grok 4.8, followed by a 1.8T model that "is looped and has much improved data" as Grok 4.9. Six days later the plan changed: "We decided to go with the 1.8T looped model for Grok 4.8, as it far outperformed the 1.7T unlooped."[^9] That comparison does not isolate looping, because the 1.8T also trained on better data. The next run is a **3.6T looped ($$k = 2$$) model**, which Musk says takes about 20 days on 220,000 GB300 GPUs with a ~130T-token horizon. None of the posts says which layers loop or how the weights are shared.

Those xAI numbers come from public X posts rather than a technical report. There are no benchmark margins to check, and the 20-day timeline is a claim, not a result. The architectural signal still matters. Two independent frontier teams, Z.ai with open weights on a 744B model and xAI with a 1.8T model in RL and a 3.6T run in pretraining, both chose $$k = 2$$ looping in the same quarter. Depth recurrence has moved past academic curiosity.

### Ouro and Mixture-of-Recursions: Adaptive depth per token

GLM-5.4 runs every token through both passes. Its gates only scale how much each pass writes. Uniform looping still leaves performance on the table because not every token deserves the same depth. Generating `"the"` or closing a JSON brace needs one pass; choosing the induction invariant for a tricky compiler pass or resolving a six-hop coreference needs four.

ByteDance Seed's **Ouro** (`arXiv:2510.25741`, pre-trained on 7.7T tokens with 4 loops) trained an entropy-regularized early-exit gate directly into pretraining. Running all four loops, Ouro-1.4B is competitive with 4B models and Ouro-2.6B matches dense 8B–12B models on reasoning benchmarks such as MATH-500 and BBH.[^7] The gate lets a token stop after fewer loops at inference. Three months before Ouro, KAIST, Google, and Mila's **Mixture-of-Recursions (MoR)** (`arXiv:2507.10524`) had already routed *individual tokens* to different recursion depths with a learned router, combining weight sharing with token-level adaptive compute so easy tokens exit after loop 1 while hard tokens keep iterating.[^6]

## The roofline trap nobody mentions about looped inference

Before we celebrate looped transformers as free compute, kill a common misconception right now.

**Looping a large model sequentially at low batch size does NOT save HBM bandwidth.**

I hate seeing slides claim that a $$k = 2$$ looped model magically halves memory traffic. Check the cache math. Suppose you have a 5T physical model (2.81 TB in NVFP4) spread across 16 Rubin GPUs (~176 GB of weights per GPU). Each Rubin GPU's L2 cache holds tens to a couple hundred megabytes, three orders of magnitude smaller than 176 GB of weights. If you run one request (batch 1) through the prelude and the 28 looped layers, then loop back over those 28 layers a second time before the coda, every weight pass 1 touched gets evicted from L2 long before iteration 2 starts. In an MoE that means only the routed experts, but pass 2 routes again and reads its own experts from HBM. You read the looped block's weights from HBM **twice**.

At batch 1, a $$k = 2$$ looped 5T model saves **2× HBM capacity** (fitting in half as many GPUs as an unlooped 10T model) but moves the **same weight bytes per token** as an unlooped 10T model with the same active fraction. Spread over half as many GPUs with tensor parallelism, that is roughly **2× the single-stream latency**.

So how do looped transformers actually close Rubin's **1,591 OP/byte** dense NVFP4 ridge point (2,273 OP/byte with adaptive compression)? Two mechanisms convert saved HBM capacity directly into higher arithmetic intensity:

1. **Capacity headroom buys larger user batches.** Look at a 32-GPU Vera Rubin serving pod (9.22 TB of HBM4 across 32 × 288 GB GPUs).[^1] Storing an unlooped 10T model in NVFP4 consumes 5.63 TB just for one weight replica, leaving only 3.59 TB (39% of the pod) for KV caches. Dropping physical weights to 2.50T–3.33T via $$k = 3\text{--}4$$ looping shrinks weight storage to **1.41–1.88 TB**, freeing **7.34–7.81 TB** of HBM4 for concurrent KV caches (over **2× more KV headroom** on the exact same silicon, or letting the model fit in a 16-GPU pod where an unlooped 10T model cannot even load).
2. **Continuous Depth-wise Batching (CDB).** Introduced in *Relaxed Recursive Transformers* (`arXiv:2410.20672`), CDB exploits the fact that all $$k$$ loop iterations share the *exact same weight tensor* $$W$$.[^5] Under adaptive-depth early exit (Ouro or MoR), naive synchronous batching starts at $$B$$ tokens on loop 0 and shrinks as tokens exit, leaving only the hard tokens on loop $$k - 1$$, starving Tensor Core tiles and re-streaming $$W$$ for small sub-batches. CDB eliminates that shrinkage by mixing tokens currently at iteration $$r = 0$$, $$r = 1$$, ..., and $$r = k - 1$$ into **one fused GEMM against $$W$$**, streaming $$W$$ once per step at full batch height. Bae et al. estimate up to 2–3× higher throughput from CDB with early exit, but that number comes from simulation, not a measured serving system.[^5]

Here is a small NumPy check of the scheduling claim. It applies one loop step to tokens staggered across four depths, once as four per-depth GEMMs (streaming $$W$$ four times) and once as a single fused GEMM (streaming $$W$$ once). The results agree because each row of `h0 @ W` depends only on its own token. The gates are fixed scalars per depth, a simplification of GLM-5.4's learned per-token gates. The update $$h + g\tanh(hW)$$ is GLM-5.4's interpolation with a residual block $$F(h) = h + \tanh(hW)$$:

```python
import math
import numpy as np

rng = np.random.default_rng(42)
B_users, k_loops, d = 256, 4, 256
W = rng.standard_normal((d, d)) / math.sqrt(d)
gates = [0.45, 0.35, 0.25, 0.20]            # 1. Fixed per-depth gates (GLM-5.4 learns one scalar per token).

h0 = rng.standard_normal((B_users, d))
stage_ids = np.arange(B_users) % k_loops    # 2. Active tokens staggered across loop depths 0..3.

# 3. Naive per-stage scheduling: 4 separate GEMMs of height B/4, streaming W from HBM 4 times.
h_seq = np.zeros_like(h0)
for r in range(k_loops):
    idx = (stage_ids == r)
    h_seq[idx] = h0[idx] + gates[r] * np.tanh(h0[idx] @ W)

# 4. Continuous Depth-wise Batching: fuse ALL k loop depths into ONE GEMM against shared W.
cand_fused = np.tanh(h0 @ W)                # Single weight sweep of W for all B_users tokens!
g_vec = np.array([gates[r] for r in stage_ids])[:, None]
h_cdb = h0 + g_vec * cand_fused

# 5. Same rows, same math. On a CPU BLAS the two match bit for bit; GPU GEMM kernels
#    can change reduction order with matrix shape, so compare to rounding instead.
np.testing.assert_allclose(h_seq, h_cdb, rtol=0, atol=1e-12)
```

Now put those weight-compression numbers next to the fine-grained MoE batch wall we derived in [Dense Attention Was Blocking the Batch Size MoE Needed]({% post_url 2026-12-23-dense-attention-was-blocking-the-batch-size-moe-needed %}), where a 2,048-expert (top-8) MoE layer requires $$B_{\min} = 64 \times (2{,}048 / 8) = 16{,}384$$ concurrent tokens to hand every expert an $$M = 64$$ Tensor Core tile:

| 10T-effective design | Physical params ($$P_{\text{phys}}$$) | NVFP4 weights (0.5625 B/p) | Min Rubin GPUs (weights only) | Free KV HBM4 in 32-GPU pod (9.22 TB) |
| --- | ---: | ---: | ---: | ---: |
| Unlooped ($$k = 1$$) | 10.00T | 5.63 TB | 19.5 GPUs | 3.59 TB (39%) |
| Looped ($$k = 2$$) | 5.00T | 2.81 TB | 9.8 GPUs | 6.40 TB (69%) |
| Looped ($$k = 3$$) | 3.33T | 1.88 TB | 6.5 GPUs | 7.34 TB (80%) |
| Looped ($$k = 4$$) | 2.50T | 1.41 TB | 4.9 GPUs | 7.81 TB (85%) |

Notice how the MoE batch threshold responds depending on which axis you compress. If you hold $$E = 2{,}048$$ experts per layer and shrink **physical layers** by $$k\times$$, each physical layer still needs 16,384 tokens to fill every expert tile. Here looping attacks the wall from the memory side: freeing 2.8–4.2 TB of HBM4 per replica lets the pod hold the KV caches for that batch, while CDB prevents early-exit loops from decaying tile height below $$B$$. If instead you hold layer count fixed and shrink the **physical expert table** per layer by $$k\times$$ (say, $$E = 512$$ experts with top-8 routing looped $$k = 4$$ times so tokens route to fresh expert subsets on each pass), the Tensor Core concurrency threshold itself drops 4× from **16,384** down to **4,096**.

Either way, that table is the entire hardware argument in four rows. At $$k = 3$$ or $$k = 4$$, a 10T-effective model's weights fit inside **5 to 7 Rubin GPUs** (under 10% of an NVL72 rack's 20.7 TB of HBM4), leaving over 18 TB in a full rack for long-context KV caches while driving Tensor Cores hard with the extra serial FLOPs per token.

There is a second hardware regime where looping can beat HBM bandwidth *even at batch 1*: **micro-looping inside SRAM**. NVIDIA's Groq 3 LPX, which I examined in [Prefill and Decode Want Different Computers]({% post_url 2026-08-16-prefill-and-decode-want-different-computers %}), puts 256 LPUs in a rack, each with 500 MB of SRAM at 150 TB/s, for 128 GB at about 40 PB/s in total.[^11] That is too small for GLM-5.4's looped block. Its 28 MoE layers hold roughly 277B parameters, about 155 GB even in NVFP4. NVIDIA's split also keeps attention, and with it the KV cache, on Rubin GPUs and gives LPX the FFN and MoE work. So the realistic version is narrower. A compact shared looped core, or a set of hot shared experts, pinned in LPX SRAM could run its FFN work $$k = 4\text{--}8$$ times per token without re-reading those weights from HBM. Attention still reads the KV cache from HBM on every pass.

## What 10T-effective looped models actually unlock intellectually

Engineers get rightfully skeptical whenever someone talks about "what 10T unlocks," because most commentary jumps straight to vague sci-fi claims. Ground the question in information theory, circuit complexity, and the specific failure modes of today's 500B–1T models.

Two distinct resources determine what a model can solve: **parametric knowledge capacity** (governed by physical weights $$P_{\text{phys}}$$) and **per-token serial reasoning depth** (governed by effective layers $$k \times L$$ and continuous latent width $$d_{\text{model}}$$).

### 1. Breaking the 17-bit Chain-of-Thought bottleneck

For the past two years, the industry scaled reasoning mainly by generating longer explicit Chain-of-Thought (CoT) text traces. Explicit CoT works well when a problem decomposes cleanly into linear English or algebraic steps. It fails badly when a problem requires holding high-dimensional, parallel structure in working memory.

Count the channel capacity of one discrete CoT step. A model with hidden dimension $$d_{\text{model}} = 8{,}192$$ in BF16 holds **131,072 bits** of continuous state in its residual stream (65,536 bits even in FP8). When it emits a Chain-of-Thought token from a 128,000-token vocabulary, the top layer's 131,072-bit state reaches the next position's first layer only as a single discrete token ID carrying at most:

$$\log_2(128{,}000) = 16.97\text{ bits}$$

That is a **7,726× squeeze**, but only on one path. Every layer's keys and values at earlier positions stay in the KV cache, and later tokens attend to them at full precision, so the model does not lose its earlier continuous states. What it loses is depth. A conclusion the top layer reaches at position $$t$$ can feed the lower layers at position $$t + 1$$ only by being sampled as a token. Coconut (Hao et al.) attacks exactly that path by feeding the last hidden state back as the next input embedding instead of a token.[^12] Worse, once a wrong assumption gets sampled into the CoT token stream, later tokens attend to it as if it were settled.

A looped pass closes the same gap from the other side. The top of pass 1 feeds the bottom of pass 2 directly, inside the full **131,072-bit continuous residual space**, before the model commits a single discrete token. Competing hypotheses, constraint graphs, or partial type unifications can stay in vector form across iterations $$r = 1 \dots k$$ instead of collapsing into one sampled token. Z.ai reports this trade on GLM-5.4: average output length drops 10–14% on benchmarks like GPQA-Diamond and MMLU-Pro, because "part of the reasoning shifts from explicit output tokens into the implicit depth of the loop." It also names GLM-5.4's main limitation as getting "caught in overly long 'marathon thinking' loops," which Z.ai says still improve accuracy.[^8] Looping shortens chains of thought. It has not replaced them.

### 2. Moving past constant-depth circuits into iterative solvers

A fixed-depth transformer of $$L$$ layers computes a bounded-depth circuit per token (with log-precision arithmetic it sits inside uniform $$\text{TC}^0$$, unless a chain-of-thought scratchpad adds serial steps).[^13] Take any computation whose sequential dependency chain exceeds $$L$$ hops: deep pointer chasing across an abstract syntax tree, multi-step symbolic simplification, verifying lock-ordering graphs across a kernel, or solving coupled constraints in a CAD assembly. A fixed-depth stack must either approximate it heuristically in one shot or serialize it clumsily into hundreds of verbal tokens.

Looping helps here only if the loop count can grow with the problem. A fixed $$k = 2\text{--}4$$ loop is still a constant-depth circuit, $$k \times L$$ layers deep, and still inside $$\text{TC}^0$$. The results that matter let depth scale with input size. Merrill and Sabharwal show that depth growing as $$\Theta(\log n)$$ in context length is enough to recognize regular languages and decide graph connectivity, which fixed-depth transformers cannot do under standard complexity conjectures. Saunshi et al. show that a $$k$$-layer block looped $$L$$ times nearly matches a $$kL$$-layer model on reasoning tasks like $$p$$-hop induction.[^14] Dehghani et al. and Giannou et al. showed the mechanism: iterating a shared block can run variable-step algorithms (relaxation, backtracking, iterative error correction) directly in latent activations.[^2][^3] Pair that with Ouro / MoR-style adaptive halting, and a model can spend extra iterations where the dependency chain is long instead of wasting uniform compute on predictable tokens. Today's shipped models loop a fixed $$k = 2$$ times. That buys a deeper constant, not a new complexity class.

### 3. Why you still need 2.5T–5T physical parameters underneath the loop

Do not swing to the opposite extreme and assume looping a tiny 7B model 100 times equals a 10T model. It does not.

**Looping scales reasoning depth, not factual storage.** Information-theoretic capacity bounds still hold. Every distinct rare fact consumes bits of physical weight entropy: an undocumented Arm erratum, an obscure LLVM `SelectionDAG` legalization invariant, a subtle organometallic reaction mechanism, or a legacy quirk in a 1998 POSIX utility. A 2.6B model like Ouro can match a 12B model on competition math (MATH-500), where small rule sets compose deeply; it still cannot hold the long tail of specialized scientific and systems knowledge. Ouro's own probes found the same split: looped and non-looped models both store about 2 bits of knowledge per parameter, and looping improves how the model manipulates knowledge, not how much it holds.[^7]

Combining **2.5T–5T physical MoE parameters** with **$$k = 2\text{--}4$$ looped latent depth** puts both pieces in the same forward pass:

- **Whole-system architectural synthesis.** Today's frontier models write strong single-file functions and still lose global invariants across a 50-file systems refactor (a compiler pass interacting with ABI alignment, register pressure, and memory-ordering fences across modules). High-capacity MoE stores the full long-tail semantics of every subsystem while looped latent passes enforce cross-cutting invariants *before* emitting the first line of code.
- **Generalized non-verbal coding (CAD, physical simulation, formal proofs).** Zhipu's push toward "Generalized Coding" with GLM-5.4 (its demos include CAD modeling of a 6-axis robotic arm in FreeCAD, complete games with physics, GLSL-shaded 3D scenes, and code-generated video) points straight at domains where English CoT is a poor intermediate language.[^8] Reasoning over 3D clearances, finite-element constraints, or Lean proof goals maps naturally onto continuous multi-step latent refinement backed by broad parametric priors.
- **Silent, amortized hypothesis search.** Instead of burning 40,000 verbal tokens exploring dead ends in text, a 10T-effective looped model absorbs shallow lookahead, dead-end pruning, and self-consistency checks inside silent latent iterations, reserving explicit CoT for genuinely high-level plans and external tool calls (compilers, SAT/SMT solvers, simulators).

## What can still go wrong

Looped architectures are not free, and three hard engineering obstacles will decide whether $$k$$ stops at 2 or scales to 4 and beyond:

1. **Backpropagation through loops and training stability.** Unrolling a 3T–5T model for $$k = 4$$ loops during pretraining multiplies activation checkpointing memory and deepens gradient paths. Without careful residual gating (like GLM-5.4's progressive updates) or truncated gradient estimators (as Huginn-3.5B explored), gradients either vanish across early iterations or explode on long contexts.
2. **Serving engines hate dynamic per-token depth.** Standard vLLM and SGLang schedulers assume every token in a decode batch executes the exact same static layer graph from layer `0` to layer `L - 1`. Continuous Depth-wise Batching plus token-level early exiting (Mixture-of-Recursions) turns a tidy layer pipeline into a dynamic state machine where tokens jump from layer 53 back to layer 26 or exit early while peer requests keep looping. Compiler and runtime schedulers will have to treat loop depth as a first-class batching dimension alongside sequence length and expert ID.
3. **Diminishing returns beyond $$k \approx 4$$ without specialization.** Strict weight tying hits a representation ceiling when iteration 4 wants to compute a completely different transformation than iteration 1. Expect 10T-effective models to settle into **relaxed recurrence**. Share 98% of the heavy MoE weight matrices across loops, then attach cheap per-iteration LoRA adapters, separate LayerNorm/RMSNorm scales, and per-depth router biases (under 1–2% extra HBM) so every loop pass keeps its own specialized role. That specialization has a serving cost. Tokens at different depths need different adapters next to the shared GEMM, which turns CDB into a multi-LoRA batching problem.

For a decade, scaling LLMs meant buying more HBM to hold more unique weights. Silicon physics just broke that contract: dense Tensor Core FLOPS grew 56× (80× with adaptive compression) while HBM capacity grew 3.6×. MoE spent our HBM budget on breadth; sparse and latent attention cleared the KV bus so large batches could fit; looped transformers spend the remaining FLOPS surplus on depth. Put a 2.5T–5T sparse-MoE backbone inside a gated, KV-sharing loop with Continuous Depth-wise Batching, and 10T-class reasoning stops waiting for ten-terabyte GPUs that physics is not going to deliver on schedule.

---

## References

[^1]: **NVIDIA Datacenter GPU Architecture Specifications (A100, H100, Blackwell B200, Rubin).** Peak dense low-precision throughput and HBM specifications: A100 SXM (624 TOPS dense INT8, 80 GB HBM2e at 2.04 TB/s), H100 SXM (1,979 TFLOPS dense FP8, 80 GB HBM3 at 3.35 TB/s), HGX B200 (9,000 TFLOPS dense NVFP4, 180 GB HBM3e at 8.0 TB/s; the GB200 version is rated 10,000 TFLOPS and 186 GB), and the Rubin GPU on the Vera Rubin platform (35,000 TFLOPS dense NVFP4 training baseline; up to 50,000 TFLOPS NVFP4 inference via 3rd-gen Transformer Engine adaptive compression; 288 GB HBM4 at up to 22 TB/s; NVL72 rack aggregating 20.7 TB HBM4). ([NVIDIA Blackwell](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/), [NVIDIA Newsroom](https://nvidianews.nvidia.com/))

[^2]: **Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Łukasz Kaiser, *"Universal Transformers,"* ICLR 2019 (arXiv:1807.03819).** Introduces depth-wise weight-tied recurrent transformers with per-token Adaptive Computation Time (ACT) and sketches an argument for Turing completeness given sufficient memory. ([arXiv](https://arxiv.org/abs/1807.03819))

[^3]: **Angeliki Giannou, Shashank Rajput, Jy-Yong Sohn, Kangwook Lee, Jason D. Lee, and Dimitris Papailiopoulos, *"Looped Transformers as Programmable Computers,"* ICML 2023 (arXiv:2301.13196).** Demonstrates constructively, with hand-built weights, that a constant-depth transformer executed inside a loop over a token scratchpad can emulate a general-purpose single-instruction computer, linear algebra routines, and iterative in-context learning. ([arXiv](https://arxiv.org/abs/2301.13196))

[^4]: **Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh, Brian R. Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, and Tom Goldstein, *"Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach,"* arXiv:2502.05171 (February 2025).** Introduces Huginn-0125, a 3.5B prelude–recurrent-core–coda language model scaling continuous latent test-time computation without verbal Chain-of-Thought supervision. ([arXiv](https://arxiv.org/abs/2502.05171))

[^5]: **Sangmin Bae, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Seungyeon Kim, and Tal Schuster, *"Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA,"* arXiv:2410.20672 (October 2024).** Shows how depth-wise low-rank adapters recover unshared model quality on weight-tied recursive transformers and introduces Continuous Depth-wise Batching, which the authors estimate in simulation could give up to 2–3× higher inference throughput with early exit. ([arXiv](https://arxiv.org/abs/2410.20672))

[^6]: **Sangmin Bae, Yujin Kim, Reza Bayat, Sungnyun Kim, Jiyoun Ha, Tal Schuster, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Aaron Courville, and Se-Young Yun, *"Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation,"* arXiv:2507.10524 (July 2025).** Combines weight-tied depth recursion with lightweight routers that assign variable loop counts to individual tokens alongside KV-cache sharing strategies. Authors are from KAIST AI, Mila, Google Cloud, Google DeepMind, Google Research, and Université de Montréal. ([arXiv](https://arxiv.org/abs/2507.10524))

[^7]: **Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, Ziniu Li, et al. (ByteDance Seed & collaborators), *"Scaling Latent Reasoning via Looped Language Models,"* arXiv:2510.25741 (October 2025).** Introduces the Ouro (LoopLM) 1.4B and 2.6B models pre-trained on 7.7 trillion tokens with 4 recurrent loops and an entropy-regularized adaptive early-exit objective, with Ouro-1.4B competitive with 4B models and Ouro-2.6B matching dense 8B–12B baselines on reasoning benchmarks such as MATH-500 and BBH. Also finds that looping leaves knowledge capacity at about 2 bits per parameter while improving knowledge manipulation. ([arXiv](https://arxiv.org/abs/2510.25741))

[^8]: **Zhipu AI (Z.ai), GLM-5.4 blog post, model card *"GLM-5.4: Toward Generalized Coding with Our First Loop Transformer,"* and `config.json` (November 2026).** Adapts the ~744B (40B active) GLM-5 base model (78 layers) via continued training into a 26-layer prelude, 28-layer middle loop (run twice, $$k = 2$$, yielding 106 effective layers), and 24-layer coda, introducing gated progressive residual updates, hybrid KV caching with a 128-token sliding window, and sparse-attention index reuse. The blog also reports 10–14% shorter outputs and names "marathon thinking" as the model's main limitation. ([Z.ai blog](https://z.ai/blog/glm-5.4), [GLM-5.4 model card](https://huggingface.co/zai-org/GLM-5.4), [config.json](https://huggingface.co/zai-org/GLM-5.4/blob/main/config.json), [GLM-5 model card](https://huggingface.co/zai-org/GLM-5))

[^9]: **Elon Musk on X (`@elonmusk`), posts of December 18, 24, and 25, 2026.** The December 18 post plans an unlooped 1.7T model as Grok 4.8 and a looped 1.8T model "with much improved data" as Grok 4.9. The December 24 post moves the looped 1.8T to Grok 4.8 because it "far outperformed the 1.7T unlooped." The December 25 post puts a 3.6T looped ($$k = 2$$) run at about 20 days on 220k GB300s with a ~130T-token horizon. ([Dec 18](https://x.com/elonmusk/status/2133743338071212488), [Dec 24](https://x.com/elonmusk/status/2136222634945790377), [Dec 25](https://x.com/elonmusk/status/2136508265571721228))

[^10]: **Hugging Face Transformers PR #52355, *"Add GLM-5.4"* (open as of December 29, 2026).** The `GlmLoopModel` forward pass computes one sigmoid gate per loop pass from the RMS-normalized loop input (`GlmLoopDampGate`, a `hidden_size -> 1` linear layer) and applies `h_in + beta * (block(h_in) - h_in)` after the 28-layer block. Checked at head commit `e3d9a72`. ([GitHub](https://github.com/huggingface/transformers/pull/52355))

[^11]: **NVIDIA Technical Blog, *"Inside NVIDIA Groq 3 LPX: The Low-Latency Inference Accelerator for the NVIDIA Vera Rubin Platform"* (March 16, 2026).** 256 LPUs per rack, each with 500 MB of SRAM and 150 TB/s of on-chip bandwidth, for 128 GB and 40 PB/s per rack. Pairs Vera Rubin NVL72 GPUs for prefill and decode attention with LPX for FFN and MoE execution. ([NVIDIA](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/))

[^12]: **Shibo Hao, Sainbayar Sukhbaatar, DiJia Su, Xian Li, Zhiting Hu, Jason Weston, and Yuandong Tian, *"Training Large Language Models to Reason in a Continuous Latent Space,"* arXiv:2412.06769 (December 2024).** Introduces Coconut (Chain of Continuous Thought), which feeds the last hidden state back as the next input embedding instead of decoding it into a token. ([arXiv](https://arxiv.org/abs/2412.06769))

[^13]: **William Merrill and Ashish Sabharwal, *"The Parallelism Tradeoff: Limitations of Log-Precision Transformers,"* arXiv:2207.00729 (2022), and *"The Expressive Power of Transformers with Chain of Thought,"* arXiv:2310.07923 (2023).** The first proves that transformers with log-precision arithmetic can be simulated by constant-depth logspace-uniform threshold circuits; the second shows how much a chain of intermediate decoding steps adds. ([arXiv 2207.00729](https://arxiv.org/abs/2207.00729), [arXiv 2310.07923](https://arxiv.org/abs/2310.07923))

[^14]: **William Merrill and Ashish Sabharwal, *"A Little Depth Goes a Long Way: The Expressive Power of Log-Depth Transformers,"* arXiv:2503.03961 (March 2025); Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, and Sashank J. Reddi, *"Reasoning with Latent Thoughts: On the Power of Looped Transformers,"* arXiv:2502.17416 (February 2025).** The first shows that depth growing as $$\Theta(\log n)$$ suffices for regular-language recognition and graph connectivity, which fixed depth cannot express under standard conjectures. The second shows that a $$k$$-layer block looped $$L$$ times nearly matches a $$kL$$-layer model on synthetic reasoning tasks. ([arXiv 2503.03961](https://arxiv.org/abs/2503.03961), [arXiv 2502.17416](https://arxiv.org/abs/2502.17416))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon, Claude Opus 5.5). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above. The GPU scaling ratios, Continuous Depth-wise Batching equivalence, and latent-versus-CoT channel capacity calculations were verified locally with NumPy.*
