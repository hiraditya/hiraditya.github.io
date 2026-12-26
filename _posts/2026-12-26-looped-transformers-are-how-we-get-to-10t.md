---
title: "Looped Transformers Are How We Get to 10T"
date: 2026-12-26 09:00:00 -0800
categories: [Systems, Inference]
tags: [looped-transformers, recurrent-depth, moe, gpu-architecture, hbm, roofline, latent-reasoning, llm-serving]
mermaid: true
math: true
---

{% include katex.html %}

Look at four generations of NVIDIA datacenter silicon across six years, comparing peak dense low-precision inference compute against HBM capacity and bandwidth per GPU:[^1]

| Accelerator (year) | Peak dense inference compute | HBM capacity | HBM bandwidth | Dense ridge point |
| --- | ---: | ---: | ---: | ---: |
| **A100 SXM** (2020) | 624 TOPS (INT8, 1.0×) | 80 GB (1.0×) | 2.04 TB/s (1.0×) | **306 OP/byte** |
| **H100 SXM** (2022) | 1,979 TFLOPS (FP8, 3.2×) | 80 GB (1.0×) | 3.35 TB/s (1.6×) | **591 OP/byte** |
| **B200 SXM** (2024) | 9,000 TFLOPS (NVFP4, 14.4×) | 180 GB (2.25×) | 8.00 TB/s (3.9×) | **1,125 OP/byte** |
| **Vera Rubin** (2026) | 35,000 TFLOPS (NVFP4, 56.1×) | 288 GB (3.6×) | 22.0 TB/s (10.8×) | **1,591 OP/byte** |

Read those multipliers side by side. Between 2020 and 2026, even on strict dense math without sparsity tricks, per-GPU low-precision compute grew **56.1×**. Include Rubin's headline **50,000 TFLOPS** NVFP4 inference ceiling (which relies on its third-generation Transformer Engine's hardware adaptive compression), and the compute jump reaches **80.1×** with a **2,273 OP/byte** ridge point. Over the exact same six years, memory bandwidth grew **10.8×** and HBM capacity per package grew **3.6×**.

That 16-to-1 dense gap (widening to 22-to-1 at Rubin's compressed inference ceiling) between FLOPS growth and HBM capacity growth is not a temporary packaging hiccup. Transistor density and sub-byte Tensor Core formats (`BF16 -> FP8 -> NVFP4`) keep multiplying arithmetic throughput per square millimeter, while HBM stacks remain pinned by reticle-edge interposer shoreline, TSV thermal dissipation, and DRAM cell physics. Every new GPU generation hands us a surplus of cheap FLOPS bolted onto a comparatively small HBM pool.

Yet for the past five years, frontier LLM scaling pushed in the exact opposite direction. Mixture-of-Experts (MoE) scaled total parameter count aggressively while keeping active FLOPs per token small, trading cheap compute for expensive HBM capacity. In [Dense Attention Was Blocking the Batch Size MoE Needed]({% post_url 2026-12-23-dense-attention-was-blocking-the-batch-size-moe-needed %}), we priced a brute-force 10-trillion-parameter (10T) unlooped MoE model: 10.0 TB of weights in FP8, or 5.63 TB in block-scaled NVFP4, before allocating a single gigabyte for KV caches. Even on a 288 GB Vera Rubin GPU, storing 10T physical parameters in NVFP4 takes 20 GPUs just to hold the weights, and filling 2,048 routed experts to Tensor Core tile height ($$M = 64$$) demands 16,384 concurrent sequences.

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
        A1["MoE (3-5T physical params): Knowledge capacity without FLOP bloat"]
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

Weight-tied depth recurrence is not new. Mostafa Dehghani et al. introduced the **Universal Transformer** in 2018, tying layer weights across recurrent depth steps with Adaptive Computation Time and proving Turing completeness under unbounded memory.[^2] In 2023, Angeliki Giannou et al. proved in *Looped Transformers as Programmable Computers* that a frozen, shallow 9-to-13-layer transformer placed inside a loop can act as a general-purpose single-instruction computer, executing linear algebra, conditional branches, and even in-context backpropagation on a token scratchpad.[^3]

For years, frontier labs ignored those papers for one practical reason: strict layer tying trained from scratch trailed unshared models at iso-FLOPs. Different depths in a transformer learn different jobs. Early layers normalize token embeddings and syntax, middle layers handle multi-hop composition, and final layers project back toward vocabulary logits. Forcing one weight tensor to play all three roles at once hurt perplexity.

Four breakthroughs over the past two years solved that problem and moved looped transformers straight into trillion-scale production:

| Model / Architecture | Scale (physical -> effective) | Loop topology | Key engineering mechanism |
| --- | --- | --- | --- |
| **Huginn-3.5B** (Geiping et al., Feb 2025)[^4] | 3.5B physical, variable unroll | Prelude + recurrent core + coda | Scales continuous latent test-time depth without verbal CoT supervision |
| **Relaxed Recursive & MoR** (KAIST / Google, 2024–2025)[^5][^6] | Gemma-scale up to 1.7B+ studies | Shared block + depth-wise LoRA | Per-loop LoRA specialization, token-level adaptive depth routing, Continuous Depth-wise Batching |
| **Ouro-1.4B / 2.6B** (ByteDance Seed, Oct 2025)[^7] | 1.4B / 2.6B -> matches 8B–12B dense | 4 recurrent passes (7.7T tokens) | Entropy-regularized early-exit objective baked directly into pretraining |
| **GLM-5.4** (Zhipu AI / Z.ai, 2026)[^8] | ~754B physical (78L -> 106L) | 26 prelude + 28 middle ($$k = 2$$) + 24 coda | Continued-trained from GLM-5; gated progressive updates, hybrid KV cache, sparse index reuse |
| **Grok 4.8 / 3.6T** (xAI, Dec 2026)[^9] | 1.8T swapped in; 3.6T looped ($$k = 2$$) | Full/block $$k = 2$$ weight reuse | Publicly disclosed by Elon Musk; swapped out unlooped 1.7T build after internal eval gains |

Look closely at the two frontier-scale deployments, **GLM-5.4** and **Grok**, because their engineering compromises expose what actually works past 500B parameters.

### GLM-5.4: Prelude–Loop–Coda without exploding the KV cache

Zhipu AI did not gamble a full pretraining budget on strict from-scratch weight tying. They started from the pre-trained ~754B **GLM-5** base model (78 physical layers) and converted it via continued training into a three-stage sandwich:[^8]

1. **26 Prelude layers** (`loop_prelude_layers: 26`) run once to lift raw tokens into deep semantic representations.
2. **28 Middle layers** (`loop_layers: 28`, `loop_cycles: 2`) loop twice ($$k = 2$$), refining the hidden state over the same parameters.
3. **24 Coda layers** (`loop_coda_layers: 24`) run once to collapse the refined latent state back into output logits.

That turns 78 physical layers into **106 effective layers** (1.36× deeper reasoning compute) with nearly zero extra weight HBM, reaching reasoning quality Z.ai positions against 2T–3T unlooped models.[^8]

More interesting than the layer count are the three systems mechanisms GLM-5.4 had to bolt onto the loop to stop 750B-scale recurrence from collapsing:

- **Gated progressive updates.** Naive looping feeds the block output straight back into the residual stream, causing activation norms to drift or oscillate across iterations. GLM-5.4 inserts lightweight per-token, per-iteration gates so each loop writes a controlled fraction of its candidate update into the residual:

$$\mathbf{h}^{(r+1)} = \mathbf{h}^{(r)} + \mathbf{g}_r\!\left(\mathbf{h}^{(r)}\right) \odot F_\theta\!\left(\mathbf{h}^{(r)}\right)$$

- **Hybrid KV caching.** If pass 2 allocated a brand-new full-context KV cache across all 28 looped layers, a 1M-token session's KV memory would bloat right when you were trying to save HBM. GLM-5.4 keeps the full-context KV cache on pass 1 and constrains pass 2 with a short sliding window and cross-loop KV sharing.
- **Sparse-attention index reuse.** Running a sparse attention indexer twice across a 1M-token context wastes both latency and HBM reads. Pass 2 reuses the sparse token indices discovered on pass 1, focusing its extra compute on refining representations over the tokens already proven relevant.

### Grok (`k = 2`): Looped depth beating a wider unlooped sibling

In December 2026, Elon Musk publicly disclosed on X that xAI swapped out an unlooped 1.7T parameter build of Grok 4.8 at the last minute for a **1.8T looped model** because the looped architecture outperformed prior builds in internal testing.[^9] In follow-up posts covering xAI's next pretraining run, a **3.6T looped ($$k = 2$$) model** running across 220,000 NVIDIA GB300 GPUs, he confirmed the core recipe: passing activations through the same weights twice ($$k = 2$$) to double effective depth without doubling unique parameter storage.

Those xAI numbers come from public X posts rather than an audited technical report, so treat the exact benchmark margins and 20-day training timelines cautiously. The architectural signal is still unmistakable. When two independent frontier teams, Z.ai with open weights on GLM-5.4 and xAI on a 220,000-GPU cluster, converge on $$k = 2$$ looped architectures at trillion-parameter scale in the same quarter, depth recurrence has moved past academic curiosity.

### Ouro and Mixture-of-Recursions: Adaptive depth per token

GLM-5.4 and Grok $$k = 2$$ apply a uniform loop count to every token. Uniform looping still leaves performance on the table because not every token deserves the same depth. Generating `"the"` or closing a JSON brace needs one pass; choosing the induction invariant for a tricky compiler pass or resolving a six-hop coreference needs four.

ByteDance Seed's **Ouro** (`arXiv:2510.25741`, pre-trained on 7.7T tokens with up to 4 loops) trained an entropy-regularized early-exit gate directly into pretraining, letting a 2.6B physical model match dense 8B–12B models on MATH-500 and BBH.[^7] Google DeepMind and KAIST's **Mixture-of-Recursions (MoR)** (`arXiv:2507.10524`) goes a step further by routing *individual tokens* to different recursion depths, combining weight sharing with token-level adaptive compute so easy tokens exit after loop 1 while hard tokens keep iterating.[^6]

## The roofline trap nobody mentions about looped inference

Before we celebrate looped transformers as free compute, kill a common misconception right now.

**Looping a large model sequentially at low batch size does NOT save HBM bandwidth.**

I hate seeing slides claim that a $$k = 2$$ looped model magically halves memory traffic. Check the cache math. Suppose you have a 5T physical model (2.81 TB in NVFP4) spread across 16 Rubin GPUs (~176 GB of weights per GPU). Each Rubin GPU's L2 cache holds tens to a couple hundred megabytes, three orders of magnitude smaller than 176 GB of weights. If you run one request (batch 1) from layer 0 through layer 77 and then loop back over the middle 28 layers a second time, every single weight gets evicted from L2 long before iteration 2 starts. You read those weights from HBM **twice**.

At batch 1, a $$k = 2$$ looped 5T model saves **2× HBM capacity** (fitting in half as many GPUs as an unlooped 10T model), while paying the **exact same HBM bandwidth** and **2× single-stream latency** as an unlooped 10T model.

So how do looped transformers actually close Rubin's **1,591 OP/byte** dense NVFP4 ridge point (2,273 OP/byte with adaptive compression)? Two mechanisms convert saved HBM capacity directly into higher arithmetic intensity:

1. **Capacity headroom buys larger user batches.** Look at a 32-GPU Vera Rubin serving pod (9.22 TB of HBM4 across 32 × 288 GB GPUs).[^1] Storing an unlooped 10T model in NVFP4 consumes 5.63 TB just for one weight replica, leaving only 3.59 TB (39% of the pod) for KV caches. Dropping physical weights to 2.50T–3.33T via $$k = 3\text{--}4$$ looping shrinks weight storage to **1.41–1.88 TB**, freeing **7.34–7.81 TB** of HBM4 for concurrent KV caches (over **2× more KV headroom** on the exact same silicon, or letting the model fit in a 16-GPU pod where an unlooped 10T model cannot even load).
2. **Continuous Depth-wise Batching (CDB).** Introduced in *Relaxed Recursive Transformers* (`arXiv:2410.20672`), CDB exploits the fact that all $$k$$ loop iterations share the *exact same weight tensor* $$W$$.[^5] Under adaptive-depth early exit (Ouro or MoR), naive synchronous batching starts at $$B$$ tokens on loop 0 and decays toward $$B / k$$ tokens by loop $$k - 1$$, starving Tensor Core tiles and re-streaming $$W$$ for small sub-batches. CDB eliminates that shrinkage by mixing tokens currently at iteration $$r = 0$$, $$r = 1$$, ..., and $$r = k - 1$$ into **one fused GEMM against $$W$$**, streaming $$W$$ once per step at full batch height.

Here is a runnable NumPy verification demonstrating that per-stage sequential execution (loading $$W$$ separately for each loop stage) and fused Continuous Depth-wise Batching with GLM-5.4-style per-depth progressive gates produce bit-identical results while cutting weight reads by $$k\times$$:

```python
import math
import numpy as np

rng = np.random.default_rng(42)
B_users, k_loops, d = 256, 4, 256
W = rng.standard_normal((d, d)) / math.sqrt(d)
gates = [0.45, 0.35, 0.25, 0.20]            # 1. Per-iteration progressive update gates.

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

assert np.max(np.abs(h_seq - h_cdb)) == 0.0
```

Now put those weight-compression numbers next to the fine-grained MoE batch wall we derived in [Dense Attention Was Blocking the Batch Size MoE Needed]({% post_url 2026-12-23-dense-attention-was-blocking-the-batch-size-moe-needed %}), where a 2,048-expert (top-8) MoE layer requires $$B_{\min} = 64 \times (2{,}048 / 8) = 16{,}384$$ concurrent tokens to hand every expert an $$M = 64$$ Tensor Core tile:

| 10T-effective design | Physical params ($$P_{\text{phys}}$$) | NVFP4 weights (0.5625 B/p) | Min Rubin GPUs (weights only) | Free KV HBM4 in 32-GPU pod (9.22 TB) |
| --- | ---: | ---: | ---: | ---: |
| Unlooped ($$k = 1$$) | 10.00T | 5.63 TB | 19.5 GPUs | 3.59 TB (39%) |
| Looped ($$k = 2$$) | 5.00T | 2.81 TB | 9.8 GPUs | 6.40 TB (69%) |
| Looped ($$k = 3$$) | 3.33T | 1.88 TB | 6.5 GPUs | 7.34 TB (80%) |
| Looped ($$k = 4$$) | 2.50T | 1.41 TB | 4.9 GPUs | 7.81 TB (85%) |

Notice how the MoE batch threshold responds depending on which axis you compress. If you hold $$E = 2{,}048$$ experts per layer and shrink **physical layers** by $$k\times$$ (GLM-5.4's recipe), each physical layer still needs 16,384 tokens to fill every expert tile. Here looping attacks the wall from the memory side: freeing 2.8–4.2 TB of HBM4 per replica lets the pod hold the KV caches for that batch, while CDB prevents early-exit loops from decaying tile height below $$B$$. If instead you hold layer count fixed and shrink the **physical expert table** per layer by $$k\times$$ (say, $$E = 512$$ experts with top-8 routing looped $$k = 4$$ times so tokens route to fresh expert subsets on each pass), the Tensor Core concurrency threshold itself drops 4× from **16,384** down to **4,096**.

Either way, that table is the entire hardware argument in four rows. At $$k = 3$$ or $$k = 4$$, a 10T-effective model's weights fit inside **5 to 7 Rubin GPUs** (under 10% of an NVL72 rack's 20.7 TB of HBM4), leaving over 18 TB in a full rack for long-context KV caches while driving Tensor Cores hard with the extra serial FLOPs per token.

There is a second hardware regime where looping beats HBM bandwidth *even at batch 1*: **micro-looping inside on-package SRAM**. If a future accelerator pairs an HBM4E capacity tier with a 3D-stacked SRAM tier or dedicated SRAM decode rack (the exact architecture behind NVIDIA integrating Groq 3 LPX alongside Vera Rubin, which I examined in [Prefill and Decode Want Different Computers]({% post_url 2026-08-16-prefill-and-decode-want-different-computers %})), keeping a compact, shared looped core or hot shared experts pinned inside 40 PB/s SRAM lets a single token iterate $$k = 4\text{--}8$$ times without touching HBM at all.

## What 10T-effective looped models actually unlock intellectually

Engineers get rightfully skeptical whenever someone talks about "what 10T unlocks," because most commentary jumps straight to vague sci-fi claims. Ground the question in information theory, circuit complexity, and the specific failure modes of today's 500B–1T models.

Two distinct resources determine what a model can solve: **parametric knowledge capacity** (governed by physical weights $$P_{\text{phys}}$$) and **per-token serial reasoning depth** (governed by effective layers $$k \times L$$ and continuous latent width $$d_{\text{model}}$$).

### 1. Breaking the 17-bit Chain-of-Thought bottleneck

For the past two years, the industry scaled reasoning mainly by generating longer explicit Chain-of-Thought (CoT) text traces. Explicit CoT works well when a problem decomposes cleanly into linear English or algebraic steps. It fails badly when a problem requires holding high-dimensional, parallel structure in working memory.

Count the channel capacity of one discrete CoT step. A model with hidden dimension $$d_{\text{model}} = 8{,}192$$ in BF16 holds **131,072 bits** of continuous state in its residual stream (65,536 bits even in FP8). The instant it emits a Chain-of-Thought token from a 128,000-token vocabulary, it projects that 131,072-bit vector down to a single discrete token ID carrying at most:

$$\log_2(128{,}000) = 16.97\text{ bits}$$

Every explicit CoT token forces a **7,726× information compression** through a discrete bottleneck, then tries to reconstruct the lost nuance from text on the next forward pass. Worse, once a wrong assumption gets sampled into the CoT token stream, self-attention anchors on it. That produces the brittle "marathon thinking" spirals Z.ai warn about when models talk themselves into circles.

A looped pass executes an entire multi-layer refinement step inside the full **131,072-bit continuous residual space** before committing a single discrete token. Multiple competing hypotheses, constraint graphs, type unifications, or geometric transforms can stay superposed in vector space and cancel out via interference across iterations $$r = 1 \dots k$$.

### 2. Moving past constant-depth circuits into iterative solvers

A fixed-depth transformer of $$L$$ layers computes a bounded-depth circuit per token (formally sitting inside uniform $$\text{TC}^0$$ complexity without unbounded CoT scratchpads). Take any computation whose sequential dependency chain exceeds $$L$$ hops: deep pointer chasing across an abstract syntax tree, multi-step symbolic simplification, verifying lock-ordering graphs across a kernel, or solving coupled constraints in a CAD assembly. A fixed-depth stack must either approximate it heuristically in one shot or serialize it clumsily into hundreds of verbal tokens.

Looping turns a fixed-depth heuristic circuit into a learned **fixed-point solver**. As Dehghani et al. and Giannou et al. formalized,[^2][^3] iterating a shared transformer block lets the model execute variable-step algorithms (relaxation, backtracking, iterative error correction) directly in latent activations. Pairing that with Ouro / MoR-style adaptive halting means the model allocates depth where algorithmic difficulty actually spikes instead of wasting uniform compute on predictable tokens.

### 3. Why you still need 3T–5T physical parameters underneath the loop

Do not swing to the opposite extreme and assume looping a tiny 7B model 100 times equals a 10T model. It does not.

**Looping scales reasoning depth, not factual storage.** Information-theoretic capacity bounds still hold. Every distinct rare fact consumes bits of physical weight entropy: an undocumented Arm erratum, an obscure LLVM `SelectionDAG` legalization invariant, a subtle organometallic reaction mechanism, or a legacy quirk in a 1998 POSIX utility. A 2.6B model like Ouro can match a 12B model on structured math puzzles (MATH-500) where small rule sets compose deeply; it still cannot hold the long tail of specialized scientific and systems knowledge.

Combining **3T–5T physical MoE parameters** with **$$k = 2\text{--}4$$ looped latent depth** puts both pieces in the same forward pass:

- **Whole-system architectural synthesis.** Today's frontier models write strong single-file functions and still lose global invariants across a 50-file systems refactor (a compiler pass interacting with ABI alignment, register pressure, and memory-ordering fences across modules). High-capacity MoE stores the full long-tail semantics of every subsystem while looped latent passes enforce cross-cutting invariants *before* emitting the first line of code.
- **Generalized non-verbal coding (CAD, physical simulation, formal proofs).** Zhipu's push toward "Generalized Coding" with GLM-5.4 (generating parametric 3D mechanical models, physics simulations, and verified scripts) points straight at domains where English CoT is a poor intermediate language.[^8] Reasoning over 3D clearances, finite-element constraints, or Lean proof goals maps naturally onto continuous multi-step latent refinement backed by broad parametric priors.
- **Silent, amortized hypothesis search.** Instead of burning 40,000 verbal tokens exploring dead ends in text, a 10T-effective looped model absorbs shallow lookahead, dead-end pruning, and self-consistency checks inside silent latent iterations, reserving explicit CoT for genuinely high-level plans and external tool calls (compilers, SAT/SMT solvers, simulators).

## What can still go wrong

Looped architectures are not free, and three hard engineering obstacles will decide whether $$k$$ stops at 2 or scales to 4 and beyond:

1. **Backpropagation through loops and training stability.** Unrolling a 3T–5T model for $$k = 4$$ loops during pretraining multiplies activation checkpointing memory and deepens gradient paths. Without careful residual gating (like GLM-5.4's progressive updates) or truncated gradient estimators (as Huginn-3.5B explored), gradients either vanish across early iterations or explode on long contexts.
2. **Serving engines hate dynamic per-token depth.** Standard vLLM and SGLang schedulers assume every token in a decode batch executes the exact same static layer graph from layer `0` to layer `L - 1`. Continuous Depth-wise Batching plus token-level early exiting (Mixture-of-Recursions) turns a tidy layer pipeline into a dynamic state machine where tokens jump from layer 53 back to layer 26 or exit early while peer requests keep looping. Compiler and runtime schedulers will have to treat loop depth as a first-class batching dimension alongside sequence length and expert ID.
3. **Diminishing returns beyond $$k \approx 4$$ without specialization.** Strict weight tying hits a representation ceiling when iteration 4 wants to compute a completely different transformation than iteration 1. Expect 10T-effective models to settle into **relaxed recurrence**. Share 98% of the heavy MoE weight matrices across loops, then attach cheap per-iteration LoRA adapters, separate LayerNorm/RMSNorm scales, and per-depth router biases (under 1–2% extra HBM) so every loop pass keeps its own specialized role.

For a decade, scaling LLMs meant buying more HBM to hold more unique weights. Silicon physics just broke that contract: dense Tensor Core FLOPS grew 56× (80× with adaptive compression) while HBM capacity grew 3.6×. MoE spent our HBM budget on breadth; sparse and latent attention cleared the KV bus so large batches could fit; looped transformers spend the remaining FLOPS surplus on depth. Put a 3T–5T sparse-MoE backbone inside a gated, KV-sharing loop with Continuous Depth-wise Batching, and 10T-class reasoning stops waiting for ten-terabyte GPUs that physics is not going to deliver on schedule.

---

## References

[^1]: **NVIDIA Datacenter GPU Architecture Specifications (A100, H100, Blackwell B200, Vera Rubin).** Peak dense low-precision throughput and HBM specifications: A100 SXM (624 TOPS dense INT8, 80 GB HBM2e at 2.04 TB/s), H100 SXM (1,979 TFLOPS dense FP8, 80 GB HBM3 at 3.35 TB/s), B200 SXM (9,000 TFLOPS dense NVFP4, 180 GB HBM3e at 8.0 TB/s), and Vera Rubin GPU (35,000 TFLOPS dense NVFP4 training baseline; up to 50,000 TFLOPS NVFP4 inference via 3rd-gen Transformer Engine adaptive compression; 288 GB HBM4 at up to 22 TB/s; NVL72 rack aggregating 20.7 TB HBM4). ([NVIDIA Blackwell](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/), [NVIDIA Newsroom](https://nvidianews.nvidia.com/))

[^2]: **Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Łukasz Kaiser, *"Universal Transformers,"* ICLR 2019 (arXiv:1807.03819).** Introduces depth-wise weight-tied recurrent transformers with per-token Adaptive Computation Time (ACT) and proves Turing completeness under sufficient memory. ([arXiv](https://arxiv.org/abs/1807.03819))

[^3]: **Angeliki Giannou, Shashank Rajput, Jy-Yong Sohn, Kangwook Lee, Jason D. Lee, and Dimitris Papailiopoulos, *"Looped Transformers as Programmable Computers,"* ICML 2023 (arXiv:2301.13196).** Demonstrates constructively that a constant-depth transformer executed inside a loop over a token scratchpad can emulate a general-purpose single-instruction computer, linear algebra routines, and iterative in-context learning. ([arXiv](https://arxiv.org/abs/2301.13196))

[^4]: **Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh, Brian R. Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, and Tom Goldstein, *"Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach,"* arXiv:2502.05171 (February 2025).** Introduces Huginn-3.5B, a prelude–recurrent-core–coda language model scaling continuous latent test-time computation without verbal Chain-of-Thought supervision. ([arXiv](https://arxiv.org/abs/2502.05171))

[^5]: **Sangmin Bae, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Seungyeon Kim, and Tal Schuster, *"Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA,"* arXiv:2410.20672 (October 2024).** Shows how depth-wise low-rank adapters recover unshared model quality on weight-tied recursive transformers and introduces Continuous Depth-wise Batching for 2–3× higher inference throughput. ([arXiv](https://arxiv.org/abs/2410.20672))

[^6]: **Sangmin Bae, Yujin Kim, Reza Bayat, Sungnyun Kim, Jiyoun Ha, Tal Schuster, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Aaron Courville, and Se-Young Yun, *"Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation,"* arXiv:2507.10524 (July 2025).** Combines weight-tied depth recursion with lightweight routers that assign variable loop counts to individual tokens alongside KV-cache sharing strategies. ([arXiv](https://arxiv.org/abs/2507.10524))

[^7]: **Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, Ziniu Li, et al. (ByteDance Seed & collaborators), *"Scaling Latent Reasoning via Looped Language Models,"* arXiv:2510.25741 (October 2025).** Introduces the Ouro (LoopLM) 1.4B and 2.6B models pre-trained on 7.7 trillion tokens with 4 recurrent loops and an entropy-regularized adaptive early-exit objective, matching dense 8B–12B baselines on MATH-500 and BBH. ([arXiv](https://arxiv.org/abs/2510.25741))

[^8]: **Zhipu AI (Z.ai), *GLM-5.4 Loop Transformer Release & Technical Documentation* (2026).** Adapts the ~754B GLM-5 base model (78 layers) via continued training into a 26-layer prelude, 28-layer middle loop (run twice, $$k = 2$$, yielding 106 effective layers), and 24-layer coda, introducing gated progressive residual updates, hybrid KV caching, and sparse-attention index reuse. ([Z.ai](https://z.ai/))

[^9]: **Elon Musk on X (`@elonmusk`), Grok 4.8 1.8T Looped Model Swap & 3.6T Looped (`k = 2`) Training Disclosures (December 2026).** Public posts announcing xAI's replacement of an unlooped 1.7T Grok 4.8 build with a 1.8T looped model based on internal evaluations, alongside pretraining of a 3.6T $$k = 2$$ looped model on 220,000 NVIDIA GB300 GPUs. ([X / Status 2136222634945790377](https://x.com/elonmusk/status/2136222634945790377))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above. The GPU scaling ratios, Continuous Depth-wise Batching equivalence, and latent-versus-CoT channel capacity calculations were verified locally with NumPy.*
