---
title: "Speculative Decoding Is Branch Prediction for the Memory Wall"
date: 2026-12-30 07:00:00 -0800
categories: [Systems, Inference]
tags: [inference, speculative-decoding, roofline, eagle, medusa, mtp, gpu, llm-serving]
mermaid: true
math: true
---

{% include katex.html %}

An NVIDIA H100 SXM running a 70B FP8 model at batch size 1 streams 70 GB of weights from HBM3 at 3.35 TB/s to emit one token.[^1] That memory sweep takes 20.90 milliseconds. The FP8 Tensor Cores finish the 140 billion multiply-adds for that token in 71 microseconds. For 99.66% of every decode step, your matrix engines sit dark while the memory bus drains.

No GEMV kernel rewrite fixes that ratio. In [Prefill and Decode Want Different Computers]({% post_url 2026-08-16-prefill-and-decode-want-different-computers %}), we derived the ceiling directly: single-stream decode runs at 1 FLOP/byte in BF16 (2 OP/byte in FP8), three orders of magnitude below modern GPU compute peaks. In [Looped Transformers Are How We Get to 10T]({% post_url 2026-12-26-looped-transformers-are-how-we-get-to-10t %}), I argued that looped models spend those spare FLOPs vertically on serial reasoning depth. **Speculative decoding** spends the exact same surplus horizontally, verifying several future tokens inside one weight sweep.

Leviathan, Kalman, and Matias at Google Research (ICML 2023)[^2] and Chen et al. at DeepMind[^3] arrived at the mechanism independently: use a cheap draft mechanism to propose $$\gamma$$ tokens serially, verify all $$\gamma + 1$$ positions in one parallel target forward pass, and run modified rejection sampling so the output matches the target distribution identically. Not approximately. Identically.

CPU architects built this thirty years ago to survive the DRAM latency wall. Out-of-order cores predict branches, execute speculatively on idle ports, commit hits, and squash the reorder buffer on misses. Speculative decoding makes the same bet against HBM bandwidth. And like branch prediction, it is not free at every operating point. Once continuous batching pushes verification tokens past the GPU's compute ridge point, speculation stops spending idle FLOPs and starts burning active Tensor Core cycles on rejected guesses, slowing down both throughput and latency.

## The roofline proof: why eight tokens cost the same as one

Take a dense transformer with $$P$$ parameters and weight footprint $$b$$ bytes per parameter ($$b = 2$$ for BF16, $$b = 1$$ for FP8, $$b = 0.5625$$ for block-scaled NVFP4 carrying one 8-bit E4M3 scale per 16 weights). Linear projections execute $$2P$$ FLOPs per token and stream $$bP$$ weight bytes once per forward pass. Processing $$M$$ tokens in parallel yields linear-layer arithmetic intensity:

$$I(M) = \frac{2 P M}{b P} = \frac{2 M}{b} \ \text{OP/byte}$$

Parameter count $$P$$ cancels out. Standard decode runs $$M = B$$; speculative verification with lookahead $$\gamma$$ feeds each sequence's last accepted token plus $$\gamma$$ drafts, so $$M = B(\gamma + 1)$$. A GPU crosses from memory-bound to compute-bound when $$I(M)$$ hits its ridge point $$R = \text{Peak FLOP/s} / \text{Peak BW}$$, defining the critical token count per step:

$$M_{\text{ridge}} = \frac{R \cdot b}{2}$$

Evaluate that identity against official dense specifications for NVIDIA H100 SXM and B200 SXM on a 70B dense model:[^1]

| Accelerator and weight dtype | Peak dense compute | HBM bandwidth | Ridge point $$R$$ | Critical tokens $$M_{\text{ridge}}$$ | 70B weight size | Single-sweep $$T_{\text{mem}}$$ | $$I(1)$$ | $$I(8)$$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **H100 SXM** (BF16, 2 B/p) | 989 TFLOPS | 3.35 TB/s | 295.2 OP/byte | **295.2** | 140.0 GB | 41.79 ms | 1.00 | 8.00 |
| **H100 SXM** (FP8, 1 B/p) | 1,979 TFLOPS | 3.35 TB/s | 590.7 OP/byte | **295.4** | 70.0 GB | 20.90 ms | 2.00 | 16.00 |
| **B200 SXM** (BF16, 2 B/p) | 2,250 TFLOPS | 8.00 TB/s | 281.2 OP/byte | **281.2** | 140.0 GB | 17.50 ms | 1.00 | 8.00 |
| **B200 SXM** (FP8, 1 B/p) | 4,500 TFLOPS | 8.00 TB/s | 562.5 OP/byte | **281.2** | 70.0 GB | 8.75 ms | 2.00 | 16.00 |
| **B200 SXM** (NVFP4, 0.5625 B/p) | 9,000 TFLOPS | 8.00 TB/s | 1,125.0 OP/byte | **316.4** | 39.4 GB | 4.92 ms | 3.56 | 28.44 |

Look at two structural properties in that table.

First, cutting precision from BF16 to FP8 doubles the OP/byte ridge point (295.2 to 590.7 on H100; 281.2 to 562.5 on B200) while leaving $$M_{\text{ridge}}$$ unchanged: compute doubles and weight bytes halve together. Tensor parallelism preserves $$M_{\text{ridge}}$$ too. Sharding a 140 GB BF16 70B model across two or four 80 GB H100s scales aggregate FLOPs and HBM bandwidth by the same factor, keeping their ratio constant aside from AllReduce overhead.

Second, at $$B = 1$$ and $$\gamma = 7$$, verifying $$\gamma + 1 = 8$$ tokens in one pass streams the exact same 70 GB (FP8) or 140 GB (BF16) weights once. On H100 FP8, intensity jumps from 2.00 to 16.00 OP/byte, still **37x below** the 590.7 OP/byte ridge point. Tensor Core compute takes just 0.57 ms, completely hidden behind the 20.90 ms weight read. On B200 NVFP4 (fitting 39.4 GB of weights inside 180 GB of HBM3e), intensity rises from 3.56 to 28.44 OP/byte, **40x below** 1,125 OP/byte. Under the roofline $$\max(T_{\text{mem}}, T_{\text{compute}})$$, verifying 8 tokens takes the exact same wall-clock time as generating 1. On real silicon, small-$$M$$ tile quantization and 8-query attention add a few percent, not 8x.

## Branch prediction for the memory wall, and where the analogy breaks

Every stage of speculative decoding maps onto a classic out-of-order CPU pipeline:

| Role | Out-of-order superscalar CPU | Speculative LLM decoding |
| --- | --- | --- |
| Predictor | Branch predictor (TAGE, BTB) | Draft model, EAGLE head, MTP module, or n-gram lookup |
| Speculative window | Reorder buffer (ROB) in-flight ops | Packed linear chain or candidate token tree ($$\gamma$$ or $$K$$ nodes) |
| Parallel execution | Idle ALU ports executing past branches | Target model verifying $$\gamma + 1$$ tokens in one weight sweep |
| Verification gate | Branch resolution unit | Modified rejection sampler comparing $$p(x)$$ vs $$q(x)$$ |
| Misprediction recovery | Pipeline flush, ROB squash, rename restore | Drop rejected suffix, sample residual $$p'(x)$$, rewind KV cache |
| Resource arbitrage | Idle ports hiding instruction-fetch latency | Idle Tensor Cores hiding HBM weight-sweep latency |

Push that analogy into production serving and it breaks in three places.

### Break 1: High batch size flips free FLOPs into a compute tax

A CPU core runs one thread (or two SMT threads) on fixed front-end hardware. Serving 100 users means buying more cores, not overloading one core's ALU ports. A GPU serving engine crams $$B$$ users into the *same* Tensor Cores via continuous batching.

Take 70B FP8 on H100 SXM ($$M_{\text{ridge}} = 295.4$$) at $$B = 128$$ with $$\gamma = 5$$. Baseline decode runs $$M = 128$$ tokens and stays memory-bound at 20.90 ms. Turn speculation on and the verification batch jumps to $$M = 128 \times 6 = 768$$ tokens, blowing past the ridge point by 2.6x. Target verification stretches from 20.90 ms to 54.33 ms before you even count the 5 draft steps.

Across the batch axis, speculative decoding hits three regimes:

1. **Memory-bound ($$B(\gamma + 1) \le M_{\text{ridge}}$$).** Verification is free ($$T_{\text{verify}} = T_{\text{base}}$$), holding batch-1 speedup flat.
2. **Transition ($$B < M_{\text{ridge}} < B(\gamma + 1)$$).** Baseline stays memory-bound while verification turns compute-bound ($$T_{\text{verify}} = T_{\text{mem}} \cdot B(\gamma + 1) / M_{\text{ridge}}$$). Speedup decays as $$1 / B$$ and crosses below $$1.0\times$$.
3. **Compute-bound ($$B \ge M_{\text{ridge}}$$).** Both baseline and verification are compute-bound, so $$T_{\text{verify}} / T_{\text{base}} = \gamma + 1$$. Because $$\mathbb{E}[\text{tokens}] < \gamma + 1$$ whenever $$\alpha < 1$$, every rejected guess wastes active FLOPs:

$$S_{\infty} \le \frac{\mathbb{E}[\text{tokens}]}{\gamma + 1} < 1$$

Past the ridge point, speculation strictly degrades both throughput and latency.

### Break 2: Long-context KV reads pull high batches back behind the memory wall

Short-context math assumes weights dominate HBM traffic. Long context flips that assumption. Sadhukhan et al. proved in *MagicDec* (ICLR 2025) that KV-cache reads scale as $$B \times L$$ and drag decoding back into the memory-bound regime even at batch sizes of 32 to 256.[^4]

Check the numbers on a 70B FP8 GQA model (80 layers, 64 query heads, 8 KV heads, head dim 128, 160 KiB/token of KV state) across 8 H100 SXM GPUs (TP=8, 26.8 TB/s aggregate HBM3, 15,832 TFLOPS FP8) at $$B = 64$$ and $$\gamma = 5$$ ($$M = 384$$ tokens):

- **Short context ($$L \approx 0$$):** 70 GB of weights take 2.61 ms to stream while 384 tokens of linear compute take 3.40 ms. Compute-bound.
- **Long context ($$L = 16{,}384$$):** 64 sequences add **171.8 GB** of KV-cache reads per step (241.8 GB total), lifting $$T_{\text{mem}}$$ to **9.02 ms**. Linear FLOPs (53.76 TFLOPs) plus attention FLOPs (16.49 TFLOPs) take only **4.44 ms**.

Long context flips a compute-bound batch straight back to memory-bound (9.02 ms vs 4.44 ms). MagicDec pairs this regime with a sparse KV cache on the draft model so drafting does not choke on the same KV traffic, achieving up to 2.51x speedup on Llama-3.1-8B at batch sizes 32 to 256.[^4] Gating speculation on $$B$$ alone misses half the physics.

### Break 3: Stochastic verification and chip boundaries

A CPU branch resolves to one bit. An LLM outputs a probability distribution $$p(x)$$ over 128,000 tokens. Checking `draft == argmax(p)` works only for greedy decoding ($$T = 0$$); at nonzero temperature, exactness requires modified rejection sampling over $$p(x)$$ and $$q(x)$$.

Distance hurts too. A CPU branch predictor sits microns from the ALU; a pipeline flush takes ~15 cycles. Putting a draft model and target verifier on separate accelerators across a network injects fabric round-trip latency into a loop that fires every few milliseconds. In [Heterogeneity Moved Inside the Chip]({% post_url 2026-08-26-heterogeneity-moved-inside-the-chip %}), we examined OpenAI's Jalapeno ASIC at Hot Chips 2026: OpenAI priced that exact draft-verify network hop and rejected physical disaggregation, keeping prefill, draft, and verification on one internally heterogeneous die.

## Exact lossless rejection sampling and the speedup equation

Suppose at step $$i \in \{1, \dots, \gamma\}$$, the drafter proposes $$x_i \sim q_i(x)$$. The target forward pass returns conditional distributions $$p_1(x), \dots, p_\gamma(x)$$ plus one bonus distribution $$p_{\gamma+1}(x)$$ conditioned on all $$\gamma$$ drafts. Walking $$i = 1 \dots \gamma$$, modified rejection sampling does:[^2][^3]

1. Draw $$u_i \sim \text{Uniform}(0, 1)$$.
2. If $$u_i < \min\!\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right)$$, accept $$x_i$$ and advance.
3. Otherwise, discard $$x_i, \dots, x_\gamma$$ and draw one replacement token from the residual distribution:

$$p_i'(x) = \frac{\max(0, p_i(x) - q_i(x))}{\sum_{y} \max(0, p_i(y) - q_i(y))}$$

4. If all $$\gamma$$ drafts survive, draw one bonus token from $$p_{\gamma+1}(x)$$.

Here is why the marginal output distribution equals $$p(x)$$ identically. Drop index $$i$$. Total acceptance probability across all draft proposals is:

$$\beta = \sum_{y} q(y) \min\!\left(1, \frac{p(y)}{q(y)}\right) = \sum_{y} \min(p(y), q(y)) = 1 - \text{TVD}(p, q)$$

Therefore rejection probability equals the normalizing denominator of $$p'(x)$$:

$$1 - \beta = \sum_{y} \bigl(p(y) - \min(p(y), q(y))\bigr) = \sum_{y} \max(0, p(y) - q(y))$$

Now check both cases for any token $$x$$:

- **Case 1 ($$p(x) \le q(x)$$):** Accepted with probability $$q(x) \cdot (p(x) / q(x)) = p(x)$$. Residual mass $$\max(0, p(x) - q(x)) = 0$$, so fallback probability is 0. Total: $$p(x)$$.
- **Case 2 ($$p(x) > q(x)$$):** Accepted with probability $$q(x) \cdot 1 = q(x)$$. Drawn on rejection with probability $$(1 - \beta) \cdot \frac{p(x) - q(x)}{1 - \beta} = p(x) - q(x)$$. Total: $$q(x) + (p(x) - q(x)) = p(x)$$.

Do not cut corners by resampling from $$p(x)$$ directly on rejection. That is a classic implementation bug. Every token with $$q(x) > p(x)$$ already received its exact mass $$p(x)$$ via acceptance; sampling from $$p(x)$$ on rejection hands it an extra $$(1 - \beta) p(x)$$ of mass and biases generation toward whatever the draft model over-predicts.

Now count expected tokens per cycle under stationary per-token acceptance rate $$\alpha = \mathbb{E}[\beta]$$. Every step emits at least 1 token (even if token 1 rejects, you emit its corrected draw). You emit at least $$k + 1$$ tokens iff the first $$k$$ drafts survive (probability $$\alpha^k$$ for $$k = 1, \dots, \gamma$$). Summing those survival probabilities yields:[^2]

$$\mathbb{E}[\text{tokens}] = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$$

Let $$c = T_{\text{draft}} / T_{\text{target}}$$ be the cost of one draft step relative to a memory-bound target sweep. Inside the memory-bound regime, one cycle takes $$(1 + \gamma \cdot c) T_{\text{target}}$$, giving speedup:[^2]

$$S_{\text{mem}} = \frac{\mathbb{E}[\text{tokens}]}{1 + \gamma \cdot c} = \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(1 + \gamma \cdot c)}$$

Across the full roofline (normalizing memory-bound target step time to 1 and letting $$r_d$$ denote the draft model's compute fraction of target FLOPs per token):

$$S(B) = \mathbb{E}[\text{tokens}] \cdot \frac{\max(1,\ B / M_{\text{ridge}})}{\max\!\left(1,\ \frac{B(\gamma + 1)}{M_{\text{ridge}}}\right) + \gamma \cdot \max\!\left(c,\ \frac{r_d B}{M_{\text{ridge}}}\right)}$$

Setting $$S(B^*) = 1$$ inside the transition window (where $$r_d < c$$ keeps lightweight drafting below its compute wall) yields the closed-form crossover batch size:

$$B^* = M_{\text{ridge}} \cdot \frac{\mathbb{E}[\text{tokens}] - \gamma \cdot c}{\gamma + 1}$$

Because $$\mathbb{E}[\text{tokens}] < \gamma + 1$$ for all $$\alpha < 1$$, $$B^*$$ always sits strictly below $$M_{\text{ridge}}$$. Speculation breaks even before baseline decode turns compute-bound. Two real-world factors shift the exact numbers: conditional acceptance decays slightly with depth and varies heavily by entropy (JSON boilerplate exceeds 85% while open prose drops near 55%), and sustained kernel efficiency shifts the effective ridge point to $$M_{\text{ridge,eff}} = M_{\text{ridge}} \cdot (\eta_{\text{comp}} / \eta_{\text{bw}})$$ (roughly 240 tokens on H100 if FP8 GEMMs sustain 65% of peak against 80% HBM efficiency).

## Verified simulation: distribution proof and the batch crossover surface

The script below runs both checks in NumPy: 200,000 trials of modified rejection sampling comparing exact residual recovery against naive $$p(x)$$ resampling on a mismatched 16-token distribution ($$\text{TVD}(p, q) = 0.2619$$), followed by the roofline speedup surface for 70B FP8 on H100 SXM ($$M_{\text{ridge}} = 295.4$$) with a lightweight EAGLE/MTP-class drafter ($$c = 0.04$$, $$r_d = 0.02$$).

```python
import numpy as np

rng = np.random.default_rng(42)

# 1. Skewed target distribution p and mismatched draft distribution q over 16 tokens.
#    Draft over-predicts some tokens (q > p) and under-predicts others (q < p).
logits_p = np.array([2.8, 2.2, 1.5, 1.1, 0.8, 0.4, 0.1, -0.2,
                     -0.5, -0.8, -1.1, -1.4, -1.7, -2.0, -2.4, -3.0])
logits_q = np.array([2.1, 2.7, 1.9, 0.5, 1.3, 0.1, 0.6, -0.6,
                     -0.1, -1.2, -0.7, -1.8, -1.1, -2.3, -1.9, -2.8])

def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()

p, q = softmax(logits_p), softmax(logits_q)

# 2. Compute residual distribution p'(x) = norm(max(0, p(x) - q(x))).
#    Only tokens where the draft under-allocated probability mass appear here.
residual = np.maximum(0.0, p - q)
p_residual = residual / residual.sum()

# 3. Run 200,000 independent trials of modified rejection sampling.
N = 200_000
draft_x = rng.choice(len(p), size=N, p=q)
accept = rng.random(N) < np.minimum(1.0, p[draft_x] / q[draft_x])

# 4. Exact recovery draws from p'(x) on rejection; naive buggy recovery draws from p(x).
samples_exact = np.where(accept, draft_x, rng.choice(len(p), size=N, p=p_residual))
samples_naive = np.where(accept, draft_x, rng.choice(len(p), size=N, p=p))

emp_exact = np.bincount(samples_exact, minlength=len(p)) / N
emp_naive = np.bincount(samples_naive, minlength=len(p)) / N

tvd_exact = 0.5 * np.abs(emp_exact - p).sum()
tvd_naive = 0.5 * np.abs(emp_naive - p).sum()
beta_theory = np.minimum(p, q).sum()

print(f"beta_theory={beta_theory:.5f}  accept_emp={accept.mean():.5f}")
print(f"TVD(exact, p)={tvd_exact:.5f}  TVD(naive, p)={tvd_naive:.5f}")
assert tvd_exact < 0.005

# 5. Piecewise roofline speedup model for 70B FP8 on H100 SXM (M_ridge = 295.4 tokens).
#    Draft cost c = 0.04 models a lightweight EAGLE/MTP single-layer head at small B,
#    scaling into compute-bound territory once draft_compute_frac * B / M_ridge > c.
M_ridge = (1979e12 / 3.35e12) / 2.0  # 295.373 tokens
c_draft, draft_compute_frac = 0.04, 0.02

def expected_tokens(alpha, gamma):
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)

def speedup(alpha, gamma, B):
    t_base = max(1.0, B / M_ridge)
    t_verify = max(1.0, (B * (gamma + 1)) / M_ridge)
    t_draft = gamma * max(c_draft, draft_compute_frac * B / M_ridge)
    return expected_tokens(alpha, gamma) * t_base / (t_verify + t_draft)

def crossover_batch(alpha, gamma):
    return M_ridge * (expected_tokens(alpha, gamma) - gamma * c_draft) / (gamma + 1)

for alpha in (0.50, 0.70, 0.85):
    for gamma in (3, 5, 8):
        e_tok = expected_tokens(alpha, gamma)
        b_star = crossover_batch(alpha, gamma)
        s_vals = [speedup(alpha, gamma, b) for b in (1, 16, 32, 64, 128, 256, 512)]
        cols = " ".join(f"{s:5.2f}x" for s in s_vals)
        print(f"a={alpha:.2f} g={gamma} E={e_tok:.2f} B*={b_star:5.1f} | {cols}")
```

On the distribution test, theoretical acceptance is $$\beta = 0.73810$$ and empirical acceptance lands at **0.73879**. Exact residual recovery hits **`TVD = 0.00181`** (max single-token error 0.00065, well under 0.005). Naive resampling from $$p(x)$$ explodes **64x** to **`TVD = 0.11669`**.

Here is the verified speedup surface across $$\alpha \in \{0.50, 0.70, 0.85\}$$, $$\gamma \in \{3, 5, 8\}$$, and batch sizes up to 512 (with $$B_{\text{knee}} = M_{\text{ridge}} / (\gamma + 1)$$ marking the end of the memory-bound plateau):

| $$\alpha$$ | $$\gamma$$ | $$\mathbb{E}[\text{tok}]$$ | $$B_{\text{knee}}$$ | Crossover $$B^*$$ | $$B=1$$ | $$B=16$$ | $$B=32$$ | $$B=64$$ | $$B=128$$ | $$B=256$$ | $$B=512$$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 3 | 1.88 | 73.8 | **129.6** | 1.67x | 1.67x | 1.67x | 1.67x | 1.01x | 0.52x | 0.46x |
| 0.50 | 5 | 1.97 | 49.2 | **87.1** | 1.64x | 1.64x | 1.64x | 1.31x | 0.70x | 0.36x | 0.32x |
| 0.50 | 8 | 2.00 | 32.8 | **55.0** | 1.51x | 1.51x | 1.51x | 0.88x | 0.47x | 0.25x | 0.22x |
| 0.70 | 3 | 2.53 | 73.8 | **178.2** | 2.26x | 2.26x | 2.26x | 2.26x | 1.37x | 0.71x | 0.62x |
| 0.70 | 5 | 2.94 | 49.2 | **134.9** | 2.45x | 2.45x | 2.45x | 1.96x | 1.05x | 0.54x | 0.48x |
| 0.70 | 8 | 3.20 | 32.8 | **94.5** | 2.42x | 2.42x | 2.42x | 1.41x | 0.76x | 0.39x | 0.35x |
| 0.85 | 3 | 3.19 | 73.8 | **226.4** | 2.85x | 2.85x | 2.85x | 2.85x | 1.72x | 0.89x | 0.78x |
| 0.85 | 5 | 4.15 | 49.2 | **194.6** | 3.46x | 3.46x | 3.46x | 2.77x | 1.48x | 0.77x | 0.68x |
| 0.85 | 8 | 5.12 | 32.8 | **157.6** | 3.88x | 3.88x | 3.88x | 2.26x | 1.21x | 0.63x | 0.56x |

Aggressive $$\gamma$$ backfires fast. At $$\alpha = 0.70$$, pushing $$\gamma$$ from 5 to 8 loses speed even at batch 1 (2.42x vs 2.45x) because positions 6 through 8 survive with probabilities 11.8%, 8.2%, and 5.8% while still paying $$c = 0.04$$ serial draft latency each. By $$B = 128$$, $$\gamma = 8$$ crashes to **0.76x** while $$\gamma = 5$$ still holds 1.05x. At $$\alpha = 0.50$$, $$\gamma = 8$$ turns into a slowdown before $$B = 64$$ ($$B^* = 55.0$$).

By $$B = 256$$, every row is a net slowdown (0.25x to 0.89x). Moving to B200 SXM NVFP4 ($$M_{\text{ridge}} = 316.4$$) nudges $$B^*$$ for $$\alpha = 0.70, \gamma = 5$$ only from 134.9 to **144.6**. Static lookahead flags fail whenever traffic swings from interactive concurrency to peak batch load.

## From standalone draft models to feature heads and native MTP

Early deployments paired two separate models: Chen et al. drafted for Chinchilla 70B with a 4B model (2x to 2.5x speedup),[^3] and open-source teams paired Llama-8B with Llama-70B. Serving teams abandoned standalone drafts fast. An 8B BF16 drafter eats 16 GB of weight HBM plus a 32-layer KV cache that steals concurrency from the target, pushes $$c$$ above 0.05 to 0.10, turns TP=8 draft steps into AllReduce-bound latency traps, and drifts out of distribution every time the target receives a new RLHF checkpoint.

The field replaced standalone draft models along four tracks.

**Zero-weight lookup and Jacobi drafting.** Apoorv Saxena's **Prompt Lookup Decoding** drafts via n-gram suffix matching against the prompt and recent context.[^5] Zero extra VRAM, near-zero draft latency ($$c \approx 0$$), and 2x to 4x speedups on RAG, summarization, and code diffs, collapsing to 1.0x on fresh prose or math. **Lookahead Decoding** (Fu et al., ICML 2024) avoids prompt-copying assumptions by running Jacobi-iteration parallel n-gram generation and verification inside the target's spare FLOPs with zero extra weights.[^6]

**Tree attention and independent heads: SpecInfer and Medusa.** Linear chains discard strong runner-up guesses. **SpecInfer** (Miao et al., ASPLOS 2024) generalized chains into **token trees** verified in one forward pass via **Tree Attention** without recomputing shared prefixes.[^7] **Medusa** (Cai et al., ICML 2024) dropped the external drafter by attaching $$K$$ MLP heads directly to the target's last hidden state (Medusa-1 freezes the backbone; Medusa-2 fine-tunes jointly).[^8]

Medusa carries one structural flaw: **its heads are conditionally independent**. Head 2 predicts position $$t+2$$ without knowing which token head 1 picked at $$t+1$$. After `"The capital of"`, head 1 splits mass across `"France"` and `"Japan"`, while head 2 blindly predicts continuations unconditioned on either branch. To compensate, Medusa verifies wide Cartesian-product trees and relaxes exact rejection sampling to heuristic "typical acceptance" at nonzero temperature.

**Feature-level autoregression: EAGLE, EAGLE-2, and EAGLE-3.** Yuhui Li et al. fixed conditional blindness without bringing back a full draft model. **EAGLE** (ICML 2024) concatenates the target's top-layer feature vector with the shifted embedding of the sampled token and runs a **single transformer decoder layer** autoregressively, sharing the target's frozen LM head.[^9] On a 70B target, that adds roughly **0.3B to 0.4B parameters** (~300 to 350 MB, under 1% VRAM) and a **1-layer KV cache** instead of 80 layers, while keeping exact lossless rejection sampling.

- **EAGLE-2** (EMNLP 2024) replaces static trees with **dynamic draft trees** pruned on the fly from draft confidence scores.[^10]
- **EAGLE-3** (NeurIPS 2025) eliminates EAGLE's data-scaling plateau by dropping strict top-layer feature regression, fusing features across low, middle, and high target layers, predicting tokens directly, and unrolling multi-step draft rollouts during training ("training-time test").[^11] It reports up to 6.5x on single-stream benchmarks; LMSYS SGLang deployments on H100 report 2x to 3x on interactive workloads, holding 1.81x at batch 2 and 1.38x at batch 64.[^12]

**Native Multi-Token Prediction (MTP) in DeepSeek-V3.** Post-hoc draft heads still require retraining whenever the base model updates. **DeepSeek-V3** (`arXiv:2412.19437`) bakes drafting straight into pretraining via sequential MTP modules that share the core model's embedding table and output LM head, adding only a linear projection matrix $$M_k$$ and one transformer block per depth.[^13] In the open 671B (37B active) release (`num_nextn_predict_layers = 1`), the MTP module adds ~14B total (~11.5B unique) parameters, under 2% extra VRAM, with zero distribution drift. DeepSeek reports **85% to 90% second-token acceptance** across diverse domains and **~1.8x generation TPS** out of the box.[^13]

| Drafter architecture | Extra weight VRAM | Extra KV cache | Topology | Exactness | Best workload |
| --- | --- | --- | --- | --- | --- |
| **Standalone draft** (4B/8B on 70B) | 6% to 23% | Full 24 to 32+ layers | Chain or tree | Exact | Legacy setups without custom heads |
| **Prompt Lookup (N-gram)** | 0% | None | Linear chain | Exact | RAG, summarization, code diffs |
| **Medusa** (independent heads) | ~1% to 3% | None | Wide static tree | Heuristic or tree RS | Simple fixed-shape latency boosts |
| **EAGLE / EAGLE-2 / EAGLE-3** | ~0.5% to 2% | 1 transformer layer | Dynamic pruned tree | Exact | General interactive serving, top speedups |
| **Native MTP** (DeepSeek-V3) | ~1.7% to 2% | 1 layer per depth | Sequential chain or tree | Exact | Frontier models trained natively with MTP |

Standalone draft models are dead for frontier serving. Use sub-2% single-layer feature heads (EAGLE-3) when retrofitting existing weights, and native MTP when pretraining new models.

## Serving-engine reality: tree masks, CUDA graphs, and KV-cache rollback

Paper math ends at $$p'(x)$$. Production serving engines like **vLLM V1**[^14] and **SGLang**[^12] spend their engineering budget on four systems boundaries: tree-attention packing, CUDA graphs, PagedAttention rollback, and heterogeneous batching.

```mermaid
flowchart LR
    P["Draft Proposer (EAGLE / MTP / N-gram)"] -->|"Propose K draft tokens"| PACK["Tree or Chain Pack (depth RoPE + bit-packed mask)"]
    PACK -->|"Single HBM weight sweep"| VERIFY["Target Model Forward (writes optimistic KV slots)"]
    VERIFY -->|"Target logits p(x)"| RS["GPU RejectionSampler (accept prefix + bonus or residual)"]
    RS -->|"num_accepted, num_rejected"| REWIND["Scheduler KV Rewind (num_computed_tokens -= num_rejected)"]
    REWIND -->|"Reclaim orphan blocks, gather accepted states"| P
```

### 1. Tree attention packing and depth-indexed RoPE

To verify a $$K$$-node candidate tree in one forward pass without duplicating prefix KV reads, engines flatten all $$K$$ nodes into one contiguous query slice and patch two tensors:

- **Depth-indexed RoPE:** Two siblings at depth 1 sit at adjacent buffer indices yet share the exact same logical position `prefix_len + 1`. Passing monotonic indices corrupts rotary phase across the entire second subtree; each node requires `position_ids[i] = prefix_len + depth[i]`.
- **Topological ancestor mask:** Every node attends to all `prefix_len` cached prefix slots plus exclusively its own ancestors in the $$K \times K$$ suffix. Siblings never attend to each other.

```python
import numpy as np

# 1. Candidate tree rooted at the last accepted token (node 0, depth 0).
#    parent[i] gives the index of node i's parent (-1 for root).
#    Branches: 0 -> 1 -> 3 -> 5, 0 -> 1 -> 4, and 0 -> 2 -> 6.
parent = [-1, 0, 0, 1, 1, 3, 2]
K = len(parent)
prefix_len = 1024

# 2. Compute per-node depth for RoPE position_ids. Siblings share the same
#    RoPE position even though they occupy distinct contiguous query slots.
depth = np.zeros(K, dtype=np.int32)
for i in range(1, K):
    depth[i] = depth[parent[i]] + 1
position_ids = prefix_len + depth          # [1024, 1025, 1025, 1026, 1026, 1027, 1026]

# 3. Build the K x K topological ancestor mask: node i attends to node j
#    iff j is an ancestor of i (including itself). Every node also attends
#    unconditionally to all prefix_len cached KV slots before the tree.
tree_mask = np.eye(K, dtype=bool)
for i in range(1, K):
    tree_mask[i] |= tree_mask[parent[i]]

# Siblings (1, 2) and (3, 4) are isolated; leaf 5 sees only chain [0, 1, 3, 5].
assert not tree_mask[1, 2] and not tree_mask[3, 4]
assert np.where(tree_mask[5])[0].tolist() == [0, 1, 3, 5]
```

Here is the kernel tax papers gloss over. Standard FlashAttention skips upper-triangular tiles for free because causal masks are strictly lower-triangular. Sparse tree masks break that fast path, forcing verification through bit-packed custom-mask kernels like FlashInfer's custom-mask paged attention or Triton tree-attention kernels in SGLang.[^12] Keep $$K \le 64$$ and custom-mask cost stays small next to linear projections; inflate the tree to hundreds of nodes and mask overhead eats your FLOP headroom.

### 2. CUDA graph fragility and fixed-envelope trees

At batch 1 on a B200 SXM (4.92 ms per 70B NVFP4 step), eager Python kernel launches wreck inter-token latency. Production engines capture the decode graph in **CUDA Graphs**, which freeze tensor shapes, grid dimensions, and device pointers. Variable-size dynamic trees shatter static capture.

SGLang solves this with a **fixed-envelope masked tree**.[^12] Server flags (`--speculative-num-steps`, `--speculative-eagle-topk`, `--speculative-num-draft-tokens`) lock buffer geometry at startup so CUDA graphs capture once. At runtime, a fused GPU kernel (`build_tree_kernel_efficient` in `sgl-kernel`) writes the dynamic tree and custom mask bits directly into preallocated buffers without shape mutations or CPU-GPU sync. vLLM V1 pairs modular proposers (`EagleProposer`, `NgramProposer`, `MtpProposer` in `vllm/v1/spec_decode/`) with piecewise CUDA graphs and uniform padded verification batches.[^14] Either way, any speculative path that triggers a host sync between draft steps or falls out of CUDA graph capture burns away much of the memory-wall win.

### 3. vLLM V1 scheduler bookkeeping and KV-cache rollback

In `vllm/v1/core/sched/scheduler.py`, vLLM V1 tracks speculation through optimistic token counters (`request.num_computed_tokens` and `request.spec_token_ids`).[^14] Before target execution, the scheduler packs pending drafts into `scheduled_spec_decode_tokens`, allocates paged KV slots for all $$\gamma + 1$$ positions, and advances `num_computed_tokens` optimistically. The target forward pass writes speculative K/V entries directly into those physical slots. Next, `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` evaluates logits on GPU and returns `num_accepted`, triggering rollback in the scheduler:

```python
# Rollback logic from vLLM V1 scheduler (vllm/v1/core/sched/scheduler.py).
# 1. Count how many scheduled speculative tokens failed target verification.
num_rejected = len(scheduled_spec_token_ids) - num_accepted

# 2. Rewind optimistic token progress and output placeholders so the next step
#    overwrites or reclaims the stale KV slots written for rejected suffixes.
if not output_is_stale:
    if request.num_computed_tokens > 0:
        request.num_computed_tokens -= num_rejected
    if request.num_output_placeholders > 0:
        request.num_output_placeholders -= num_rejected
```

Subtracting an integer looks trivial until three production edge cases fire under load:

- **Block-boundary orphans and prefix-cache poisoning:** If block size is 16 and a sequence at token 14 allocates a new physical page for 5 drafts that all reject, rewinding `num_computed_tokens` leaves an orphan page full of dead K/V vectors that the block manager must reclaim immediately. Never hash or publish a KV block to Automatic Prefix Caching while it contains unverified tokens, or other tenants will silently attend to rejected junk.
- **Ragged acceptance and hidden-state gathers:** Across a 32-request batch, surviving prefixes have ragged lengths (5, 0, 3, ...). The next EAGLE step must gather each request's last accepted hidden state from scattered offsets on GPU and advance per-sequence 1-layer KV lengths without stalling. Upstream on the API server, as we traced in [A Request's Life in vLLM V1]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}), these variable multi-token bursts arrive naturally as multi-token SSE deltas rather than one token per event.
- **Mixed sampling and grammar masks:** One batch mixes greedy (`T = 0`), nucleus (`top_p = 0.9`), and JSON FSM grammar constraints. Every logit processor and grammar mask must reshape $$p(x)$$ **before** rejection comparison, or the sampler can accept schema-violating draft tokens and leak probability mass into forbidden tokens inside $$p'(x)$$.

## Treat speculation as an adaptive hardware controller

Speculative decoding does not break the memory wall; it arbitrages the gap between HBM bandwidth and Tensor Core FLOPs whenever batch size and context length leave that gap open.

Stop treating `--speculative-config` as a static boot flag. On low-concurrency interactive traffic ($$B \le 32$$) or long-context agent sessions ($$L \ge 16\text{K}$$), an EAGLE-3 feature head or native DeepSeek-style MTP module turns dark silicon into a lossless 1.8x to 3.5x speedup at under 2% VRAM overhead. Push short-context concurrency past $$B^*$$ (roughly 90 to 195 requests on Hopper and Blackwell depending on $$\alpha$$ and $$\gamma$$) and that same flag turns into a compute tax. SGLang's EMA-based adaptive controller already tunes draft depth from live acceptance and batch load.[^12] Measure live $$\alpha$$, track $$B(\gamma + 1)$$ against your hardware's KV-adjusted ridge point, throttle $$\gamma$$ down as load climbs toward $$B^*$$, and bypass drafting before your branch predictor costs more cycles than it saves.

---

## References

[^1]: **NVIDIA H100 SXM and Blackwell B200 SXM Architecture Specifications:** Official dense Tensor Core and HBM specifications used in the roofline derivations: H100 SXM (989 TFLOPS dense BF16, 1,979 TFLOPS dense FP8, 80 GB HBM3 at 3.35 TB/s) and HGX B200 SXM (2,250 TFLOPS dense BF16, 4,500 TFLOPS dense FP8, 9,000 TFLOPS dense NVFP4, 180 GB HBM3e at 8.0 TB/s). ([NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/), [NVIDIA Blackwell](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/))

[^2]: **Yaniv Leviathan, Matan Kalman, and Yossi Matias, *"Fast Inference from Transformers via Speculative Decoding,"* ICML 2023 (arXiv:2211.17192):** Introduces speculative decoding with modified rejection sampling, proves exact preservation of the target model's output distribution, and derives the expected tokens per step and wall-clock speedup factor in terms of acceptance rate, lookahead depth, and draft-to-target cost ratio. ([arXiv](https://arxiv.org/abs/2211.17192))

[^3]: **Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper, *"Accelerating Large Language Model Decoding with Speculative Sampling,"* arXiv:2302.01318 (February 2023):** Independently formulates exact lossless speculative sampling via modified rejection sampling and demonstrates 2x to 2.5x decoding speedups on Chinchilla 70B using a 4B draft model. ([arXiv](https://arxiv.org/abs/2302.01318))

[^4]: **Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen, Vashisth Tiwari, Ruihang Lai, Jinyuan Shi, Ian En-Hsu Yen, Avner May, Tianqi Chen, and Beidi Chen, *"MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding,"* ICLR 2025 (arXiv:2408.11049):** Shows that KV-cache memory reads pull moderate-to-long-context decoding back into the memory-bound regime even at large batch sizes (32 to 256), and pairs speculative decoding with a sparse draft KV cache for speedups up to 2.51x on Llama-3.1-8B. ([arXiv](https://arxiv.org/abs/2408.11049))

[^5]: **Apoorv Saxena, *"Prompt Lookup Decoding"* (2023):** Model-free n-gram suffix matching against the input prompt and context for zero-VRAM speculative drafting, widely integrated into Hugging Face Transformers and vLLM for input-grounded tasks such as summarization, RAG, and code editing. ([GitHub](https://github.com/apoorvumang/prompt-lookup-decoding))

[^6]: **Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang, *"Break the Sequential Dependency of LLM Inference Using Lookahead Decoding,"* ICML 2024 (arXiv:2402.02057):** Exact parallel decoding algorithm using Jacobi iteration to generate and verify candidate n-grams in parallel without an auxiliary draft model or external datastore. ([arXiv](https://arxiv.org/abs/2402.02057))

[^7]: **Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia, *"SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification,"* ASPLOS 2024 (arXiv:2305.09781):** Introduces token trees and tree-based parallel attention verification so a target LLM verifies multiple candidate continuation branches in a single forward pass. ([arXiv](https://arxiv.org/abs/2305.09781))

[^8]: **Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao, *"Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads,"* ICML 2024 (arXiv:2401.10774):** Eliminates standalone draft models by attaching multiple independent decoding heads onto the target backbone's final hidden state, combined with static tree attention and typical acceptance sampling. ([arXiv](https://arxiv.org/abs/2401.10774))

[^9]: **Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, *"EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty,"* ICML 2024 (arXiv:2401.15077):** Performs lightweight autoregression at the feature level using a single transformer decoder layer conditioned on target top-layer features and shifted token embeddings while preserving exact lossless sampling. ([arXiv](https://arxiv.org/abs/2401.15077))

[^10]: **Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, *"EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees,"* EMNLP 2024 (arXiv:2406.16858):** Uses draft model confidence scores to approximate token acceptance rates and construct context-aware dynamic draft trees on the fly. ([arXiv](https://arxiv.org/abs/2406.16858))

[^11]: **Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, *"EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test,"* NeurIPS 2025 (arXiv:2503.01840):** Replaces strict top-layer feature regression with multi-layer feature fusion and direct token prediction via training-time test unrolling, removing the draft data scaling bottleneck and reporting speedups up to 6.5x on single-stream benchmarks. ([arXiv](https://arxiv.org/abs/2503.01840))

[^12]: **SGLang and LMSYS SpecForge Ecosystem:** Production EAGLE-3 serving integration in SGLang featuring fixed-envelope GPU tree construction (`build_tree_kernel_efficient` in `sgl-kernel`), FlashInfer and Triton custom-mask tree attention compatible with CUDA Graphs, EMA-based adaptive speculative decoding, and production H100 benchmarks (1.81x at batch 2 and 1.38x at batch 64). ([SGLang GitHub](https://github.com/sgl-project/sglang))

[^13]: **DeepSeek-AI, *"DeepSeek-V3 Technical Report,"* arXiv:2412.19437 (December 2024) and Hugging Face model checkpoint:** Introduces sequential Multi-Token Prediction (MTP) modules sharing the core model's embedding and output heads (~14B total / ~11.5B unique parameters for depth 1 on top of the 671B core model, `num_nextn_predict_layers = 1`), achieving 85% to 90% second-token acceptance rates across diverse topics and ~1.8x generation TPS speedup when repurposed for speculative decoding. ([arXiv](https://arxiv.org/abs/2412.19437), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3))

[^14]: **vLLM V1 Speculative Decoding Architecture:** Unified V1 speculative decoding stack spanning modular proposers (`vllm/v1/spec_decode/eagle.py` and N-gram/MTP proposers), GPU rejection sampling (`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`), and scheduler optimistic token tracking and KV rewind (`vllm/v1/core/sched/scheduler.py`). ([vLLM GitHub](https://github.com/vllm-project/vllm))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
