---
title: "The vLLM V1 Scheduler: Token Budgets, Chunked Prefill, and Preemption"
date: 2026-12-28 16:00:00 -0800
categories: [Systems, Inference]
tags: [inference, llm-serving, vllm, sglang, scheduler, chunked-prefill, preemption]
mermaid: true
math: true
---

{% include katex.html %}

*Part 3 of a ten-part series on serving engines from the inside. Pinned to vLLM 0.32.0 ([`5df63a7`](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be)) and SGLang 0.5.22 ([`baa9bef`](https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d)). [Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}) mapped the five layers and [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}) followed a streamed request through the API frontend. This part dissects Layer 2: the iteration-level scheduler.*

Picture a Llama-3.1-8B deployment on a single H100 SXM5. Forty clients are streaming at roughly 10 ms per token. GPU memory sits at 60%, nothing is timing out, and the median latency graph is flat. Then four 2,048-token prompts land in the same 50 ms window, and every active stream freezes for a quarter of a second. Under heavy load, that freeze stretches past a full second. No CUDA kernel crashed, the API server wasn't saturated, and nothing ran out of memory. A prefill-first scheduler simply halted every decoding sequence so it could push a monolithic prompt batch through the Tensor Cores.

Those pauses are generation stalls. Preventing them without gutting prompt throughput or thrashing KV memory is Layer 2's job. On every forward pass, the scheduler answers three coupled questions: which tokens enter the batch, which running request gets evicted when KV blocks run dry, and how far ahead of the GPU the CPU schedules before waiting for sampled token IDs to come back.

## One token budget, no prefill mode

Continuous batching started with Orca's iteration-level scheduling: re-evaluate the batch after every forward pass instead of waiting for the longest sequence in a static batch to finish.[^1] That solved request-level head-of-line blocking, yet left phase-level blocking intact. Prefill and decode ask opposite things of the GPU, as [Prefill and Decode Want Different Computers]({% post_url 2026-08-16-prefill-and-decode-want-different-computers %}) laid out. Prefill multiplies tall activation matrices against model weights and saturates Tensor Cores. Decode feeds one token per sequence, stalls on HBM weight reads, and leaves most of the compute array idle.

Any engine that separates prefill and decode steps has to pick which phase runs next. You can read the cleanest version of that choice in `nano-vllm`'s `nanovllm/engine/scheduler.py`.[^2] On every call to `schedule()`, it drains `waiting` first, admitting whole prompts until `max_num_batched_tokens` or `BlockManager.can_allocate` stops it. If even one prompt enters, `schedule()` returns `(scheduled_seqs, True)` immediately. The `running` deque is untouched on that step. Active streams pause until `waiting` empties or hits a KV wall, punching multi-hundred-millisecond holes through inter-token latency (ITL). Flip the priority to decode-first and you merely invert the failure: waiting prompts queue behind active decodes, wrecking time to first token (TTFT).

Sarathi-Serve broke that binary choice with chunked prefills and stall-free batching.[^3] The physics sits on the hardware roofline. Take Llama-3.1-8B in BF16 on one H100 SXM5: 32 layers, hidden size $$d = 4096$$, 32 query heads, 8 KV heads (GQA-4, $$d_h = 128$$), and SwiGLU intermediate width $$14{,}336$$. That gives $$6.979 \times 10^9$$ non-embedding parameters, meaning $$13.958\text{ GB}$$ of BF16 weights read from HBM on every step and $$13.958\text{ GFLOPs}$$ of linear work per token. An H100 SXM5 peaks at 989 TFLOPS dense BF16 and 3.35 TB/s HBM3.[^4] At achieved rates of 60% MFU ($$593.4\text{ TFLOPS}$$) and 75% HBM bandwidth ($$2.5125\text{ TB/s}$$), loading weights sets a $$5.56\text{ ms}$$ floor per step, putting the linear ridge point at:

$$N_{\text{ridge}} = \frac{13.958\text{ GB} / 2.5125\text{ TB/s}}{13.958\text{ GFLOPs} / 593.4\text{ TFLOPS}} \approx 236\text{ tokens}$$

At datasheet peaks, that ridge is 295 tokens. Either way, 48 active decodes use only a fifth of the Tensor Cores during linear projections. Slice an incoming prompt into chunks and pack them into the same step as those decodes, and the first ~190 prompt tokens ride inside the weight-loading shadow.

vLLM V1 went further and erased the phase distinction from the scheduler's data model.[^5] In V0, chunked prefill was layered onto separate prefill and decode structures with brittle feature combinations. In V1 (`vllm/v1/core/sched/scheduler.py`), there is no `is_prefill` branch at the top of `schedule()`.[^6] Every request is two counters: `num_computed_tokens` (tokens with KV state already on GPU) and `num_tokens_with_spec` (prompt tokens, generated outputs, and any speculative drafts). Every step gets one scalar budget:

$$\text{token\_budget} = \text{max\_num\_batched\_tokens}$$

A decoding sequence has `num_tokens_with_spec - num_computed_tokens == 1` (or $$1 + k$$ with speculative decoding). A fresh 2,048-token prompt has `2048`. A partial prefill that finished 512 tokens has `1536` left. One loop drives `num_computed_tokens` toward `num_tokens_with_spec` until `token_budget` reaches zero, `max_num_seqs` fills, or Layer 3 refuses a block allocation.

I prefer this unification over phase-based schedulers. Deleting the prefill-vs-decode split removed an entire class of V0 bugs where prefix caching, speculative decoding, and chunked prefill broke each other. The price is that one knob, `--max-num-batched-tokens`, now governs ITL tail latency, TTFT queuing delay, Tensor Core utilization, cross-chunk attention reads, and peak KV occupancy all at once.

## Inside `Scheduler.schedule()`

vLLM V1's `SchedulerConfig` sets class-level testing defaults of `DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048` and `DEFAULT_MAX_NUM_SEQS = 128`, though `EngineArgs` overrides them for production serving based on hardware and context length.[^7] Regardless of the number, every iteration inside `Scheduler.schedule()` follows the same strict two-phase order: existing `running` requests claim `token_budget` first, and `waiting` requests fill whatever budget remains.[^6]

```python
# Condensed from vllm/v1/core/sched/scheduler.py @ 5df63a7.
# Omits encoder-decoder, LoRA, structured-output, and KV-connector hooks.
def schedule(self) -> SchedulerOutput:
    scheduled_new_reqs: list[Request] = []
    scheduled_resumed_reqs: list[Request] = []
    scheduled_running_reqs: list[Request] = []
    preempted_reqs: list[Request] = []
    num_scheduled_tokens: dict[str, int] = {}

    token_budget = self.max_num_scheduled_tokens  # initialized from max_num_batched_tokens

    # 1. Phase 1: Running requests claim budget first (FCFS or priority order).
    #    This covers both active decodes (1 token) and in-progress partial prefills.
    req_index = 0
    while req_index < len(self.running) and token_budget > 0:
        request = self.running[req_index]
        num_new_tokens = (
            request.num_tokens_with_spec
            + request.num_output_placeholders
            - request.num_computed_tokens
        )
        # 2. Clamp long partial prefills so one 64K prompt cannot monopolize every
        #    step while short prompts starve in waiting. Skipped if this request is
        #    the only work available so idle GPUs are not throttled.
        if (
            0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens
        ):
            num_new_tokens = self.scheduler_config.long_prefill_token_threshold
        num_new_tokens = min(num_new_tokens, token_budget)

        # 3. Ask L3 (KVCacheManager) for physical blocks. If the free list is empty,
        #    evict the lowest-priority or newest running victim and retry.
        while True:
            new_blocks = self.kv_cache_manager.allocate_slots(
                request, num_new_tokens
            )
            if new_blocks is not None:
                break
            victim = self._select_preemption_victim()
            self._preempt_request(victim)
            preempted_reqs.append(victim)
            if victim == request:
                break  # Even alone, this request cannot fit right now.
        if new_blocks is None:
            break

        scheduled_running_reqs.append(request)
        num_scheduled_tokens[request.request_id] = num_new_tokens
        token_budget -= num_new_tokens
        req_index += 1

    # 4. Phase 2: Admit waiting requests ONLY if no preemption fired in Phase 1.
    #    Admitting fresh prompts into a step that just evicted a running sequence
    #    causes immediate KV-pool thrashing.
    if not preempted_reqs:
        while self.waiting and token_budget > 0:
            if len(self.running) == self.max_num_seqs:
                break
            request = self.waiting.peek_request()

            # 5. Query L3 prefix cache BEFORE charging token_budget. Cached prompt
            #    blocks count toward num_computed_tokens without burning FLOPs.
            new_computed_blocks, num_new_local_computed = (
                self.kv_cache_manager.get_computed_blocks(request)
            )
            num_computed = request.num_computed_tokens + num_new_local_computed
            num_new_tokens = min(request.num_tokens - num_computed, token_budget)
            if num_new_tokens == 0:
                # Recompute the last prompt token so the runner produces logits for output #1.
                num_computed -= 1
                num_new_tokens = 1

            new_blocks = self.kv_cache_manager.allocate_slots(
                request, num_new_tokens, new_computed_blocks=new_computed_blocks
            )
            if new_blocks is None:
                break  # Stop at head-of-line: do not skip past an unallocatable prompt.

            self.waiting.pop_request()
            self.running.append(request)
            request.num_computed_tokens = num_computed
            num_scheduled_tokens[request.request_id] = num_new_tokens
            token_budget -= num_new_tokens
            (scheduled_resumed_reqs if request.status == RequestStatus.PREEMPTED
             else scheduled_new_reqs).append(request)

    return self._build_scheduler_output(
        scheduled_new_reqs, scheduled_resumed_reqs, scheduled_running_reqs,
        preempted_reqs, num_scheduled_tokens,
    )
```

Five details in that loop carry most of the scheduler's invariants.

First, step 4 (`if not preempted_reqs:`): when Phase 1 runs out of memory, `_preempt_request` frees the victim's blocks, sets `victim.num_computed_tokens = 0`, marks it `RequestStatus.PREEMPTED`, and prepends it to `waiting`. Because `preempted_reqs` is non-empty, Phase 2 is skipped completely on that step. Admitting fresh prompts into a step that just evicted a running sequence causes immediate KV thrashing. Skipping Phase 2 lets surviving requests finish and drain KV pressure first.

Second, step 5 on a 100% prefix-cache hit (`num_computed == request.num_tokens`): vLLM steps `num_computed` back by one and forces `num_new_tokens = 1`. KV caches store keys and values, not logits, so the model runner must re-evaluate the last prompt token to sample output token 1.

Third, queue structure in `vllm/v1/core/sched/request_queue.py`.[^8] Under default `FCFS`, `self.waiting` is an `FCFSRequestQueue` (`collections.deque`). Preemption pops the youngest running sequence (`self.running.pop()`) and calls `prepend_request` (`appendleft`), placing it ahead of fresh arrivals so partially finished work drains instead of starving. Under `PRIORITY`, `self.waiting` is a `PriorityRequestQueue` (`heapq` keyed on `(priority, arrival_time)`). Preemption evicts the lowest-priority running sequence (breaking ties by latest arrival), and re-insertion follows the heap key rather than jumping to the front. Watch out for `PRIORITY` under sustained load: without aging, low-priority requests can be preempted indefinitely whenever high-priority traffic keeps KV memory full.

Fourth, step 2 (`long_prefill_token_threshold`, paired with `max_num_partial_prefills` and `max_long_partial_prefills`).[^6][^7] Running-first scheduling has a fairness trap without them. Suppose `max_num_batched_tokens = 2048` and one 64,000-token RAG prompt enters `running`. Because Phase 1 walks `running` before `waiting`, that single prompt eats almost all 2,048 tokens for more than 30 consecutive steps while 128-token interactive prompts pile up in `waiting`. Clamping long prefills and setting `max_num_partial_prefills > max_long_partial_prefills` lets short prompts jump in and clear in one step.

Fifth, `if new_blocks is None: break` in Phase 2. `FCFS` stops at the head of `waiting` when memory cannot fit that request, even if a smaller prompt behind it would fit. Skipping ahead would starve long prompts under steady churn.

Finally, `SchedulerOutput` avoids resending full block tables on every step.[^9] V0 rebuilt and shipped complete block mappings for every running sequence on every iteration. V1 splits the payload into `NewRequestData` (prompt tokens and initial block IDs, sent once at admission) and `CachedRequestData` (only `new_block_ids` allocated when a running sequence crosses a block boundary, plus resumed requests' updated state). That keeps engine-to-worker shared-memory traffic proportional to newly allocated blocks rather than total sequence context, which matters at TP >= 2 where every step crosses `shm_broadcast`.

```mermaid
flowchart TB
    W["Waiting queue: FCFS deque or Priority heap"]
    P1["Phase 1: iterate running, claim decode or chunk tokens"]
    ALLOC1["L3 allocate_slots for running request"]
    PREEMPT["Preempt victim: free KV, num_computed = 0, prepend to Waiting"]
    GUARD["Any preemption this step?"]
    P2["Phase 2: peek Waiting, check L3 prefix cache, claim leftover budget"]
    EXEC["Emit SchedulerOutput to L4 GPU workers"]
    OUT["update_from_output: advance tokens, check EOS and max_tokens"]
    DONE["Finished: free KV blocks, emit final output to L1"]

    W -->|"leftover token_budget and seqs < max_num_seqs"| P2
    P1 --> ALLOC1
    ALLOC1 -->|"blocks granted"| GUARD
    ALLOC1 -->|"OOM: None returned"| PREEMPT
    PREEMPT -->|"retry allocation"| ALLOC1
    PREEMPT -.->|"prepend victim"| W
    GUARD -->|"No preemptions and budget > 0"| P2
    GUARD -->|"Preemption occurred or budget == 0"| EXEC
    P2 -->|"admitted to running"| EXEC
    EXEC --> OUT
    OUT -->|"still generating"| P1
    OUT -->|"EOS or max_tokens"| DONE
```

## The token-budget Pareto curve

Most tuning guides reduce `--max-num-batched-tokens` to one slogan: small budgets protect ITL, large budgets help TTFT and throughput. That hides two mechanics that appear as soon as you model the step roofline: cross-chunk KV re-reads and Little's Law occupancy growth.

Start with KV re-reads. An unchunked prefill of length $$P$$ computes $$Q K^T$$ and $$P V$$ in SRAM tiles and writes K and V to HBM once. Split that prompt into $$k$$ chunks of size $$c$$ across $$k$$ steps, and between steps the GPU streams $$13.96\text{ GB}$$ of Llama-3.1-8B weights (or $$34.23\text{ GB}$$ per GPU on Llama-3.1-70B at TP=4) through an H100's 50 MB L2 cache. Every KV block from chunk 1 is evicted from L2 before chunk 2 starts. Chunk $$j$$ (at offset $$o_j = (j - 1) c$$) must stream all $$o_j$$ prior KV tokens back from HBM. Summing over $$k$$ chunks gives a lower bound on extra HBM KV traffic (assuming L2 shares reads across query tiles within one chunk):

$$V_{\text{reread}} = B_{\text{kv}} \sum_{j=1}^{k} (j - 1) c = B_{\text{kv}} \cdot c \frac{k(k - 1)}{2} \approx \frac{k - 1}{2} P B_{\text{kv}}$$

Split a prompt into 5 chunks and you re-read roughly $$2\times$$ its KV footprint. Worse is the straggler tail-chunk trap. Set `max_num_batched_tokens = 1024` for 1,024-token prompts and assume each prompt clears in one step. It won't. Phase 1 serves `running` first: 45 active decodes claim 45 tokens, leaving 979 tokens for the incoming prompt. The remaining 45 tokens spill into the next step and force FlashAttention to re-read all 979 prior KV tokens from HBM just to finish 4% of the prompt.

To map the Pareto curve without pretending to run a GPU sweep, the Python script below builds an analytical discrete-event simulator of Llama-3.1-8B (BF16) on one H100 SXM5 (60% MFU, 75% HBM3 bandwidth, 0.8 ms step floor, 380,000-token KV pool) serving Poisson arrivals of 1,024-in / 128-out requests across budgets `256, 512, 1024, 2048, 4096` plus a `nano-vllm`-style `prefill_first` baseline.

```python
# Analytical discrete-event model (not a GPU measurement).
# Models Llama-3.1-8B BF16 on 1x H100 SXM5 (60% MFU, 75% HBM3, 0.8 ms step floor).
from collections import deque
from dataclasses import dataclass, field
import math
import random

WEIGHT_BYTES = 6.979e9 * 2.0          # 13.958 GB non-embedding weights per step
LINEAR_FLOPS_PER_TOK = 6.979e9 * 2.0  # 13.958 GFLOPs/token (QKV/O + SwiGLU MLP)
LAYERS, HIDDEN = 32, 4096
KV_BYTES_PER_TOK = 2 * 32 * 8 * 128 * 2  # 128 KB/token (GQA-4, BF16)
EFF_TFLOPS = 0.60 * 989e12            # 593.4 TFLOPS achieved BF16 compute
EFF_HBM_BW = 0.75 * 3.35e12           # 2.5125 TB/s achieved HBM3 bandwidth
STEP_OVERHEAD_S = 0.0008              # 0.8 ms launch, sampling, and IPC floor


@dataclass
class Req:
    req_id: int
    arrival_t: float
    prompt_len: int
    output_len: int
    num_computed: int = 0
    output_emitted: int = 0
    prefill_chunks: int = 0
    first_token_t: float = -1.0
    last_token_t: float = -1.0
    finish_t: float = -1.0
    itls_ms: list = field(default_factory=list)


def step_roofline_s(scheduled: list[tuple[Req, int]]) -> tuple[float, int]:
    total_tokens = sum(n for _, n in scheduled)
    # 1. Linear projections hit the roofline ridge at ~236 tokens.
    t_linear = max(
        WEIGHT_BYTES / EFF_HBM_BW,
        (total_tokens * LINEAR_FLOPS_PER_TOK) / EFF_TFLOPS,
    )
    # 2. Attention: decodes stream full KV; chunked prefills re-read prior chunks'
    #    KV from HBM because the 14 GB weight sweep evicts L2 between steps.
    kv_read_tokens, reread_kv_tokens, attn_flops = 0, 0, 0.0
    for req, n in scheduled:
        o = req.num_computed
        if req.output_emitted > 0:
            kv_read_tokens += o + 1
            attn_flops += 4.0 * LAYERS * HIDDEN * (o + 1)
        else:
            reread_kv_tokens += o
            kv_read_tokens += o + n
            attn_flops += 4.0 * LAYERS * HIDDEN * n * (o + 0.5 * n)
    t_attn = max(
        (kv_read_tokens * KV_BYTES_PER_TOK) / EFF_HBM_BW,
        attn_flops / EFF_TFLOPS,
    )
    return STEP_OVERHEAD_S + t_linear + t_attn, reread_kv_tokens


def simulate(
    workload: list[Req],
    token_budget: int,
    max_num_seqs: int = 256,
    kv_cap_tokens: int = 380_000,
    policy: str = "v1_unified",
) -> dict:
    reqs = [Req(r.req_id, r.arrival_t, r.prompt_len, r.output_len) for r in workload]
    arrivals, waiting, running, finished = deque(reqs), deque(), [], []
    now, total_reread, total_prompt, steps, running_decode_sum = 0.0, 0, 0, 0, 0

    def kv_used() -> int:
        return sum(r.num_computed for r in running)

    while arrivals or waiting or running:
        while arrivals and arrivals[0].arrival_t <= now:
            waiting.append(arrivals.popleft())
        if not running and not waiting:
            now = arrivals[0].arrival_t
            while arrivals and arrivals[0].arrival_t <= now:
                waiting.append(arrivals.popleft())

        scheduled: list[tuple[Req, int]] = []
        budget = token_budget

        if policy == "v1_unified":
            # 3. Phase 1: running requests claim tokens first (decode = 1, prefill = rem).
            preempted, i = False, 0
            while i < len(running) and budget > 0:
                req = running[i]
                want = (1 if req.num_computed >= req.prompt_len
                        else min(req.prompt_len - req.num_computed, budget))
                while kv_used() + want > kv_cap_tokens and len(running) > 1 and i < len(running) - 1:
                    victim = running.pop()
                    victim.num_computed = 0
                    victim.output_emitted = 0
                    waiting.appendleft(victim)
                    preempted = True
                if kv_used() + want > kv_cap_tokens:
                    break
                scheduled.append((req, want))
                budget -= want
                i += 1
            # 4. Phase 2: waiting fills leftover budget unless preemption fired.
            if not preempted:
                while waiting and budget > 0 and len(running) < max_num_seqs:
                    req = waiting[0]
                    want = min(req.prompt_len - req.num_computed, budget)
                    if kv_used() + want > kv_cap_tokens:
                        break
                    waiting.popleft()
                    running.append(req)
                    scheduled.append((req, want))
                    budget -= want
        else:
            # 5. Prefill-first non-chunked baseline (nano-vllm style).
            prefill_toks = 0
            while waiting and len(running) < max_num_seqs:
                req = waiting[0]
                want = req.prompt_len
                if prefill_toks + want > token_budget and scheduled:
                    break
                if kv_used() + want > kv_cap_tokens:
                    break
                waiting.popleft()
                running.append(req)
                scheduled.append((req, want))
                prefill_toks += want
                if prefill_toks >= token_budget:
                    break
            if not scheduled:
                scheduled = [(req, 1) for req in running]

        running_decode_sum += sum(1 for r, _ in scheduled if r.output_emitted > 0)
        dt, reread = step_roofline_s(scheduled)
        now += dt
        steps += 1
        total_reread += reread

        sched_map = {r.req_id: n for r, n in scheduled}
        next_running = []
        for req in running:
            n = sched_map.get(req.req_id, 0)
            if n > 0:
                in_prefill = req.output_emitted == 0
                req.num_computed += n
                if in_prefill:
                    total_prompt += n
                    req.prefill_chunks += 1
                if req.num_computed >= req.prompt_len:
                    req.output_emitted += 1
                    if req.output_emitted == 1:
                        req.first_token_t = now
                        req.last_token_t = now
                    else:
                        req.itls_ms.append((now - req.last_token_t) * 1e3)
                        req.last_token_t = now
            if req.output_emitted >= req.output_len:
                req.finish_t = now
                finished.append(req)
            else:
                next_running.append(req)
        running = next_running

    steady = sorted(finished, key=lambda r: r.req_id)[100:-100]
    ttfts = sorted((r.first_token_t - r.arrival_t) * 1e3 for r in steady)
    itls = sorted(x for r in steady for x in r.itls_ms)
    pct = lambda a, p: a[min(len(a) - 1, max(0, int(math.ceil(p / 100.0 * len(a))) - 1))]
    span = max(r.finish_t for r in finished) - min(r.arrival_t for r in finished)
    return {
        "ttft_p50": pct(ttfts, 50), "ttft_p99": pct(ttfts, 99),
        "itl_p50": pct(itls, 50), "itl_p99": pct(itls, 99),
        "avg_chunks": sum(r.prefill_chunks for r in steady) / len(steady),
        "reread_pct": 100.0 * total_reread / max(1, total_prompt),
        "avg_decodes": running_decode_sum / steps,
        "out_tok_s": sum(r.output_len for r in finished) / span,
    }


def run_sweep(qps: float, n_reqs: int = 600, seed: int = 2026) -> None:
    rng, t, wl = random.Random(seed), 0.0, []
    for i in range(n_reqs):
        t += rng.expovariate(qps)
        wl.append(Req(req_id=i, arrival_t=t, prompt_len=1024, output_len=128))
    for b in (256, 512, 1024, 2048, 4096):
        print("v1_unified", b, simulate(wl, b, policy="v1_unified"))
    print("prefill_first", 4096, simulate(wl, 4096, policy="prefill_first"))
```

Running 600 Poisson requests (measuring the steady-state middle 400, seed 2026) at 24 requests/s (moderate load) and 32 requests/s (near saturation) yields these exact curves. First, 24 requests/s:

| Policy | `token_budget` | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | Avg chunks | KV re-read | Avg decodes | Output tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_unified` | 256 | 105.7 ms | 346.8 ms | 8.25 ms | 8.51 ms | 5.34 | 223.2% | 23.3 | 2,901 |
| `v1_unified` | 512 | 72.9 ms | 224.6 ms | 14.64 ms | 15.82 ms | 3.07 | 117.5% | 34.8 | 2,898 |
| `v1_unified` | 1,024 | 66.2 ms | 168.9 ms | 9.97 ms | 28.95 ms | 2.00 | 80.0% | 44.8 | 2,891 |
| `v1_unified` | 2,048 | 55.7 ms | 163.7 ms | 10.23 ms | 53.47 ms | 1.22 | 20.3% | 49.4 | 2,888 |
| `v1_unified` | 4,096 | 55.2 ms | 167.0 ms | 10.31 ms | 101.06 ms | 1.01 | 1.6% | 50.2 | 2,887 |
| `prefill_first` | 4,096 | 44.2 ms | 144.5 ms | 11.41 ms | 236.53 ms | 1.00 | 0.0% | 47.3 | 2,875 |

Now push the same engine into heavy load at 32 requests/s:

| Policy | `token_budget` | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | Avg chunks | KV re-read | Avg decodes | Output tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_unified` | 256 | 1,971.9 ms | 2,828.0 ms | 8.46 ms | 8.49 ms | 5.50 | 222.8% | 26.7 | 3,224 |
| `v1_unified` | 512 | 1,305.6 ms | 1,870.6 ms | 16.10 ms | 16.13 ms | 3.25 | 112.0% | 50.1 | 3,377 |
| `v1_unified` | 1,024 | 802.8 ms | 1,241.0 ms | 31.38 ms | 31.47 ms | 2.12 | 59.2% | 87.5 | 3,458 |
| `v1_unified` | 2,048 | 290.5 ms | 622.1 ms | 61.61 ms | 62.09 ms | 1.51 | 26.9% | 130.0 | 3,508 |
| `v1_unified` | 4,096 | 208.4 ms | 466.9 ms | 45.41 ms | 111.75 ms | 1.16 | 7.0% | 141.4 | 3,518 |
| `prefill_first` | 4,096 | 411.1 ms | 872.9 ms | 21.37 ms | 1,110.33 ms | 1.00 | 0.0% | 103.0 | 3,440 |

Four behaviors jump out of those numbers, and every one of them trips up production tuning.

**Median ITL lies.** At 24 requests/s, `ITL p50` at `budget = 512` (14.64 ms) looks *slower* than at `1024` (9.97 ms) or `2048` (10.23 ms). Splitting 1,024-token prompts into 3.07 chunks spreads prefill compute across more than half of all steps, making the median step compute-bound. At `2048`, prompts clear in 1.22 chunks, so most steps are 10 ms decode passes while prefill steps stall every stream for 53.5 ms. Don't tune chunk budgets off p50 ITL: raising the budget from 512 to 2,048 cut p50 by 30% while multiplying p99 by 3.4×.

**The straggler cliff sits at `token_budget == prompt_len`.** At 24 requests/s and `budget = 1024`, prompts average 2.00 chunks and re-read 80.0% of their KV cache because 44.8 active decodes claim budget first. Raising the budget to 2,048 drops chunk count to 1.22 and cuts re-reads 4× to 20.3%. When prompts cluster near length $$P$$, budget for $$P$$ plus steady-state decode concurrency.

**Small budgets bleed throughput under saturation.** At 32 requests/s, `budget = 256` holds `ITL p99` to 8.49 ms, yet loses 9.1% throughput against `4096` (3,224 vs. 3,518 tok/s) and climbs 9.5× in `TTFT p50` (1,971.9 ms vs. 208.4 ms) from 4× more step-floor overhead and 222.8% KV re-reads. Compare `v1_unified` at 4,096 against `prefill_first` at 4,096: `prefill_first` pushes `ITL p99` past a full second (1,110.33 ms) while losing both TTFT (411.1 ms) and throughput (3,440 tok/s) because decode-only iterations sit below the 236-token ridge point.

**Little's Law couples `token_budget` to KV pressure.** At 32 requests/s, `Avg decodes` climbs from 26.7 (`budget = 256`) to 141.4 (`budget = 4096`). Slower ITL extends decode residency, and by Little's Law ($$N = \lambda W$$), 5.3× longer residency pins 5.3× more live KV blocks in HBM at the exact same arrival rate. On a memory-tight GPU, raising `max_num_batched_tokens` to cure TTFT can push the engine straight into preemption.

## Preemption: why V1 killed PCIe swap, and where recompute loses

When KV blocks run out, vLLM V0 supported two modes: `SWAP` (DMA evicted blocks over PCIe to pinned host RAM via `--swap-space`, then DMA them back on resume) and `RECOMPUTE` (free the blocks, reset `num_computed_tokens` to zero, and re-prefill prompt plus generated tokens later).[^10] vLLM V1 dropped CPU swap preemption and kept only recomputation; `--swap-space` is dead code on the V1 path.[^5][^9]

The common explanation is that modern GPUs prefill faster than PCIe moves KV blocks. That slogan does not survive the arithmetic on GQA models.

Swap preemption crosses PCIe twice per victim: device-to-host on eviction, host-to-device on restore. For sequence length $$S$$ across tensor-parallel degree $$\text{TP}$$ (each GPU owns its own PCIe link), contiguous transfer takes:

$$t_{\text{swap}} = \frac{2 \cdot S \cdot B_{\text{kv}}}{\text{TP} \cdot \text{BW}_{\text{PCIe}}}$$

Standalone recomputation from scratch (0% prefix hit) pays linear GEMM FLOPs plus quadratic causal attention across $$L$$ layers of width $$d$$:

$$t_{\text{recomp}} = \frac{S \cdot F_{\text{lin}} + 2 L d S^2}{\text{TP} \cdot F_{\text{GPU}}}$$

Plug in H100 SXM5 numbers (60% MFU gives $$593.4\text{ TFLOPS}$$ BF16 and $$1{,}187.4\text{ TFLOPS}$$ FP8 per GPU; realistic pinned unidirectional DMA delivers ~25 GB/s on PCIe Gen4 x16 and ~50 GB/s on PCIe Gen5 x16, out of 31.5 GB/s and 63.0 GB/s raw payloads).[^4] Here is the breakeven across Llama-2-7B (MHA, 512 KB/token, TP=1), Llama-3.1-8B (GQA-4, 128 KB/token, TP=1), and Llama-3.1-70B (GQA-8, 320 KB/token total or 80 KB/token/GPU, TP=4):

| Model (TP) | Seq len $$S$$ | KV size | PCIe Gen4 RT | PCIe Gen5 RT | Recomp BF16 (0% hit) | Recomp BF16 (75% hit) | Recomp FP8 (0% hit) | Piggybacked BF16 (0% hit) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-2-7B MHA (1) | 4,096 | 2,148 MB | 171.8 ms | 85.9 ms | 96.8 ms | 25.6 ms | 48.4 ms | 16.2 ms |
| Llama-3.1-8B GQA (1) | 1,024 | 134 MB | 10.7 ms | 5.4 ms | 24.6 ms | 6.2 ms | 12.3 ms | 0.6 ms |
| Llama-3.1-8B GQA (1) | 4,096 | 537 MB | 43.0 ms | 21.5 ms | 103.8 ms | 27.3 ms | 51.9 ms | 9.6 ms |
| Llama-3.1-8B GQA (1) | 16,384 | 2,148 MB | 171.8 ms | 85.9 ms | 504.0 ms | 148.2 ms | 251.9 ms | 153.2 ms |
| Llama-3.1-8B GQA (1) | 32,768 | 4,295 MB | 343.6 ms | 171.8 ms | 1,245.2 ms | 400.2 ms | 622.3 ms | 613.8 ms |
| Llama-3.1-70B GQA (4) | 4,096 | 1,342 MB | 26.8 ms | 13.4 ms | 245.5 ms | 63.1 ms | 122.7 ms | 10.6 ms |
| Llama-3.1-70B GQA (4) | 16,384 | 5,369 MB | 107.4 ms | 53.7 ms | 1,093.2 ms | 301.1 ms | 546.3 ms | 169.9 ms |

On 2023-era MHA models like Llama-2-7B over PCIe Gen4, the textbook slogan held: swapping 4,096 tokens cost 171.8 ms against 96.8 ms of BF16 recompute. GQA flipped that ratio by shrinking KV size 4× to 8× without reducing GEMM FLOPs. On Llama-3.1-8B at $$S = 4096$$, standalone BF16 recompute takes 103.8 ms against 21.5 ms of contiguous PCIe Gen5 DMA. On Llama-3.1-70B at TP=4, standalone recompute is 18× slower (245.5 ms vs. 13.4 ms).

Yet vLLM V1 still made the right call. Four systems realities explain why:

1. **Piggybacked recompute beats PCIe up to ~8K tokens.** Under chunked prefill, recompute tokens ride inside the 236-token compute shadow of active decode weight reads (the final column models 200-token chunks below the ridge point, paying only attention FLOPs and cross-chunk HBM KV reads). At $$S = 4096$$, marginal recompute costs 9.6 ms on 8B and 10.6 ms on 70B TP=4, faster than idealized PCIe Gen5 round-trips on both.
2. **Freeing blocks in V1 preserves prefix hashes.** Calling `kv_cache_manager.free(victim)` decrements ref counts and pushes blocks onto `BlockPool`'s LRU free list without erasing them. Shared system prompts stay pinned by other running requests, and unshared prompt blocks often survive until one sequence finishes and the prepended victim resumes. A 75% prefix hit cuts standalone BF16 recompute nearly 4× (103.8 ms to 27.3 ms on 8B).
3. **Paged KV swap is never contiguous bulk DMA.** A 16-token block on Llama-3.1-70B (TP=4, 80 layers) is **16 KB per layer per GPU** (64 KB on 8B). Moving scattered paged blocks requires thousands of tiny non-contiguous transfers (or GPU gather/scatter staging kernels), dropping achieved PCIe throughput far below 50 GB/s and adding cross-rank sync stalls.
4. **Swap adds state complexity without preventing overload.** A dual-tier GPU/CPU block allocator, swap maps in `SchedulerOutput`, and swap-aware prefix caching doubled V0's scheduler surface area, yet still fell back to recompute once host swap space filled.

Recompute still loses in two clear regimes. First, **long uncached reasoning traces ($$S \ge 16{,}384$$)**: quadratic $$2 L d S^2$$ attention overtakes everything, pushing marginal attention to 613.8 ms at $$S = 32{,}768$$ on 8B against 171.8 ms of contiguous Gen5 transfer, with almost zero prefix sharing on generated chain-of-thought tokens. V1 addresses that with asynchronous L3 KV offloading (`KVConnector`), not synchronous L2 swap. Second, **disaggregated decode nodes**: as [Two Schedulers, One SLO]({% post_url 2026-08-20-two-schedulers-one-slo %}) traced from llm-d field tests, recomputing prompt plus generated tokens on a decode-provisioned replica triggers cascading lockups. Recompute assumes the preempting replica can prefill cheaply.

## Async scheduling: `step_with_batch_queue` and placeholder tokens

Even a lean Python scheduler spends a fraction of a millisecond walking queues, allocating blocks, and writing `SchedulerOutput` into the shared-memory ring buffer from [Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}). On 6 ms decode steps, 1 ms of host work wastes 14% of the GPU. In synchronous `EngineCore.step()`, the CPU cannot schedule step $$t+1$$ until step $$t$$ finishes sampling and copies token IDs back over PCIe, inserting a synchronous D2H barrier between every pair of forward passes.

vLLM V1 removes that bubble by default using `AsyncScheduler` (`vllm/v1/core/sched/async_scheduler.py`) and `EngineCore.step_with_batch_queue` (`vllm/v1/engine/core.py`).[^11][^12] When async scheduling is enabled, `max_concurrent_batches` is 2.[^12] A FIFO `batch_queue` holds up to two in-flight `(future, scheduler_output)` pairs so CPU scheduling for step $$t+1$$ overlaps GPU execution of step $$t$$.

```mermaid
sequenceDiagram
    participant S as EngineCore AsyncScheduler
    participant Q as Shared-Memory MessageQueue
    participant G as GPUModelRunner
    S->>S: schedule(step t), reserve +1 placeholder
    S->>Q: dispatch SchedulerOutput(t)
    Q->>G: execute_model(t) on compute stream
    Note over S,G: Overlap window: CPU schedules t+1 while GPU runs t
    S->>S: schedule(step t+1) using lookahead and -1 input placeholder
    S->>Q: dispatch SchedulerOutput(t+1)
    G-->>G: step t samples token IDs on GPU, starts async D2H copy
    G->>G: patch -1 input_ids of t+1 from on-device sampled_token_ids(t)
    G->>G: execute_model(t+1) with zero host sync
    G-->>S: future(t).result() completes via _async_copy_ready_event
    S->>S: update_from_output(t), decrement placeholder, check EOS
```

Launching step $$t+1$$ before step $$t$$'s tokens reach the host splits across Layer 2 and Layer 4:

- **CPU (`AsyncScheduler`):** After `schedule()` builds batch $$t$$, `_update_after_schedule` assumes every sampling request (a decode or final prefill chunk) will produce $$1 + k$$ tokens and stay alive for step $$t+1$$. It increments `request.num_output_placeholders` by $$1 + k$$ and writes `-1` sentinels into `spec_token_ids`.[^11] On the next `schedule()` call, `num_output_placeholders` advances effective length so Layer 3 allocates the next KV slot without knowing the real token ID yet.
- **GPU (`GPUModelRunner`):** Step $$t$$ returns an `AsyncGPUModelRunnerOutput` instead of blocking on D2H copy.[^13] `sampled_token_ids` stays on device while a non-blocking host transfer runs behind `_async_copy_ready_event`. Before launching step $$t+1$$, `GPUModelRunner` patches `-1` entries in batch $$t+1$$'s `input_ids` straight from step $$t$$'s GPU-resident `sampled_token_ids` tensor. Zero host sync sits between consecutive forward passes.

```python
# Condensed from vllm/v1/engine/core.py (step_with_batch_queue) and
# vllm/v1/core/sched/async_scheduler.py @ 5df63a7.
def step_with_batch_queue(self):
    batch_queue = self.batch_queue  # maxlen == 2 under async scheduling
    scheduler_output = None

    # 1. If we have room for another in-flight batch, schedule step t+1 now
    #    while step t is still executing on the GPU.
    if len(batch_queue) < self.batch_queue_size:
        scheduler_output = self.scheduler.schedule()
        if scheduler_output.total_num_scheduled_tokens > 0:
            future = self.model_executor.execute_model(
                scheduler_output, non_block=True
            )
            batch_queue.appendleft((future, scheduler_output))

    # 2. If the pipeline is full (2 batches in flight) or no new work was ready,
    #    wait on the OLDEST in-flight future (step t) and reconcile its outputs.
    if (
        len(batch_queue) == self.batch_queue_size
        or (batch_queue and scheduler_output is None)
    ):
        future, finished_sched_out = batch_queue.pop()
        model_output = future.result()  # Waits on _async_copy_ready_event
        return self.scheduler.update_from_output(finished_sched_out, model_output)
    return None


# Inside AsyncScheduler:
def _update_after_schedule(self, scheduler_output):
    super()._update_after_schedule(scheduler_output)
    for req_id, num_toks in scheduler_output.num_scheduled_tokens.items():
        req = self.requests[req_id]
        # 3. Only reserve placeholders if this step reaches the end of prompt
        #    (decode step or final prefill chunk) and will actually sample.
        if req.num_computed_tokens >= req.num_prompt_tokens:
            req.num_output_placeholders += 1 + len(req.spec_token_ids)
            req.spec_token_ids = [-1] * self.num_spec_tokens


def _update_request_with_output(self, request, new_token_ids):
    # 4. Reconcile real sampled tokens against previously reserved placeholders.
    if request.discard_latest_async_tokens:
        request.discard_latest_async_tokens = False
        return [], True
    request.num_output_placeholders -= len(new_token_ids)
    assert request.num_output_placeholders >= 0
    return super()._update_request_with_output(request, new_token_ids)
```

Optimistic lookahead is clean on the happy path and sharp on every exception path.

**Stop tokens and `max_tokens` incur one ghost step.** If request A hits EOS during step $$t$$, batch $$t+1$$ is already dispatched to the GPU with request A inside it. Request A runs one wasted decode token in step $$t+1$$; when step $$t$$'s output resolves, `AsyncScheduler` finishes request A and frees its blocks, discarding step $$t+1$$'s extra token later. That one-step overshoot is far cheaper than the multi-step ZMQ lag of stop *strings* from [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}), though finished requests do hold KV blocks one extra step.

**Mid-flight preemption and aborts collide with placeholders.** If step $$t+1$$ preempts request B (or an abort lands on `aborts_queue`) while step $$t$$ is still executing on GPU, step $$t$$'s late-arriving `new_token_ids` must not corrupt the reset state or push `num_output_placeholders` below zero. vLLM tracks `discard_latest_async_tokens` and enforces `assert request.num_output_placeholders >= 0`.[^11] Whenever a chunked-prefill or multimodal streaming path emits tokens on a step where `_update_after_schedule` skipped incrementing placeholders, that assertion kills `EngineCore` with an `EngineDeadError`.

There is also a subtle GPU memory-ordering invariant hiding under mid-flight block reuse. When `schedule()` for step $$t+1$$ preempts request B and calls `kv_cache_manager.free(victim)`, those physical block IDs return to `BlockPool` while step $$t$$'s attention kernels are still reading and writing them on the GPU. Reassigning those blocks to another sequence in step $$t+1$$ is only race-free because every worker enqueues `execute_model(t)` and `execute_model(t+1)` onto the same CUDA compute stream, so step $$t$$'s KV writes strictly complete before step $$t+1$$'s kernels touch the same block addresses. The moment an async offloader or disaggregated `KVConnector` reads those same physical blocks on a *separate* DMA stream, Layer 3 has to delay freeing them until the transfer event completes rather than relying on compute-stream ordering.

**Async scheduling is not universal.** Any feature that must inspect step $$t$$'s exact token ID on CPU before building batch $$t+1$$ forces `EngineCore` back onto synchronous `step()`. Pass `--no-async-scheduling` (or trip an incompatible flag) and the Python loop immediately returns to the GPU critical path.

## Three schedulers compared: vLLM V1, SGLang 0.5.22, and `nano-vllm`

All three engines solve the same iteration-level problem, yet they disagree on nearly every policy default.

| Dimension | vLLM 0.32.0 (`AsyncScheduler`) | SGLang 0.5.22 (`Scheduler`) | `nano-vllm` (`Scheduler`) |
|---|---|---|---|
| Batching | Unified `token_budget` mixing decodes and prefill chunks by default | Prefill-prioritized (`get_next_batch_to_run`); separate extend/decode by default, mixed opt-in via `--enable-mixed-chunk` | Strict prefill-first; decode runs only when no prefill is admitted |
| Chunking | Unified under `max_num_batched_tokens` and `long_prefill_token_threshold` | Enabled by default (`--chunked-prefill-size 8192`) via `PrefillAdder` | None; whole prompts only |
| Queue policy | `FCFS` (default) or `PRIORITY` heap | `fcfs` (default), `lpm` (Longest Prefix Match), `lof`, `dfs-weight`, `random` | `FCFS` deque only |
| Preemption | Recompute tail/lowest-priority running victim (`_preempt_request`), prepend to `waiting` | Recompute via `retract_decode` when `check_decode_mem` fails; retracts sorted subset to `waiting_queue` | Recompute tail running victim (`preempt`), `appendleft` to `waiting` |
| CPU-GPU overlap | `step_with_batch_queue` + `num_output_placeholders`, pipelined over `MessageQueue` at TP > 1 | `event_loop_overlap` with `future_token_ids` and `last_batch`, in-process CUDA streams per rank | Synchronous |

Four architectural splits separate vLLM V1 and SGLang 0.5.22.[^14][^15][^16]

**Mixed batches by default vs. phase separation.** vLLM V1 defaults to Sarathi-Serve everywhere, protecting tail ITL out of the box. SGLang's `get_next_batch_to_run` builds an extend (prefill) batch first through `PrefillAdder` (capped at `--chunked-prefill-size 8192`) and runs decode separately unless `--enable-mixed-chunk` is set.[^14][^15] For short prompts or light traffic, separate decode cycles stay clean for CUDA graphs and skip cross-chunk KV re-reads. Under bursty mixed load, pass `--enable-mixed-chunk` and lower the chunk cap or accept prefill-induced ITL spikes.

**Prefix-aware queue ordering.** vLLM V1 keeps waiting order decoupled from prefix hits (`FCFS` or `PRIORITY`). SGLang offers `lpm` (Longest Prefix Match) in `schedule_policy.py`, sorting `waiting` by match depth inside `RadixCache` before `PrefillAdder` admits requests.[^15] Under competing system prompts or agent trees, `lpm` clusters cache-sharing prompts before LRU eviction clears their radix nodes. Because sorting pays $$O(W)$$ radix lookups and can starve unshared prompts, SGLang still defaults to `fcfs`.

**Tail-pop vs. sorted retraction.** vLLM V1 pops victims one at a time from the tail of `running` until `allocate_slots` succeeds. When `check_decode_mem` fails, SGLang's `ScheduleBatch.retract_decode` sorts active decodes by length metrics and retracts a batch of victims to `waiting_queue` in one pass, releasing their slots and resetting prefix state.[^14]

**Cross-process vs. in-process overlap.** Connecting back to [Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}), SGLang's `event_loop_overlap` resolves `future_indices` and `last_batch` inside the worker process using local CUDA events.[^16][^17] At TP >= 2, vLLM's `AsyncScheduler` carries placeholder state in `EngineCore` while `GPUModelRunner` patches `-1` token IDs across `shm_broadcast`. Both hide host scheduling overhead; SGLang stakes correctness on replicated scheduler determinism across ranks, while vLLM pays for an explicit cross-process async protocol.

Every decision in Layer 2 bottoms out in one dependency: `get_computed_blocks`, `allocate_slots`, `free`, `PrefillAdder` locking radix nodes, `check_decode_mem`. The scheduler only picks *which* tokens run. Whether two prompts share a block, how hybrid models mix full attention, sliding windows, MLA, and Mamba state in one pool, and which LRU blocks survive preemption live one layer down. [Part 4]({% post_url 2026-12-29-kv-cache-ledger-and-cache-kinds-as-types %}) dissects Layer 3: the KV cache ledger.

## References

[^1]: **Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models," OSDI 2022.** Introduces iteration-level scheduling (continuous batching) and selective batching. ([USENIX](https://www.usenix.org/conference/osdi22/presentation/yu))

[^2]: **nano-vllm `Scheduler`, `nanovllm/engine/scheduler.py` @ `bb823b3`.** Minimal prefill-first continuous-batching loop with tail-victim recompute preemption. ([scheduler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py))

[^3]: **Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," OSDI 2024.** Introduces chunked-prefills, stall-free batching, and the decode-piggybacking roofline analysis. ([arXiv:2403.02310](https://arxiv.org/abs/2403.02310))

[^4]: **NVIDIA, "NVIDIA H100 Tensor Core GPU Datasheet."** Peak dense BF16 (989 TFLOPS), FP8 (1,979 TFLOPS), 3.35 TB/s HBM3 bandwidth, and PCIe Gen5 x16 interconnect specs. ([NVIDIA Datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet))

[^5]: **vLLM blog, "vLLM V1: A Major Upgrade to vLLM's Core Architecture," 2025-01-27.** Describes the unified V1 scheduler eliminating separate prefill/decode modes, default chunked prefill, zero-overhead prefix caching, and recompute preemption. ([blog.vllm.ai](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html))

[^6]: **vLLM V1 `Scheduler`, `vllm/v1/core/sched/scheduler.py` @ `5df63a7`.** Unified `token_budget` loop, running-first and waiting-second phases, `long_prefill_token_threshold`, `_preempt_request`, and the `not preempted_reqs` admission guard. ([scheduler.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py))

[^7]: **vLLM `SchedulerConfig`, `vllm/config/scheduler.py` @ `5df63a7`.** Defines `DEFAULT_MAX_NUM_BATCHED_TOKENS`, `DEFAULT_MAX_NUM_SEQS`, `max_num_partial_prefills`, `max_long_partial_prefills`, and `long_prefill_token_threshold`. ([scheduler.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/scheduler.py))

[^8]: **vLLM V1 request queues, `vllm/v1/core/sched/request_queue.py` @ `5df63a7`.** `FCFSRequestQueue` (`collections.deque` with `prepend_request`) and `PriorityRequestQueue` (`heapq` ordered by priority and arrival time). ([request_queue.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/request_queue.py))

[^9]: **vLLM V1 scheduler output, `vllm/v1/core/sched/output.py` @ `5df63a7`.** Splits per-step worker transport into `NewRequestData` and `CachedRequestData` delta block IDs without V0's CPU swap-in/swap-out block maps. ([output.py#L47](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/output.py#L47))

[^10]: **Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023.** Original formulation of paged KV blocks and the V0 swap vs. recompute preemption trade-off. ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180))

[^11]: **vLLM V1 `AsyncScheduler`, `vllm/v1/core/sched/async_scheduler.py` @ `5df63a7`.** Placeholder lookahead (`num_output_placeholders`, `-1` placeholder IDs) in `_update_after_schedule` and reconciliation in `_update_request_with_output`. ([async_scheduler.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/async_scheduler.py))

[^12]: **vLLM `EngineCore.step_with_batch_queue` and `max_concurrent_batches`.** Keeps up to two batches in flight under async scheduling (`vllm/v1/engine/core.py` and `vllm/config/vllm.py` @ `5df63a7`). ([core.py#L698](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/core.py#L698), [vllm.py#L577](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/vllm.py#L577), [vllm.py#L1585](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/vllm.py#L1585))

[^13]: **vLLM `GPUModelRunner`, `vllm/v1/worker/gpu_model_runner.py` @ `5df63a7`.** Asynchronous `AsyncGPUModelRunnerOutput`, non-blocking D2H copy with `_async_copy_ready_event`, and on-device placeholder patching for `input_ids`. ([gpu_model_runner.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_model_runner.py))

[^14]: **SGLang `ScheduleBatch` and `retract_decode`, `python/sglang/srt/managers/schedule_batch.py` @ `baa9bef`.** Batch state, `check_decode_mem`, and sorted decode retraction back to the waiting queue. ([schedule_batch.py](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/managers/schedule_batch.py))

[^15]: **SGLang `PrefillAdder` and scheduling policies, `python/sglang/srt/managers/schedule_policy.py` @ `baa9bef`.** Chunked prefill admission control, `fcfs` vs. `lpm` (Longest Prefix Match) queue ordering, and RadixCache prefix locking. ([schedule_policy.py](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/managers/schedule_policy.py))

[^16]: **SGLang `Scheduler.event_loop_overlap`, `python/sglang/srt/managers/scheduler.py` @ `baa9bef`.** In-process CPU-GPU overlap loop using `last_batch`, `future_token_ids`, and `get_next_batch_to_run`. ([scheduler.py#L1975](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/managers/scheduler.py#L1975))

[^17]: **LMSYS blog, "SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs," 2024-12-04.** Design and motivation of SGLang's one-batch-ahead overlap scheduler. ([lmsys.org](https://lmsys.org/blog/2024-12-04-sglang-v0-4/))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
