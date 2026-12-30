---
title: "Cluster Routing Above the Engine: KV Events, Prefix Affinity, and llm-d"
date: 2026-12-29 16:00:00 -0800
categories: [Systems, Inference]
tags: [inference, llm-serving, llm-d, vllm, sglang, routing, prefix-caching, kubernetes]
mermaid: true
math: true
---

{% include katex.html %}

*Part 6 of a ten-part series on serving engines from the inside. Pinned to vLLM 0.32.0 ([`5df63a7`](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be)) and SGLang 0.5.22 ([`baa9bef`](https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d)). [Part 5]({% post_url 2026-12-29-serving-execution-engine-cuda-graphs-and-kernels %}) covered Layer 4 inside the GPU workers. This part climbs all the way to Layer 5: how cluster routers like llm-d and SGLang Model Gateway pick a replica without breaking prefix caches or load balance.*

Scale a vLLM deployment from one replica to eight behind a Kubernetes `Service` or an Envoy round-robin pool, point an agentic coding workload with 16K-token system prompts at it, and watch the telemetry. You expect eight times the throughput. Instead, sustainable request rate barely triples, p99 time to first token (TTFT) stretches into multi-second stalls, and every GPU recomputes identical prefix blocks. Nothing inside the engine broke. Layer 3 prefix caching works as designed. The failure sits one layer higher: a stateless L7 proxy treating stateful GPU replicas like interchangeable REST workers.

[Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}) marked Layer 5 as the odd box in the five-layer stack. L1 through L4 live inside one deployment and share memory or local IPC. L5 lives outside the engine, yet cannot route well without seeing Layer 2's queues and Layer 3's KV residency. Every modern LLM router (`llm-d`, SGLang Model Gateway, NVIDIA Dynamo) is a specific bet on how tightly to couple Layer 5 back into Layer 3 without breaking cluster load balance.

## Why L7 load balancers fail on LLM inference

Classic L7 proxies (Envoy `ROUND_ROBIN` and `LEAST_REQUEST`, NGINX `least_conn`, HAProxy) assume requests cost roughly the same work and backends are stateless. LLM serving breaks both.

First, request counts and open sockets ignore token length. A 64K-token repository-indexing prompt and a 100-token chat turn look identical to `LEAST_REQUEST`, even though their linear projection FLOPs differ by 640x and quadratic prefill attention differs by over five orders of magnitude. Worse, as [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}) showed with `NoSignalServer` and HTTP keep-alive pools, connection-level balancing decides once at `accept()` and pins every request on that socket to one worker. One pool carrying long-context agent traffic saturates one replica while siblings idle.

Second, stateless routing fragments prefix caches across $$R$$ replicas. In a multi-turn session or tool loop where turn $$t+1$$ appends a short delta to turn $$t$$'s context, round-robin lands on the warm replica with probability:

$$P_{\text{hit}} = \frac{1}{R}$$

At $$R = 8$$, round-robin discards 87.5% of single-session locality on every turn. Shared prompts suffer a matching capacity collapse. If each replica holds $$C$$ distinct 16K-token prefixes alongside active decodes, affinity routing partitions prompts across the fleet for up to $$R \times C$$ cached prefixes. Round-robin feeds every replica the same hot slice, forcing all $$R$$ replicas to duplicate top prefixes while thrashing everything past rank $$C$$. Effective cluster cache capacity shrinks from $$R \times C$$ toward $$C$$.

Published cluster numbers show the cost. The `llm-d` team reported up to 57x lower TTFT and ~2x higher throughput over Kubernetes round-robin on vLLM, plus an 89.7% prefix hit rate with 3.9x to 5.5x lower tail TTFT on multi-turn multimodal sessions.[^1] LMSYS reported up to 1.9x higher throughput and 3.8x higher hit rates with SGLang's cache-aware router.[^2] Those are not kernel speedups. They come from stopping L5 from invalidating L3.

Third, L7 proxies cannot see KV occupancy or queue depth. Admitting one more 32K-token prompt onto a replica at 94% KV usage does not merely add queue wait. As [Part 3]({% post_url 2026-12-28-vllm-v1-scheduler-token-budgets-and-chunked-prefill %}) traced inside `Scheduler.schedule()`, when Layer 3 runs out of free blocks mid-generation, Layer 2 preempts a running decode sequence and discards its blocks for full recomputation later. Counting HTTP sockets gives zero warning of a preemption cliff.

## Reaching back into Layer 3: ZMQ KV events vs. approximate Radix trees

Once L5 needs L3's residency state, serving stacks split into two architectures: **engine-published ground-truth KV events** (`vLLM` with `llm-d` or NVIDIA Dynamo) and **in-router approximate prefix trees** (`SGLang Model Gateway`, plus the approximate mode of Kubernetes Gateway API Inference Extension).

```mermaid
flowchart TB
    Client["Client HTTP / gRPC Request"]

    subgraph K8S["Path A: Kubernetes Gateway + llm-d (Precise KV Events)"]
        direction TB
        Envoy["L7 Gateway Proxy (Envoy)"]
        EPP["L5 Endpoint Picker (EPP) via ext-proc gRPC"]
        Pipe["Filter-Score-Pick: precise-prefix, queue, kv-usage"]
        Idx["Global KV-Cache Indexer"]
        Scrape["Metrics Poller (/metrics)"]

        Envoy -->|"ext-proc headers + body"| EPP
        EPP --- Pipe
        Pipe --- Idx
        Pipe --- Scrape
        EPP -->|"x-gateway-destination-endpoint"| Envoy
    end

    subgraph VLLM["vLLM Replica Pod (EngineCore)"]
        direction TB
        VAPI["L1 API Server + /metrics"]
        VSched["L2 AsyncScheduler"]
        VPool["L3 KVCacheManager + BlockPool"]
        VZMQ["ZmqEventPublisher (PUB + ROUTER replay)"]
        VWork["L4 GPUModelRunner Workers"]

        VAPI --> VSched
        VSched --- VPool
        VPool --> VZMQ
        VSched --> VWork
    end

    subgraph SGL["Path B: SGLang Model Gateway (Approximate Radix Tree)"]
        direction TB
        SMG["L5 Rust Gateway (sgl-model-gateway)"]
        Tree["Per-Worker Approximate Radix Trees + Load Gate"]
        SWork["SGLang Workers (L2 Scheduler + L3 RadixCache + L4 Runner)"]

        SMG --- Tree
        SMG -->|"direct HTTP / gRPC"| SWork
    end

    Client --> Envoy
    Client --> SMG
    Envoy -->|"routed request"| VAPI
    VZMQ -.->|"ZMQ PUB: BlockStored, BlockRemoved, AllBlocksCleared"| Idx
    VAPI -.->|"vllm:num_requests_waiting, vllm:kv_cache_usage_perc"| Scrape
```

### Ground-truth telemetry: vLLM's ZMQ KV-event stream

[Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}) showed why vLLM keeps one authoritative KV ledger in `EngineCore`. Because `BlockPool` owns every allocation and eviction for its DP rank, exporting cache residency needs no cross-worker coordination.

In `vllm/v1/core/block_pool.py`, `BlockPool` queues block mutations and `Scheduler.update_from_output` flushes them per step when `--kv-events-config` is set.[^3] The wire structs and publisher live in `vllm/distributed/kv_events.py`.[^3][^4] Each `KVEventBatch` carries three tagged `msgspec.Struct` events:

- `BlockStored`: emitted when newly computed full blocks enter the cache, carrying `block_hashes`, `parent_block_hash`, `token_ids`, `block_size`, and optional metadata (`lora_name`, storage `medium` such as `GPU`, `CPU`, or `STORAGE`, plus DP rank). `parent_block_hash` matters because automatic prefix caching chains each block hash from its parent, tokens, and LoRA/multimodal extra keys ([Part 4]({% post_url 2026-12-29-kv-cache-ledger-and-cache-kinds-as-types %})), letting an external indexer reconstruct prefix trees.[^5]
- `BlockRemoved`: emitted with evicted `block_hashes` when `BlockPool` reclaims unreferenced blocks from its free-list tail.
- `AllBlocksCleared`: emitted on `reset_prefix_cache()`.

`msgspec` with `array_like=True` and `gc=False` avoids JSON overhead and GC pauses inside `EngineCore`, while `ZmqEventPublisher` runs socket I/O on a background thread so TCP backpressure never stalls GPU steps.[^3]

ZeroMQ `PUB`/`SUB` is lossy by design. If a router restarts or hits its high-water mark, `PUB` drops frames silently, and a lost `BlockRemoved` leaves a phantom prefix pinned in the router indefinitely. `ZmqEventPublisher` narrows that window by attaching a monotonic sequence number to every `KVEventBatch`, retaining a rolling deque of `buffer_steps` batches (default `10,000`), and serving an optional ZMQ `ROUTER` socket at `replay_endpoint`.[^4] On a sequence gap, the subscriber sends the missing 8-byte big-endian sequence number to `replay_endpoint` and replays missed batches.

```python
# Minimal subscriber matching vLLM's wire schema in vllm/distributed/kv_events.py @ 5df63a7.
import struct
import msgspec
import zmq

# 1. array_like=True encodes fields positionally without map keys, matching
#    vLLM's msgspec wire format and cutting serialization overhead per batch.
class KVCacheEvent(msgspec.Struct, array_like=True, omit_defaults=True, gc=False, tag=True):
    pass

class BlockStored(KVCacheEvent):
    block_hashes: list[int]
    parent_block_hash: int | None
    token_ids: list[int]
    block_size: int
    lora_id: int | None = None
    medium: str | None = None

class BlockRemoved(KVCacheEvent):
    block_hashes: list[int]
    medium: str | None = None

class AllBlocksCleared(KVCacheEvent):
    pass

class KVEventBatch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list[BlockStored | BlockRemoved | AllBlocksCleared]

def consume_events(pub_addr: str, replay_addr: str, topic: bytes = b"kv-events") -> None:
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.connect(pub_addr)
    sub.setsockopt(zmq.SUBSCRIBE, topic)

    # 2. Separate REQ socket queries ZmqEventPublisher's ROUTER replay_endpoint
    #    whenever a monotonic sequence gap indicates dropped PUB frames.
    replay = ctx.socket(zmq.REQ)
    replay.connect(replay_addr)
    decoder = msgspec.msgpack.Decoder(type=KVEventBatch)
    expected_seq: int | None = None

    while True:
        # 3. Multipart framing: [topic, 8-byte big-endian seq, msgpack payload].
        _topic, seq_bytes, payload = sub.recv_multipart()
        seq = struct.unpack("!Q", seq_bytes)[0]
        if expected_seq is not None and seq > expected_seq:
            # 4. Pull missed batches from the publisher's rolling buffer_steps deque.
            replay.send(struct.pack("!Q", expected_seq))
            for frame in replay.recv_multipart():
                _apply_batch(decoder.decode(frame))
        _apply_batch(decoder.decode(payload))
        expected_seq = seq + 1

def _apply_batch(batch: KVEventBatch) -> None:
    for ev in batch.events:
        if isinstance(ev, BlockStored):
            pass  # Insert (pod_id, ev.block_hashes) under ev.parent_block_hash
        elif isinstance(ev, BlockRemoved):
            pass  # Remove (pod_id, ev.block_hashes) from global prefix index
        elif isinstance(ev, AllBlocksCleared):
            pass  # Purge all cached blocks for this pod_id
```

Replay buffers do not give you full snapshot recovery. If an EPP pod crashes long enough for `10,000` batches to roll off the deque, it comes back cold and underestimates locality on older prefixes until fresh `BlockStored` events rebuild its view.

### Kubernetes Gateway API Inference Extension and `llm-d`

On Kubernetes, `llm-d` builds Layer 5 atop the SIG-Network **Gateway API Inference Extension (GAIE)**, splitting HTTP/TLS transport from scheduling.[^6] An Envoy gateway (Envoy Gateway, Istio, kgateway, or GKE Gateway) matches routes against an `InferencePool` CRD, pauses inside its **External Processing (`ext-proc`)** gRPC filter, and streams headers and body chunks to the **Endpoint Picker (EPP)** (`llm-d-inference-scheduler`).[^6][^7]

Inside the EPP, scheduling runs a **Filter-Score-Pick** pipeline: filters drop unhealthy pods or role/LoRA mismatches; scorers map each candidate onto $$[0, 1]$$ for prefix locality (`prefix-cache-scorer` or `precise-prefix-cache-scorer`), queue depth (`queue-scorer`), and KV occupancy (`kv-cache-utilization-scorer`); pickers select the winning pod.[^7][^8] The EPP returns that `ip:port` in both `x-gateway-destination-endpoint` and Envoy dynamic metadata, while `InferencePool` dictates `FailOpen` vs. `FailClose` if the EPP goes down.[^6]

`llm-d` offers two prefix modes with a sharp operational split:

- **Approximate (`prefix-cache-scorer`):** Tracks hashed prompt chunks locally from past routing decisions with LRU/TTL aging. Zero ZMQ plumbing and no router tokenizer, but blind to GPU evictions and tiered CPU/storage offloading.
- **Precise (`precise-prefix-cache-scorer` + `llm-d-kv-cache`):** Consumes vLLM's ZMQ `KVEvents` into a global `kvcache.index` across GPU, CPU, and storage tiers.[^7][^9] Querying that index requires rendering the chat template and tokenizing inside Layer 5.

I hate hidden coupling across deployment boundaries, and router-side tokenization is a trap. Hoisting L1 tokenization into L5 means a one-token skew in tokenizer version or Jinja chat template shifts every downstream token index. Because block hashes chain from block 0 (`hash(parent_hash, block_tokens)`), one offset at token 3 invalidates every hash through token 16,384. Nothing errors. Your precise router silently scores 0% hits while tokenizing prompts twice. Pin router and pod tokenizers to one immutable model digest, and alert on divergence between predicted hits and vLLM's `prefix_cache_hits` counter.

### SGLang Model Gateway: approximate Radix trees on the data plane

SGLang makes the opposite cut with **`sgl-model-gateway`** (formerly `sglang-router`, written in Rust).[^10] It sits inline on the HTTP/gRPC data plane and maintains a per-worker **approximate Radix tree** mirroring `RadixAttention`, with no Envoy `ext-proc` hop and no ZMQ event feed required by default.[^2][^10][^11]

Requests hit `cache_aware.rs` and cross two gates:

1. **Cluster imbalance gate:** Using active request counts across healthy workers ($$L_{\max} = \max_r L_r$$, $$L_{\min} = \min_r L_r$$), imbalance trips only when *both* an absolute and a relative threshold fire:

$$(L_{\max} - L_{\min}) > \text{balance\_abs\_threshold} \quad \land \quad L_{\max} > L_{\min} \times \text{balance\_rel\_threshold}$$

The logical AND blocks two false positives: at low load ($$L_{\min} = 1, L_{\max} = 2$$) the 2x ratio would break affinity over one request without the absolute floor, while at high load ($$L_{\min} = 200, L_{\max} = 233$$) the relative multiplier ignores noise. When both trip, the router skips the radix tree and picks the least-loaded worker.[^10]

2. **Radix prefix gate:** When balanced, the gateway matches the prompt against each worker's approximate tree to get $$m = \text{matched\_chars} / \text{total\_chars}$$ (or token ratio in gRPC mode, where [Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}) noted it tokenizes locally). Above `cache_threshold` (default `0.5`), it pins to the highest-match worker; otherwise it picks the smallest tree and lowest load to spread cold prefixes across HBM. A background loop prunes stale branches every `eviction_interval_secs` under `max_tree_size`.[^10]

Keeping the tree inline in Rust buys real simplicity: no ZMQ replay buffers, no `ext-proc` hop, and sub-millisecond decisions. The price is eviction drift during heavy decode bursts. (SGLang also supports `--enable-kv-cache-events` over ZMQ emitting `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` when fronted by `llm-d` or Dynamo.)

| Architectural Axis | `llm-d` EPP (Precise Mode) | SGLang Model Gateway (Default) | NVIDIA Dynamo KV Router |
|---|---|---|---|
| Data-plane placement | Side-channel behind Envoy via `ext-proc` gRPC | Inline Rust HTTP/gRPC proxy | Inline Rust frontend or EPP plugin |
| L3 state source | Live ZMQ `KVEventBatch` (`BlockStored` / `BlockRemoved`) | In-router approximate Radix tree (LRU/TTL) | Live KV events (ZMQ/NATS), optional TTL fallback |
| Router-side tokenization | Required (must match pod tokenizer and template) | Optional (raw text in HTTP; tokenizer in gRPC) | Required for block hashing |
| Load / pressure signal | Scraped `/metrics` (`waiting`, `kv_cache_usage_perc`) | Local active request tracking | Active prefill + decode block-equivalent cost |
| Hotspot override | Weighted composite score or `load_override` gate | Hard two-threshold gate (`balance_abs` AND `balance_rel`) | Overlap-credit decay with load + temperature |
| Primary failure mode | Tokenizer skew, ZMQ/scrape lag, `ext-proc` hop | Approximate tree drift under GPU eviction | Cost-model weight drift; blind to network topology[^12] |

## The prefix-affinity vs. load-balance tension

Turn on prefix-aware routing and you immediately hit the second-order failure mode: **the hotspot thundering herd**.

Picture 500 concurrent requests from an agentic coding harness sharing one 16,384-token system prompt, each appending 2,048 tokens of fresh file diffs and tool output. Request 1 warms Replica 0. Under pure prefix affinity, requests 2 through 500 see a 16K match on Replica 0 and 0 tokens elsewhere, slamming all 500 requests onto Replica 0 while Replicas 1 through 7 sit idle.

A cache hit does not make prefill free. Even at 100% prefix hit rate, Replica 0 still prefills every request's 2,048-token suffix, allocates private KV blocks, and carries active decodes for seconds. At 32,000 prefill tokens/s, one replica's hit-only ceiling on 2,048-token suffixes is:

$$\lambda_{\text{hit,max}} = \frac{32{,}000\text{ tok/s}}{2{,}048\text{ tok/req}} = 15.625\text{ req/s}$$

Past 15.6 req/s on one hot prefix (lower once active decodes share `max_num_batched_tokens`), one replica is mathematically unstable. Its queue grows without bound until timeouts or preemption hit.

### Composite scoring and the weight-ratio trap

The standard fix is a weighted composite scorer inside `llm-d`'s EPP.[^8] Combine three normalized $$[0, 1]$$ terms for replica $$r$$ and request $$q$$:

$$S(r, q) = w_{\text{prefix}} \cdot h(r, q) + w_{\text{queue}} \cdot Q(r) + w_{\text{kv}} \cdot \bigl(1 - u_{\text{kv}}(r)\bigr)$$

Here $$h(r, q) = L_{\text{matched}} / L_{\text{prompt}}$$ is cached prefix fraction, $$Q(r)$$ is queue headroom, and $$1 - u_{\text{kv}}(r)$$ is free KV fraction.

Test a widely cited `llm-d` starting split, `3:2:2` (`w_prefix = 3`, `w_queue = 2`, `w_kv = 2`),[^8] on our 16,384-token prefix plus 2,048-token suffix hotspot:

- Warm Replica 0 gets $$h = 16{,}384 / 18{,}432 = 0.889$$, so $$w_{\text{prefix}} \cdot h = 2.667$$.
- Even with 300 queued requests ($$Q(0) \to 0$$), idle Replica 1 ($$Q(1) = 1.0$$) gains at most $$w_{\text{queue}} = 2.0$$.
- Replica 0 still wins by $$+0.667$$ unless its KV usage exceeds Replica 1's by over $$0.667 / 2.0 = 33.3$$ percentage points.

In steady state, every warm replica keeps its LRU pool near HBM capacity, so a 33-point KV gap rarely exists. `3:2:2` collapses into pure prefix affinity under a hot prompt.

Naive queue scorers add a second trap: linear clamping. With $$Q(r) = \max(0, 1 - q_r / q_{\text{cap}})$$ at `q_cap = 8`, a queue of 8 looks identical to a queue of 400; once two replicas pass the cap, the queue term loses all gradient. Hyperbolic decay $$Q(r) = 1 / (1 + q_r)$$ or cluster min-max normalization keeps the slope alive at every depth.

To guarantee **automatic hotspot replication** (scaling a hot prefix onto a second replica while keeping tail prefixes partitioned, the Exploration-vs-Exploitation rule Preble formalized in its E2 tree-replication scheduler[^13]), a composite scorer must enforce:

$$w_{\text{queue}} > w_{\text{prefix}} \cdot h_{\max}$$

Otherwise you need an explicit escape hatch, which is why SGLang puts its hard imbalance gate ahead of the radix tree and why `llm-d`'s "Sticky Until Saturated" work added a projected-TTFT `load_override`.[^14] Flip the weights to `(2.5, 3.0, 1.5)` with $$Q(r) = 1 / (1 + q_r)$$. At equal KV usage, an idle replica beats warm Replica 0 once:

$$3.0 \cdot \left(1 - \frac{1}{1 + q_0}\right) > 2.5 \times 0.889 = 2.222 \implies q_0 > 2.86$$

At three prefills in flight on Replica 0, request 4 spills onto Replica 1, which pays one miss, emits `BlockStored`, and splits the hot prefix cleanly while Replicas 2 through 7 cache the tail.

### Stale-index drift and scrape lag

Even tuned weights see the past through two delay lines:

1. **KV-event lag:** Between `BlockPool` evicting a block and the EPP applying `BlockRemoved`, the event waits for step end, ZMQ serialization, and network transit. Under churn, 500 ms of lag creates **false hits**: the router dispatches expecting a 64 ms suffix prefill and lands a 576 ms miss that stalls every request behind it.
2. **Metrics scrape lag:** EPP polls `/metrics` (`vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`) every `--refresh-metrics-interval` (typically 50 to 100 ms; staleness cutoff ~2 s).[^15] Between scrapes, a burst of 10 identical prompts all see `waiting = 0` and herd onto one warm pod. Worse, [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}) showed that vLLM serves `/metrics` off the Python API server's asyncio loop; when streaming saturates that loop, scrapes stall and EPP marks healthy GPUs stale.

Production routers therefore track **local in-flight counts** between ticks, incrementing on dispatch and reconciling on the next scrape.

## Discrete-event simulation across eight replicas

This is a discrete-event Python simulation, not GPU hardware telemetry. It runs 4,000 Zipfian requests ($$K = 64$$ distinct 16,384-token shared prefixes with $$\alpha = 1.35$$, where Prefix 0 draws 35.8% of traffic, plus 2,048-token unique suffixes and 128 output tokens) across $$R = 8$$ replicas, each holding 160,000 KV tokens (~8 cached prefixes plus active private blocks, or ~64 aggregate cluster slots) at 32,000 prefill tok/s. Every policy sees the exact same seeded arrival trace.

```python
"""Discrete-event simulation of L5 cluster routing across R=8 LLM replicas."""

from collections import OrderedDict
from dataclasses import dataclass, field
import heapq
import random


@dataclass
class SimConfig:
    num_replicas: int = 8
    num_requests: int = 4000
    arrival_rate_rps: float = 48.0
    num_prefixes: int = 64
    zipf_alpha: float = 1.35
    prefix_tokens: int = 16384        # Shared system prompt / harness context
    suffix_tokens: int = 2048         # Unique per-turn query + tool output
    output_tokens: int = 128          # Autoregressive decode length
    decode_tpot_s: float = 0.020      # 50 tok/s per stream -> 2.56 s lifetime
    prefill_tok_per_s: float = 32000.0
    kv_capacity_tokens: int = 160_000 # ~8 cached 16K prefixes + active private blocks
    seed: int = 42


@dataclass
class Replica:
    rid: int
    kv_capacity: int
    cached: OrderedDict = field(default_factory=OrderedDict)  # LRU prefix_id -> tokens
    refs: dict = field(default_factory=dict)                  # Active request refcounts
    active_private: int = 0
    active_reqs: int = 0
    waiting: list = field(default_factory=list)
    prefill_busy_until: float = 0.0
    pending_events: list = field(default_factory=list)

    @property
    def kv_used(self) -> int:
        return sum(self.cached.values()) + self.active_private

    @property
    def kv_frac(self) -> float:
        return min(1.0, self.kv_used / self.kv_capacity)

    def evict_lru(self, needed: int, now: float, lag_s: float) -> None:
        # 1. Only unreferenced blocks are eligible for eviction, matching vLLM's
        #    ref-counted BlockPool free list (active decode blocks stay pinned).
        for pid in list(self.cached.keys()):
            if self.kv_used + needed <= self.kv_capacity:
                break
            if self.refs.get(pid, 0) == 0:
                del self.cached[pid]
                self.pending_events.append((now + lag_s, "remove", pid))

    def admit_prefix(self, pid: int, tokens: int, now: float, lag_s: float) -> bool:
        hit = pid in self.cached
        if hit:
            self.cached.move_to_end(pid)
        else:
            self.evict_lru(tokens, now, lag_s)
            self.cached[pid] = tokens
            self.pending_events.append((now + lag_s, "store", pid))
        self.refs[pid] = self.refs.get(pid, 0) + 1
        return hit


def run_sim(
    cfg: SimConfig,
    policy: str,
    event_lag_s: float = 0.0,
    w_prefix: float = 2.5,
    w_queue: float = 3.0,
    w_kv: float = 1.5,
    cache_threshold: float = 0.5,
    balance_abs: int = 4,
    balance_rel: float = 1.5,
) -> dict:
    # 2. Deterministic Zipfian arrival stream so every policy sees identical traffic.
    rng = random.Random(cfg.seed)
    weights = [1.0 / ((i + 1) ** cfg.zipf_alpha) for i in range(cfg.num_prefixes)]
    total_w = sum(weights)
    cdf, acc = [], 0.0
    for w in weights:
        acc += w / total_w
        cdf.append(acc)

    def sample_prefix() -> int:
        u = rng.random()
        lo, hi = 0, len(cdf) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (mid + 1, hi) if cdf[mid] < u else (lo, mid)
        return lo

    replicas = [Replica(r, cfg.kv_capacity_tokens) for r in range(cfg.num_replicas)]
    router_index: dict[int, set[int]] = {}              # ZMQ-fed precise index
    approx_trees = [OrderedDict() for _ in range(cfg.num_replicas)]  # SGLang-style tree
    evq, seq, rr = [], 0, 0
    hits = false_hits = max_q = 0
    ttfts, counts = [], [0] * cfg.num_replicas

    t = 0.0
    for i in range(cfg.num_requests):
        t += rng.expovariate(cfg.arrival_rate_rps)
        heapq.heappush(evq, (t, 3, seq, (i, t, sample_prefix())))
        seq += 1

    def flush_events(rep: Replica) -> None:
        nonlocal seq
        while rep.pending_events:
            dt, op, pid = rep.pending_events.pop(0)
            heapq.heappush(evq, (dt, 0, seq, (rep.rid, op, pid)))
            seq += 1

    def start_next_prefill(rep: Replica, now: float) -> None:
        nonlocal seq, hits, false_hits
        if not rep.waiting or now < rep.prefill_busy_until - 1e-12:
            return
        req_id, arr_t, pid, pred_hit = rep.waiting.pop(0)
        priv = cfg.suffix_tokens + cfg.output_tokens
        rep.evict_lru(priv, now, event_lag_s)
        hit = rep.admit_prefix(pid, cfg.prefix_tokens, now, event_lag_s)
        rep.active_private += priv
        rep.active_reqs += 1
        flush_events(rep)

        if hit:
            hits += 1
        elif pred_hit:
            false_hits += 1

        # 3. Chunked prefill shares the step token budget with active decodes,
        #    so heavy decode concurrency slows effective prefill throughput.
        uncached = cfg.suffix_tokens if hit else (cfg.prefix_tokens + cfg.suffix_tokens)
        decode_drag = min(0.35, rep.active_reqs / 200.0)
        fin = now + uncached / (cfg.prefill_tok_per_s * (1.0 - decode_drag))
        rep.prefill_busy_until = fin
        ttfts.append(fin - arr_t)

        heapq.heappush(evq, (fin, 2, seq, rep.rid))
        seq += 1
        heapq.heappush(evq, (fin + cfg.output_tokens * cfg.decode_tpot_s, 1, seq, (rep.rid, pid)))
        seq += 1

    def pick_replica(pid: int, now: float) -> tuple[int, bool]:
        nonlocal rr
        pload = [len(r.waiting) + (1 if r.prefill_busy_until > now else 0) for r in replicas]
        inflight = [len(r.waiting) + r.active_reqs for r in replicas]

        if policy == "round_robin":
            chosen, rr = rr % cfg.num_replicas, rr + 1
            return chosen, False

        if policy == "dp_load_only":
            # 4. Models vLLM 0.32 DPLBAsyncMPClient: waiting + running plus a
            #    linear KV-pressure penalty above 50% usage, completely prefix-blind.
            def dp_score(r: Replica) -> float:
                w = len(r.waiting)
                return w + r.active_reqs + w * max(0.0, (r.kv_frac - 0.5) * 6.0)
            return min(replicas, key=dp_score).rid, False

        if policy == "pure_prefix":
            holders = router_index.get(pid, set())
            if holders:
                return min(holders, key=lambda r: (pload[r], inflight[r], r)), True
            return min(range(cfg.num_replicas), key=lambda r: (pload[r], inflight[r], r)), False

        if policy == "composite":
            # 5. Normalized multi-scorer (llm-d EPP pattern). Smooth 1/(1+q)
            #    headroom avoids the flat-clamp bug where deep queues stop scaling.
            holders = router_index.get(pid, set())
            hit_ratio = cfg.prefix_tokens / (cfg.prefix_tokens + cfg.suffix_tokens)
            best_r, best_s = 0, -1.0
            for r in replicas:
                p_score = hit_ratio if r.rid in holders else 0.0
                q_score = 1.0 / (1.0 + pload[r.rid])
                kv_score = 1.0 - r.kv_frac
                score = w_prefix * p_score + w_queue * q_score + w_kv * kv_score
                if score > best_s:
                    best_s, best_r = score, r.rid
            return best_r, (best_r in holders)

        if policy == "sglang_threshold":
            # 6. SGLang cache_aware.rs two-gate rule: override cache affinity only
            #    when BOTH absolute and relative load gaps exceed thresholds.
            max_l, min_l = max(pload), min(pload)
            imbalanced = (max_l - min_l) > balance_abs and max_l > (min_l * balance_rel)
            if imbalanced:
                chosen = min(range(cfg.num_replicas), key=lambda r: (pload[r], inflight[r], r))
                pred = pid in approx_trees[chosen]
            else:
                match_ratio = cfg.prefix_tokens / (cfg.prefix_tokens + cfg.suffix_tokens)
                matches = [r for r in range(cfg.num_replicas) if pid in approx_trees[r]]
                if matches and match_ratio > cache_threshold:
                    chosen = min(matches, key=lambda r: (pload[r], inflight[r], r))
                    pred = True
                else:
                    chosen = min(range(cfg.num_replicas), key=lambda r: (len(approx_trees[r]), pload[r], r))
                    pred = False
            tree = approx_trees[chosen]
            tree[pid] = True
            tree.move_to_end(pid)
            while len(tree) > 8:
                tree.popitem(last=False)
            return chosen, pred

        raise ValueError(policy)

    while evq:
        now, kind, _, payload = heapq.heappop(evq)
        if kind == 0:
            rid, op, pid = payload
            if op == "store":
                router_index.setdefault(pid, set()).add(rid)
            elif pid in router_index:
                router_index[pid].discard(rid)
        elif kind == 1:
            rid, pid = payload
            rep = replicas[rid]
            rep.active_reqs -= 1
            rep.active_private -= (cfg.suffix_tokens + cfg.output_tokens)
            rep.refs[pid] = max(0, rep.refs.get(pid, 0) - 1)
        elif kind == 2:
            start_next_prefill(replicas[payload], now)
        elif kind == 3:
            req_id, arr_t, pid = payload
            rid, pred_hit = pick_replica(pid, now)
            rep = replicas[rid]
            counts[rid] += 1
            rep.waiting.append((req_id, arr_t, pid, pred_hit))
            max_q = max(max_q, len(rep.waiting))
            start_next_prefill(rep, now)

    ttfts.sort()
    n = len(ttfts)
    return {
        "hit_pct": 100.0 * hits / n,
        "false_pct": 100.0 * false_hits / n,
        "max_q": max_q,
        "mean_ms": 1000.0 * sum(ttfts) / n,
        "p50_ms": 1000.0 * ttfts[int(0.50 * n)],
        "p95_ms": 1000.0 * ttfts[int(0.95 * n)],
        "p99_ms": 1000.0 * ttfts[int(0.99 * n)],
        "hi_lo": (max(counts), min(counts)),
    }
```

At `48 req/s`, Prefix 0 arrives at `17.2 req/s` (past one replica's `15.6 req/s` hit ceiling), while eight-replica capacity easily holds whenever fleet hit rate stays above ~85%.

### Simulated hotspot regime (48 req/s, 8 replicas, 4,000 Zipfian requests)

| Routing Policy | Cache Hit | False Hits | Max Queue | Mean TTFT | p50 TTFT | p99 TTFT | Speedup vs. RR | Max / Min Reqs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Round-Robin (L7) | 62.9% | 0.0% | 209 | 25,927.2 ms | 25,123.3 ms | 59,088.4 ms | 1.0x | 500 / 500 |
| DP Load-Only (`waiting`, `running`, `kv`) | 62.9% | 0.0% | 220 | 26,627.8 ms | 26,644.2 ms | 55,152.9 ms | 1.0x | 533 / 478 |
| Pure Prefix Affinity | 96.1% | 0.0% | 382 | 5,273.1 ms | 202.4 ms | 28,727.0 ms | 4.9x | 1,447 / 206 |
| Composite `(w=3.0, 2.0, 2.0)` | 96.2% | 0.2% | 382 | 5,278.2 ms | 235.8 ms | 28,727.0 ms | 4.9x | 1,447 / 182 |
| Composite `(w=2.5, 3.0, 1.5)` | 92.0% | 0.1% | 10 | 205.7 ms | 73.6 ms | 1,301.6 ms | 126.0x | 672 / 333 |
| SGLang Thresholded (approx. tree) | 89.3% | 3.0% | 7 | 276.5 ms | 105.7 ms | 1,303.4 ms | 93.8x | 554 / 438 |
| Composite `(2.5, 3.0, 1.5)` + 500 ms lag | 89.0% | 1.6% | 17 | 374.5 ms | 127.5 ms | 2,387.4 ms | 69.2x | 664 / 327 |

### Simulated mean TTFT and max queue across load regimes

| Arrival Rate | Round-Robin | DP Load-Only | Pure Prefix | Composite `(3, 2, 2)` | Composite `(2.5, 3, 1.5)` | SGLang Thresholded |
|---|---:|---:|---:|---:|---:|---:|
| 24 req/s (below RR ~28 req/s wall) | 810.4 ms (Q=21) | 511.0 ms (Q=5) | 123.1 ms (Q=8) | 135.1 ms (Q=10) | 95.1 ms (Q=3) | 95.9 ms (Q=4) |
| 36 req/s (past RR wall) | 12,128.4 ms (Q=108) | 12,430.5 ms (Q=101) | 564.0 ms (Q=45) | 982.1 ms (Q=74) | 121.8 ms (Q=4) | 130.8 ms (Q=5) |
| 48 req/s (past 1-replica hotspot) | 25,927.2 ms (Q=209) | 26,627.8 ms (Q=220) | 5,273.1 ms (Q=382) | 5,278.2 ms (Q=382) | 205.7 ms (Q=10) | 276.5 ms (Q=7) |

Four results stand out from the trace:

- **Prefix-blind load balancing buys zero throughput.** At 24 req/s, `DP Load-Only` cuts queue variance relative to Round-Robin (511 ms vs. 810 ms). Past 29 req/s, both hit the same 62.9% cache wall and collapse together.
- **Mis-weighted composite scoring reproduces the thundering herd.** At 36 req/s, `Composite (3, 2, 2)` actually trails `Pure Prefix Affinity` (982 ms vs. 564 ms, `MaxQ = 74` vs. `45`) because it routes cold prefixes onto low-KV replicas while still trapping Prefix 0 on Replica 0. At 48 req/s, both stall p99 at 28.7 s with 382 requests queued.
- **Flipping the weight inequality triggers automatic replication.** Switching to `(2.5, 3.0, 1.5)` gives up 4.1 points of hit rate at 48 req/s so Prefix 0 spills onto a second replica. `MaxQ` drops 38x (382 to 10), mean TTFT drops 25.6x against Pure Prefix (5,273 ms to 206 ms), and p99 drops 22x (28.7 s to 1.3 s).
- **Approximate trees and event lag show up directly in false hits.** SGLang's thresholded policy holds `MaxQ = 7` and matches composite p99 (1,303 ms) with zero ZMQ events, paying 3.0% eviction drift. Adding 500 ms of ZMQ lag to the composite scorer multiplies false hits 16x (0.1% to 1.6%) and nearly doubles mean and p99 TTFT.

## Internal DP coordinator vs. external L5 routing

Teams often pass `--data-parallel-size 8` to vLLM and assume internal DP balancing solves cluster routing. It does not.

Under internal DP balancing, vLLM spawns `DPCoordinator` (`vllm/v1/engine/coordinator.py`) and gives each API server a `DPLBAsyncMPClient` (`vllm/v1/engine/core_client.py`).[^16] As [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}) verified at `5df63a7`, `DPLBAsyncMPClient.get_core_engine_for_request` scores each DP rank solely on queue counts and KV pressure: the larger of the coordinator's latest `waiting + running` count or this client's local in-flight count multiplied by the API server count, plus a waiting penalty scaling linearly from `0` at 50% KV usage to `3 * waiting` at 100%, refreshed no faster than `min_stats_update_interval_ms = 100`.[^16] It has zero visibility into block hashes. That is the `DP Load-Only` row above.

`DPCoordinator` exists for Mixture-of-Experts (MoE) models running wide expert parallelism (`--enable-expert-parallel`). In wide-EP MoE, all DP ranks execute synchronized All-to-All dispatch collectives on every step; an idle DP rank must still run a coordinator-synchronized dummy step or NCCL deadlocks.

So the deployment rule is straightforward:

- On **dense models** or independent replicas, do not hide eight replicas behind internal DP balancing on prefix-heavy traffic. Expose each replica (or use external LB mode) so Layer 5 (`llm-d`, SGLang Model Gateway, or Dynamo) routes with prefix visibility.
- On **wide-EP MoE**, keep `DPCoordinator` for collective synchronization, but run external or hybrid LB mode (`--data-parallel-external-lb`) so Layer 5 targets individual DP ranks using the `dp_rank` tag stamped by `ZmqEventPublisher`.[^3] Otherwise, L5 routes to a pod and `DPLBAsyncMPClient` immediately scrambles your prefix affinity across its eight ranks.

## Disaggregated P/D routing at Layer 5

Once you split a cluster into dedicated prefill and decode pools, Layer 5 must turn one incoming `/v1/chat/completions` request into **two** replica choices plus a KV transfer rendezvous handle.

[There Is No Address]({% post_url 2026-08-19-there-is-no-address %}) covered why the underlying RDMA/NIXL transfer requires globally addressable HBM descriptors, and [Two Schedulers, One SLO]({% post_url 2026-08-20-two-schedulers-one-slo %}) covered what breaks after handoff when decode preemption triggers local re-prefill (and why NVIDIA Dynamo's block-equivalent `KvRouterConfig` omits network topology).[^12][^17] At Layer 5, the distinct question is how the router orchestrates the two-replica split on the HTTP path. `llm-d` and SGLang Model Gateway take opposite designs.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant E as Envoy + llm-d EPP
    participant RS as Decode Pod Routing Sidecar
    participant P as Prefill vLLM (NixlConnector)
    participant D as Decode vLLM (NixlConnector)

    C->>E: POST /v1/chat/completions
    E->>E: Run prefill profile + decode profile
    E->>RS: Forward req with x-prefiller-host-port header
    RS->>P: Prefill req (max_tokens=1 + KV transfer params)
    P-->>RS: Prefill done + NIXL block handle
    RS->>D: Forward req + NIXL block handle
    P-->>D: Async RDMA / NIXL KV block transfer (HBM to HBM)
    D-->>C: Stream decode SSE tokens through sidecar and Envoy
```

### `llm-d`: decode-anchored routing sidecar

Envoy is a single-upstream L7 proxy; it cannot natively fan one request out to two backends and stitch them together. `llm-d`'s disaggregated profile handler (`pd-profile-handler`, refactored to `disagg-profile-handler`) runs **two scoring profiles inside one `ext-proc` RPC**: a prefill profile (weighting `precise-prefix-cache-scorer` and prefill queue headroom across prefill pods, skipping disaggregation entirely on short prompts where transfer overhead beats interference) and a decode profile (weighting free KV capacity and active decode load across decode pods).[^7][^18]

The EPP puts the **decode pod** in `x-gateway-destination-endpoint` and the **prefill pod** in `x-prefiller-host-port`.[^18] Envoy delivers the request to the decode pod's **`llm-d-routing-sidecar`** (`pkg/sidecar` in `llm-d-inference-scheduler`).[^18] After validating `x-prefiller-host-port` against an `InferencePool`-synced allowlist to block SSRF, the sidecar sends a `max_tokens=1` prefill call carrying `NixlConnector` metadata to the prefill pod, waits for the transfer handle, and hands the original request plus that handle to local vLLM for RDMA KV pull and token streaming.

### SGLang Model Gateway: dual-dispatch `bootstrap_room`

In `--pd-disaggregation` mode, `sgl-model-gateway` eliminates the per-pod sidecar because Rust owns the HTTP data plane directly.[^10][^19] The gateway selects a prefill worker (cache-aware radix routing) and a decode worker (load/power-of-two routing), generates a random `u64` **`bootstrap_room`** ID, injects `(bootstrap_host, bootstrap_port, bootstrap_room)` into the payload, and dispatches to **both** workers concurrently.[^19] The decode worker (`--disaggregation-mode=decode`) handshakes with the prefill worker's bootstrap listener using `bootstrap_room` to pull KV pages over Mooncake or NIXL while streaming tokens back through the gateway.

The trade-off is clean. `llm-d`'s sidecar leaves Envoy stock so Kubernetes Gateway API handles TLS, retries, and multi-tenancy unchanged, at the cost of a serial proxy hop inside every decode pod and SSRF allowlist management. SGLang's dual-dispatch gateway deletes that hop and overlaps decode admission with prefill dispatch, at the cost of holding paired upstream state inside a custom proxy. Neither recovers post-handoff authority once a decode scheduler preempts.[^17]

## Picking a Layer 5 architecture

Four operational rules separate a cluster router that scales linearly from one that stalls under skew:

1. **Match state precision to cache churn and tiering.** On homogeneous HBM-only pools with moderate churn, an inline approximate radix tree (`sgl-model-gateway` or GAIE approximate `prefix-cache-scorer`) skips ZMQ plumbing and tokenizer drift while capturing ~90% of the TTFT gain. Switch to ZMQ `KVEvents` and `precise-prefix-cache-scorer` once you add CPU/NVMe/filesystem KV offloading, rapid eviction churn, or wide-EP DP ranks.
2. **Enforce the spillover inequality before production.** Never ship a composite scorer with `w_prefix * h_max >= w_queue` without a hard saturation override (`balance_abs` + `balance_rel`, or a projected-TTFT `load_override`). Stress-test with one shared prompt exceeding one replica's suffix-prefill ceiling.
3. **Pin tokenizer parity across L1 and L5.** Any router hashing token blocks (`llm-d` precise mode, Dynamo KV router, SGLang gRPC gateway) has hoisted part of L1 into L5. Pin tokenizer files and chat templates across router and engine images to one digest, and alert on predicted-vs-actual prefix hit divergence.
4. **Keep internal DP balancing out of Layer 5's path.** Route directly to the DP rank whose `BlockPool` owns the blocks instead of letting `DPLBAsyncMPClient` scramble affinity inside the pod.

Layer 5 cannot invent GPU FLOPs. It decides whether eight replicas behave like one 8x-larger cache feeding eight balanced prefill engines, or eight duplicate copies of the same hot prompt queuing behind stale metrics.

## References

[^1]: **llm-d Blog, "KV-Cache Wins You Can See" and "Benchmarking Multi-Turn Multimodal Serving in llm-d":** Field evaluations comparing `llm-d` precise prefix-cache-aware scheduling against Kubernetes round-robin baselines, reporting up to 57x faster TTFT and ~2x throughput on vLLM clusters, and an 89.7% prefix hit rate with 3.9x to 5.5x lower tail TTFT on multi-turn multimodal sessions. ([KV-Cache Wins You Can See](https://llm-d.ai/blog/kvcache-wins-you-can-see))

[^2]: **LMSYS Blog, "SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs":** Introduces SGLang's cache-aware load balancer backed by approximate per-worker radix trees, reporting up to 1.9x throughput improvement and 3.8x higher cache hit rate over naive routing. ([LMSYS Blog](https://lmsys.org/blog/2024-12-04-sglang-v0-4/))

[^3]: **vLLM KV Event Emission and ZMQ Publisher (vLLM 0.32.0 @ `5df63a7`):** `BlockPool` queues `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` events, `Scheduler.update_from_output` flushes them per step, and `ZmqEventPublisher` serializes `KVEventBatch` payloads with `msgspec` over a background ZMQ PUB thread with DP-rank tagging. ([block_pool.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/block_pool.py#L191), [scheduler.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py#L2371), [kv_events.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_events.py#L306))

[^4]: **vLLM Design Docs, "KV Events":** Documents `--kv-events-config`, `KVEventBatch` framing, and `ZmqEventPublisher`'s optional `replay_endpoint` ROUTER socket backed by a rolling `buffer_steps` deque (default 10,000) for subscriber sequence-gap recovery. ([vLLM KV Events Docs](https://docs.vllm.ai/en/stable/design/kv_events/))

[^5]: **vLLM Docs, "Automatic Prefix Caching":** Explains chained block hashing combining parent block hash, token IDs, and LoRA or multimodal extra keys. ([vLLM APC Docs](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/))

[^6]: **Kubernetes SIG-Network, "Gateway API Inference Extension":** Specification for `InferencePool`, Envoy `ext-proc` integration, `x-gateway-destination-endpoint` routing headers, and `FailOpen` / `FailClose` semantics. ([GAIE Docs](https://gateway-api-inference-extension.sigs.k8s.io/), [GitHub](https://github.com/kubernetes-sigs/gateway-api-inference-extension))

[^7]: **llm-d Inference Scheduler (`llm-d/llm-d-inference-scheduler`):** Houses the Endpoint Picker (EPP) Filter-Score-Pick scheduling pipeline, prefix-cache scorers, disaggregated profile handlers, and routing sidecar (`pkg/sidecar`). ([GitHub](https://github.com/llm-d/llm-d-inference-scheduler))

[^8]: **vLLM Integration Docs, "llm-d":** Overview of `llm-d` deployment over vLLM, multi-scorer weighting (`prefix-cache-scorer`, `kv-cache-utilization-scorer`, `queue-scorer`), and KV-event subscription. ([vLLM llm-d Docs](https://docs.vllm.ai/en/stable/deployment/integrations/llm-d/))

[^9]: **llm-d KV-Cache Manager (`llm-d/llm-d-kv-cache`):** Global KV-cache indexer subscribing to engine ZMQ KV events across GPU, CPU, and storage tiers for precise prefix-cache scoring. ([GitHub](https://github.com/llm-d/llm-d-kv-cache))

[^10]: **SGLang Model Gateway (SGLang 0.5.22 @ `baa9bef`):** Rust data-plane router implementing `cache_aware` load balancing (`cache_threshold`, `balance_abs_threshold`, `balance_rel_threshold`, `eviction_interval_secs`), gRPC local tokenization, and P/D disaggregation routing. ([sgl-model-gateway README](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/sgl-model-gateway/README.md))

[^11]: **Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," NeurIPS 2024:** Introduces RadixAttention for prefix-tree KV cache management inside SGLang workers. ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104))

[^12]: **NVIDIA Dynamo KV Router (`ai-dynamo/dynamo`):** Rust `KvRouterConfig` expressing prefill overlap credits, active decode load, and host/disk cache hits in block-equivalent cost units over KV events or TTL prediction. ([config.rs](https://github.com/ai-dynamo/dynamo/blob/main/lib/kv-router/src/scheduling/config.rs))

[^13]: **Srivatsa et al., "Preble: Efficient Distributed Prompt Scheduling for LLM Serving":** Formulates distributed prefix caching as an Exploitation-vs-Exploration (E2) problem with dynamic prefix-tree replication across GPUs when hot prefixes saturate a replica. ([arXiv:2407.00023](https://arxiv.org/abs/2407.00023))

[^14]: **llm-d Blog, "Sticky Until Saturated: Token-Aware Routing in llm-d":** Details pairing prefix-cache affinity filtering with token-load scoring and a `load_override` escape hatch to prevent warm-pod saturation while sustaining 2x to 3x throughput over round-robin. ([Sticky Until Saturated](https://llm-d.ai/blog/sticky-until-saturated))

[^15]: **GAIE Model Server Metrics Protocol:** Defines the `/metrics` gauges polled by EPP (`vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:kv_cache_usage_perc`, `sglang:num_queue_reqs`, `sglang:token_usage`) alongside refresh and staleness intervals. ([GAIE Repository](https://github.com/kubernetes-sigs/gateway-api-inference-extension))

[^16]: **vLLM Internal Data-Parallel Load Balancer (vLLM 0.32.0 @ `5df63a7`):** `DPLBAsyncMPClient.get_core_engine_for_request` scores DP ranks using `waiting`, `running`, local in-flight scaling, and a linear KV-pressure penalty above 50% usage, fed by `DPCoordinator` updates capped at 100 ms intervals. ([core_client.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/core_client.py#L1642), [coordinator.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/coordinator.py#L154))

[^17]: **vLLM RFC #24256, "Add a cache hit threshold to handle Preemptions in PD-Disaggregation":** Filed by the `llm-d` team documenting decode-side preemption cascades and external routers' lack of post-handoff scheduling authority. ([vllm-project/vllm#24256](https://github.com/vllm-project/vllm/issues/24256))

[^18]: **llm-d Disaggregated Prefill/Decode Routing:** Dual-profile EPP scheduling (`pd-profile-handler` / `disagg-profile-handler`) injecting `x-prefiller-host-port` for `llm-d-routing-sidecar` orchestration over vLLM's `NixlConnector` with `InferencePool`-backed SSRF allowlisting. ([llm-d-inference-scheduler](https://github.com/llm-d/llm-d-inference-scheduler))

[^19]: **SGLang Disaggregated Serving and Model Gateway Rendezvous:** Dual-dispatch prefill/decode routing using `bootstrap_host`, `bootstrap_port`, and a per-request `u64` `bootstrap_room` identifier for Mooncake/NIXL KV transfer. ([sgl-model-gateway README](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/sgl-model-gateway/README.md))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
