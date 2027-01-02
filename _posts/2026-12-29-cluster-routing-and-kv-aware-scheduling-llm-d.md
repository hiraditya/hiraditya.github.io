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

Scale a vLLM deployment from one replica to eight behind a Kubernetes `Service` or an Envoy round-robin pool, point an agentic coding workload with 16K-token system prompts at it, and watch the telemetry. You expect eight times the throughput. Instead, p99 time to first token (TTFT) stretches into multi-second stalls, and every GPU recomputes identical prefix blocks. Nothing inside the engine broke. Layer 3 prefix caching works as designed. The failure sits one layer higher: a stateless L7 proxy treating stateful GPU replicas like interchangeable REST workers.

[Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}) marked Layer 5 as the odd box in the five-layer stack. L1 through L4 live inside one deployment and share memory or local IPC. L5 lives outside the engine, yet cannot route well without seeing Layer 2's queues and Layer 3's KV residency. Every modern LLM router (`llm-d`, SGLang Model Gateway, NVIDIA Dynamo) is a specific bet on how tightly to couple Layer 5 back into Layer 3 without breaking cluster load balance.

## Why L7 load balancers fail on LLM inference

Classic L7 proxies (Envoy `ROUND_ROBIN` and `LEAST_REQUEST`, NGINX `least_conn`, HAProxy) assume requests cost roughly the same work and backends are stateless. LLM serving breaks both.

First, request counts and open sockets ignore token length. A 64K-token repository-indexing prompt and a 100-token chat turn look identical to `LEAST_REQUEST`, even though their linear projection FLOPs differ by 640x and quadratic prefill attention differs by over five orders of magnitude. Connection-level balancing is coarser still. It decides once per TCP connection, so HTTP keep-alive pins every request on that connection to one backend. llm-d's multimodal benchmark saw exactly this with a Kubernetes Service at low concurrency, where keep-alive connections pinned traffic to a subset of replicas.[^1] [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}) traced the same per-connection decision one level down, in `NoSignalServer`'s `accept()` across API-server processes inside one vLLM instance.

Second, stateless routing fragments prefix caches across $$R$$ replicas. In a multi-turn session or tool loop where turn $$t+1$$ appends a short delta to turn $$t$$'s context, round-robin lands on the warm replica with probability:

$$P_{\text{hit}} = \frac{1}{R}$$

At $$R = 8$$, round-robin discards 87.5% of single-session locality on every turn. Shared prompts suffer a matching capacity collapse. If each replica holds $$C$$ distinct 16K-token prefixes alongside active decodes, affinity routing partitions prompts across the fleet for up to $$R \times C$$ cached prefixes. Round-robin feeds every replica the same hot slice, forcing all $$R$$ replicas to duplicate top prefixes while thrashing everything past rank $$C$$. Effective cluster cache capacity shrinks from $$R \times C$$ toward $$C$$.

Published cluster numbers show the cost. The `llm-d` team measured precise prefix-cache-aware scheduling at 57x lower P90 TTFT than approximate prefix scheduling and over 170x lower than random scheduling, with about 2x the throughput of cache-blind schedulers. A later llm-d benchmark of multi-turn multimodal sessions against a Kubernetes Service baseline reported up to an 89.7% prefix-cache hit rate and 3.9x to 5.5x lower tail TTFT, using approximate rather than precise prefix tracking.[^1] LMSYS reported up to 1.9x higher throughput and 3.8x higher hit rates with SGLang's cache-aware router.[^2] Those are not kernel speedups. They come from stopping L5 from invalidating L3.

Third, L7 proxies cannot see KV occupancy or queue depth. Admitting one more 32K-token prompt onto a replica at 94% KV usage does not merely add queue wait. As [Part 3]({% post_url 2026-12-28-vllm-v1-scheduler-token-budgets-and-chunked-prefill %}) traced inside `Scheduler.schedule()`, when Layer 3 runs out of free blocks mid-generation, Layer 2 preempts a running decode sequence and discards its blocks for full recomputation later. Counting HTTP sockets gives zero warning of a preemption cliff.

## Reaching back into Layer 3: ZMQ KV events vs. approximate Radix trees

Once L5 needs L3's residency state, serving stacks split into two architectures: **engine-published ground-truth KV events** (`vLLM` with `llm-d` or NVIDIA Dynamo) and **in-router approximate prefix trees** (`SGLang Model Gateway`, plus the approximate prefix mode of llm-d's router).

```mermaid
flowchart TB
    Client["Client HTTP / gRPC Request"]

    subgraph K8S["Path A: Kubernetes Gateway + llm-d (Precise KV Events)"]
        direction TB
        Envoy["L7 Gateway Proxy (Envoy)"]
        EPP["L5 Endpoint Picker (EPP) via ext-proc gRPC"]
        Pipe["Filter-Score-Pick: prefix-cache, queue, kv-usage"]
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

In `vllm/v1/core/block_pool.py`, `BlockPool` queues block mutations and `Scheduler.update_from_output` flushes them per step when `--kv-events-config` is set.[^3] The wire structs and publisher live in `vllm/distributed/kv_events.py`.[^3][^4] Each `KVEventBatch` carries the step's timestamp, a list of three kinds of tagged `msgspec.Struct` events, and the publishing DP rank:

- `BlockStored`: emitted when newly computed full blocks enter the cache, carrying `block_hashes`, `parent_block_hash`, `token_ids`, `block_size`, and optional metadata (`lora_name`, storage `medium` such as `GPU`, `CPU`, or `STORAGE`, and the extra keys that went into each hash). `parent_block_hash` matters because automatic prefix caching chains each block hash from its parent, tokens, and LoRA/multimodal extra keys ([Part 4]({% post_url 2026-12-29-kv-cache-ledger-and-cache-kinds-as-types %})), letting an external indexer reconstruct prefix trees.[^5]
- `BlockRemoved`: emitted with evicted `block_hashes` when `BlockPool` reclaims unreferenced blocks from the head of its free queue, where the least recently used block sits.
- `AllBlocksCleared`: emitted on `reset_prefix_cache()`.

The batch encodes as a positional `array_like` msgpack array and each event as a tagged map, all with `gc=False`. That avoids JSON overhead and GC pauses inside `EngineCore`. `ZmqEventPublisher` runs socket I/O on a background thread, so a slow subscriber does not stall GPU steps. The step itself can block only if the publisher's 100,000-entry event queue fills.[^3]

ZeroMQ `PUB`/`SUB` is lossy by design. If a router restarts or hits its high-water mark, `PUB` drops frames silently, and a lost `BlockRemoved` leaves a phantom prefix pinned in the router indefinitely. `ZmqEventPublisher` narrows that window by attaching a monotonic sequence number to every `KVEventBatch`, retaining a rolling deque of `buffer_steps` batches (default `10,000`), and serving an optional ZMQ `ROUTER` socket at `replay_endpoint`.[^4] On a sequence gap, the subscriber sends the first missing sequence number, as an 8-byte big-endian integer, to `replay_endpoint`. The publisher streams back every buffered batch from that point on, then an end-of-sequence marker.

```python
# Minimal subscriber for vLLM's KV-event wire format @ 5df63a7
# (structs in vllm/distributed/kv_events.py; modeled on
# examples/features/kv_events/kv_events_subscriber.py).
import msgspec
import zmq

BlockHash = int | bytes  # int by default (VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1)


# 1. Events are tagged structs that encode as maps with a "type" key. Fields
#    not declared here (extra_keys, group_idx, lora_id, ...) are skipped.
class KVCacheEvent(msgspec.Struct, omit_defaults=True, gc=False, tag=True):
    pass


class BlockStored(KVCacheEvent):
    block_hashes: list[BlockHash]
    parent_block_hash: BlockHash | None
    token_ids: list[int]
    block_size: int
    medium: str | None = None
    lora_name: str | None = None


class BlockRemoved(KVCacheEvent):
    block_hashes: list[BlockHash]
    medium: str | None = None


class AllBlocksCleared(KVCacheEvent):
    pass


# 2. Only the batch is array_like: it encodes positionally as
#    [ts, events, data_parallel_rank], and the publisher stamps the DP rank.
class KVEventBatch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list[BlockStored | BlockRemoved | AllBlocksCleared]
    data_parallel_rank: int | None = None


END_SEQ = (-1).to_bytes(8, "big", signed=True)


def consume_events(pub_addr: str, replay_addr: str, topic: bytes = b"") -> None:
    # 3. topic must match KVEventsConfig.topic (empty by default). DP rank r
    #    publishes on the configured port + r, so subscribe once per rank.
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.connect(pub_addr)
    sub.setsockopt(zmq.SUBSCRIBE, topic)

    # 4. DEALER, not REQ: the ROUTER answers one request with one message per
    #    buffered batch, [b"", topic, seq, payload], then an END_SEQ marker.
    #    A REQ socket would accept only the first of them.
    replay = ctx.socket(zmq.DEALER)
    replay.connect(replay_addr)
    decoder = msgspec.msgpack.Decoder(type=KVEventBatch)
    last_seq = -1

    while True:
        # 5. Multipart framing: [topic, 8-byte big-endian seq, msgpack payload].
        _topic, seq_bytes, payload = sub.recv_multipart()
        seq = int.from_bytes(seq_bytes, "big")
        if last_seq >= 0 and seq > last_seq + 1:
            # 6. Ask for every buffered batch from the first missing one on.
            replay.send_multipart([b"", (last_seq + 1).to_bytes(8, "big")])
            while replay.poll(timeout=200):
                _, _, r_seq, r_payload = replay.recv_multipart()
                if r_seq == END_SEQ:
                    break
                if last_seq < int.from_bytes(r_seq, "big") < seq:
                    _apply_batch(decoder.decode(r_payload))
        _apply_batch(decoder.decode(payload))
        last_seq = seq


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

On Kubernetes, `llm-d` builds Layer 5 atop the SIG-Network **Gateway API Inference Extension (GAIE)**, splitting HTTP/TLS transport from scheduling.[^6] An Envoy gateway (Envoy Gateway, Istio, kgateway, or GKE Gateway) matches routes against an `InferencePool` CRD, pauses inside its **External Processing (`ext-proc`)** gRPC filter, and streams headers and body chunks to the **Endpoint Picker (EPP)**. The EPP now lives in llm-d's router repository, `llm-d/llm-d-router`, renamed from `llm-d-inference-scheduler`.[^6][^7]

Inside the EPP, scheduling runs a **Filter-Score-Pick** pipeline: filters drop unhealthy pods or role/LoRA mismatches; scorers map each candidate onto $$[0, 1]$$ for prefix locality (`prefix-cache-scorer`, fed by an approximate or a precise producer plugin), queue depth (`queue-scorer`), and KV occupancy (`kv-cache-utilization-scorer`); pickers select the winning pod.[^7][^8] The EPP returns that `ip:port` in both `x-gateway-destination-endpoint` and Envoy dynamic metadata. The `InferencePool`'s `endpointPickerRef.failureMode` decides what happens if the EPP goes down: `FailOpen`, or the default `FailClose`.[^6]

`llm-d` offers two prefix modes with a sharp operational split:

- **Approximate (`approx-prefix-cache-producer` + `prefix-cache-scorer`):** Tracks hashed prompt blocks locally from past routing decisions in a per-pod LRU index. Zero ZMQ plumbing, and by default a tokenizer-free estimate instead of a real tokenizer, but blind to GPU evictions and tiered CPU/storage offloading.[^7]
- **Precise (`precise-prefix-cache-producer` + `prefix-cache-scorer`):** Consumes vLLM's ZMQ `KVEvents` into the router's KV-block index (`kvcache.Indexer` over a `kvblock.Index`), weighting hits by tier: GPU, CPU, and storage. This pairing replaced the `precise-prefix-cache-scorer` plugin, which llm-d-router removed on 2026-09-15, and the indexer itself moved into llm-d-router from `llm-d-kv-cache`.[^7][^9] Querying that index requires rendering the chat template and tokenizing inside Layer 5, which llm-d does by calling vLLM's `/render` endpoints.

I hate hidden coupling across deployment boundaries, and router-side tokenization is a trap. Hoisting L1 tokenization into L5 means a one-token skew in tokenizer version or Jinja chat template shifts every downstream token index. Rendering on the pool's own vLLM servers avoids the skew, but a separate render service or EPP sidecar on a different image brings it back. Because block hashes chain from block 0 (`hash(parent_hash, block_tokens)`), one offset at token 3 invalidates every hash through token 16,384. Nothing errors. Your precise router silently scores 0% hits while tokenizing prompts twice. Pin router and pod tokenizers to one immutable model digest, and alert on divergence between predicted hits and vLLM's `vllm:prefix_cache_hits` counter.

### SGLang Model Gateway: approximate Radix trees on the data plane

SGLang makes the opposite cut with **`sgl-model-gateway`**, written in Rust, whose Python launcher still ships as the `sglang-router` package.[^10] It sits inline on the HTTP/gRPC data plane and maintains a per-worker **approximate Radix tree** mirroring `RadixAttention`, with no Envoy `ext-proc` hop and no ZMQ event feed required by default.[^2][^10][^11]

Requests hit `cache_aware.rs` and cross two gates:

1. **Cluster imbalance gate:** Using active request counts across healthy workers ($$L_{\max} = \max_r L_r$$, $$L_{\min} = \min_r L_r$$), imbalance trips only when *both* an absolute and a relative threshold fire:

$$(L_{\max} - L_{\min}) > \text{balance\_abs\_threshold} \quad \land \quad L_{\max} > L_{\min} \times \text{balance\_rel\_threshold}$$

The logical AND blocks two false positives: at low load ($$L_{\min} = 1, L_{\max} = 2$$) the 2x ratio would break affinity over one request without the absolute floor, while at high load ($$L_{\min} = 200, L_{\max} = 233$$) the relative multiplier ignores noise. When both trip, the router skips the radix tree and picks the least-loaded worker.[^10]

2. **Radix prefix gate:** When balanced, the gateway matches the prompt against each worker's approximate tree to get $$m = \text{matched\_chars} / \text{total\_chars}$$. The policy at the pin matches raw characters only, even in gRPC mode, where [Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}) noted the gateway tokenizes locally. Above `cache_threshold` (default `0.3` from the CLI and Python launcher), it pins to the highest-match worker; otherwise it picks the least-loaded worker, breaking ties at random. A background loop prunes stale branches every `eviction_interval_secs` under `max_tree_size`.[^10]

Keeping the tree inline in Rust buys real simplicity: no ZMQ replay buffers, no `ext-proc` hop, and an in-process decision. The price is eviction drift during heavy decode bursts. (SGLang engines can also publish `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` over ZMQ via `--kv-events-config` when fronted by `llm-d` or Dynamo.)[^10]

| Architectural Axis | `llm-d` EPP (Precise Mode) | SGLang Model Gateway (Default) | NVIDIA Dynamo KV Router |
|---|---|---|---|
| Data-plane placement | Side-channel behind Envoy via `ext-proc` gRPC | Inline Rust HTTP/gRPC proxy | Inline Rust frontend or EPP plugin |
| L3 state source | Live ZMQ `KVEventBatch` (`BlockStored` / `BlockRemoved`) | In-router approximate Radix tree (LRU eviction) | Live KV events (ZMQ/NATS), optional TTL fallback |
| Router-side tokenization | Required (must match pod tokenizer and template) | Optional (raw text in HTTP; tokenizer in gRPC) | Required for block hashing |
| Load / pressure signal | Scraped `/metrics` (`waiting`, `kv_cache_usage_perc`) in the built-in default; current guides count in-flight load inside the EPP | Local active request tracking | Active prefill + decode block-equivalent cost |
| Hotspot override | Weighted composite score or the affinity filter's saturation override | Hard two-threshold gate (`balance_abs` AND `balance_rel`) | Overlap-credit decay with load + temperature |
| Primary failure mode | Tokenizer skew, ZMQ/scrape lag, `ext-proc` hop | Approximate tree drift under GPU eviction | Cost-model weight drift; no network-topology term in the cost model (topology-aware KV transfer is experimental)[^12] |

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

Test the weights built into llm-d's router when no configuration is given, `3:2:2` (`w_prefix = 3`, `w_queue = 2`, `w_kv = 2`), on our 16,384-token prefix plus 2,048-token suffix hotspot. llm-d's guides have since moved on, and its own writing calls these weights, plus a `no-hit-lru-scorer`, the "legacy blend".[^8]

- Warm Replica 0 gets $$h = 16{,}384 / 18{,}432 = 0.889$$, so $$w_{\text{prefix}} \cdot h = 2.667$$.
- Even with 300 queued requests ($$Q(0) \to 0$$), idle Replica 1 ($$Q(1) = 1.0$$) gains at most $$w_{\text{queue}} = 2.0$$.
- Replica 0 still wins by $$+0.667$$ unless its KV usage exceeds Replica 1's by over $$0.667 / 2.0 = 33.3$$ percentage points.

In steady state, every warm replica keeps its LRU pool near HBM capacity, so a 33-point KV gap rarely exists. `3:2:2` collapses into pure prefix affinity under a hot prompt.

Naive queue scorers add a second trap: linear clamping. With $$Q(r) = \max(0, 1 - q_r / q_{\text{cap}})$$ at `q_cap = 8`, a queue of 8 looks identical to a queue of 400; once two replicas pass the cap, the queue term loses all gradient. Hyperbolic decay $$Q(r) = 1 / (1 + q_r)$$ or cluster min-max normalization keeps the slope alive at every depth.

To guarantee **automatic hotspot replication** (scaling a hot prefix onto a second replica while keeping tail prefixes partitioned, the Exploration-vs-Exploitation rule Preble formalized in its E2 tree-replication scheduler[^13]), a composite scorer must enforce:

$$w_{\text{queue}} > w_{\text{prefix}} \cdot h_{\max}$$

Otherwise you need an explicit escape hatch, which is why SGLang puts its hard imbalance gate ahead of the radix tree and why `llm-d`'s "Sticky Until Saturated" work added a saturation override to its `prefix-cache-affinity-filter`. Cold endpoints rejoin the candidate set once the warm endpoint's uncached token backlog passes a threshold derived from calibrated prefill throughput and a TTFT budget (`peakPrefillThroughput` times `maxTTFTPenaltyMs`).[^14] Flip the weights to `(2.5, 3.0, 1.5)` with $$Q(r) = 1 / (1 + q_r)$$. At equal KV usage, an idle replica beats warm Replica 0 once:

$$3.0 \cdot \left(1 - \frac{1}{1 + q_0}\right) > 2.5 \times 0.889 = 2.222 \implies q_0 > 2.86$$

At three prefills in flight on Replica 0, request 4 spills onto Replica 1, which pays one miss, emits `BlockStored`, and splits the hot prefix cleanly while Replicas 2 through 7 cache the tail.

### Stale-index drift and scrape lag

Even tuned weights see the past through two delay lines:

1. **KV-event lag:** Between `BlockPool` evicting a block and the EPP applying `BlockRemoved`, the event waits for step end, ZMQ serialization, and network transit. Under churn, 500 ms of lag creates **false hits**: the router dispatches expecting a 64 ms suffix prefill and lands a 576 ms miss that stalls every request behind it.
2. **Metrics scrape lag:** EPP polls `/metrics` (`vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`) every `--refresh-metrics-interval` (default 50 ms), and treats data older than `--metrics-staleness-threshold` (default 2 s) as stale.[^15] Between scrapes, a burst of 10 identical prompts all see `waiting = 0` and herd onto one warm pod. Worse, [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}) showed that the API server's event loop also runs the per-token output path and the Prometheus bookkeeping, and that heavy streaming saturates it. `/metrics` is mounted on that same server, so a saturated loop can delay scrapes past the staleness threshold.[^15]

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
            #    when BOTH absolute and relative load gaps exceed thresholds. A low
            #    match falls back to the least-loaded worker, as the code at the pin does.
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
                    chosen = min(range(cfg.num_replicas), key=lambda r: (pload[r], inflight[r], r))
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
| SGLang Thresholded (approx. tree) | 90.1% | 2.8% | 7 | 243.8 ms | 82.2 ms | 1,252.9 ms | 106.3x | 542 / 428 |
| Composite `(2.5, 3.0, 1.5)` + 500 ms lag | 89.0% | 1.6% | 17 | 374.5 ms | 127.5 ms | 2,387.4 ms | 69.2x | 664 / 327 |

### Simulated mean TTFT and max queue across load regimes

| Arrival Rate | Round-Robin | DP Load-Only | Pure Prefix | Composite `(3, 2, 2)` | Composite `(2.5, 3, 1.5)` | SGLang Thresholded |
|---|---:|---:|---:|---:|---:|---:|
| 24 req/s (below RR ~28 req/s wall) | 810.4 ms (Q=21) | 511.0 ms (Q=5) | 123.1 ms (Q=8) | 135.1 ms (Q=10) | 95.1 ms (Q=3) | 107.9 ms (Q=4) |
| 36 req/s (past RR wall) | 12,128.4 ms (Q=108) | 12,430.5 ms (Q=101) | 564.0 ms (Q=45) | 982.1 ms (Q=74) | 121.8 ms (Q=4) | 139.7 ms (Q=5) |
| 48 req/s (past 1-replica hotspot) | 25,927.2 ms (Q=209) | 26,627.8 ms (Q=220) | 5,273.1 ms (Q=382) | 5,278.2 ms (Q=382) | 205.7 ms (Q=10) | 243.8 ms (Q=7) |

Four results stand out from the trace:

- **Prefix-blind load balancing buys zero throughput.** At 24 req/s, `DP Load-Only` cuts queue variance relative to Round-Robin (511 ms vs. 810 ms). Past 29 req/s, both hit the same 62.9% cache wall and collapse together.
- **Mis-weighted composite scoring reproduces the thundering herd.** At 36 req/s, `Composite (3, 2, 2)` actually trails `Pure Prefix Affinity` (982 ms vs. 564 ms, `MaxQ = 74` vs. `45`) because it routes cold prefixes onto low-KV replicas while still trapping Prefix 0 on Replica 0. At 48 req/s, both stall p99 at 28.7 s with 382 requests queued.
- **Flipping the weight inequality triggers automatic replication.** Switching to `(2.5, 3.0, 1.5)` gives up 4.1 points of hit rate at 48 req/s so Prefix 0 spills onto a second replica. `MaxQ` drops 38x (382 to 10), mean TTFT drops 25.6x against Pure Prefix (5,273 ms to 206 ms), and p99 drops 22x (28.7 s to 1.3 s).
- **Approximate trees and event lag show up directly in false hits.** SGLang's thresholded policy holds `MaxQ = 7` and edges out the composite scorer's p99 (1,253 ms vs. 1,302 ms) with zero ZMQ events, paying 2.8% eviction drift. Adding 500 ms of ZMQ lag to the composite scorer multiplies false hits about 10.5x (0.15% to 1.58% before the table's rounding) and nearly doubles mean and p99 TTFT.

## Internal DP coordinator vs. external L5 routing

Teams often pass `--data-parallel-size 8` to vLLM and assume internal DP balancing solves cluster routing. It does not.

Under internal DP balancing, vLLM spawns `DPCoordinator` (`vllm/v1/engine/coordinator.py`) and gives each API server a `DPLBAsyncMPClient` (`vllm/v1/engine/core_client.py`).[^16] As [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}) verified at `5df63a7`, `DPLBAsyncMPClient.get_core_engine_for_request` scores each DP rank solely on queue counts and KV pressure: the larger of the coordinator's latest `waiting + running` count or this client's local in-flight count multiplied by the API server count, plus a waiting penalty scaling linearly from `0` at 50% KV usage to `3 * waiting` at 100%, refreshed no faster than `min_stats_update_interval_ms = 100`.[^16] It has zero visibility into block hashes. That is the `DP Load-Only` row above.

`DPCoordinator` has two jobs. It publishes those queue stats for internal and hybrid load balancing, and for Mixture-of-Experts (MoE) models with DP > 1 it also runs request "waves" that keep every DP rank stepping together. An idle MoE rank executes a dummy batch so its peers' expert-layer collectives still have a partner. In external LB mode a dense model needs no coordinator at all, but an MoE model keeps it for the waves.[^16]

So the deployment rule is straightforward:

- On **dense models** or independent replicas, do not hide eight replicas behind internal DP balancing on prefix-heavy traffic. Expose each replica (or use external LB mode) so Layer 5 (`llm-d`, SGLang Model Gateway, or Dynamo) routes with prefix visibility.
- On **MoE with DP > 1**, keep `DPCoordinator` for wave synchronization, but run external or hybrid LB mode (`--data-parallel-external-lb` or `--data-parallel-hybrid-lb`) so Layer 5 targets individual DP ranks. Each rank's events carry the `data_parallel_rank` that `ZmqEventPublisher` stamps on every batch, and each rank publishes on its own port.[^3] Otherwise, L5 routes to a pod and `DPLBAsyncMPClient` immediately scrambles your prefix affinity across its eight ranks.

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
    E->>E: Run decode profile, decider, then prefill profile
    E->>RS: Forward req with x-llm-d-prefiller-host-port header
    RS->>P: Prefill req (max_tokens=1 + kv_transfer_params)
    P-->>RS: Prefill done + kv_transfer_params
    RS->>D: Forward req + kv_transfer_params
    D->>P: Pull KV blocks over NIXL RDMA (HBM to HBM)
    D-->>C: Stream decode SSE tokens through sidecar and Envoy
```

### `llm-d`: decode-anchored routing sidecar

Envoy is a single-upstream L7 proxy; it cannot natively fan one request out to two backends and stitch them together. `llm-d`'s `disagg-profile-handler` runs **two scoring profiles inside one `ext-proc` RPC**. It replaced `pd-profile-handler`, which llm-d-router removed on 2026-08-25. The decode profile runs first and picks a decode pod. A decider plugin then asks whether the request needs a remote prefill at all. `prefix-based-pd-decider` says yes only when the prompt's uncached suffix on the chosen decode pod reaches `nonCachedTokens`, and at its default of 0 it never disaggregates. llm-d's P/D guide uses `always-disagg-pd-decider` instead. Only then does the prefill profile pick a prefill pod. In that guide the prefill profile applies `prefill-filter`, `prefix-cache-affinity-filter`, and `token-load-scorer`, and the decode profile applies `decode-filter` and `active-request-scorer`.[^7][^18]

The EPP puts the **decode pod** in `x-gateway-destination-endpoint` and the **prefill pod** in `x-llm-d-prefiller-host-port`. That header replaced `x-prefiller-host-port` on 2026-10-08, and the EPP still sends the old name during rolling upgrades.[^18] Envoy delivers the request to the decode pod's routing sidecar, **`pd-sidecar`**, whose code lives in `pkg/sidecar` and `cmd/pd-sidecar` of llm-d-router. The standalone `llm-d-routing-sidecar` repository is archived.[^18] With `--enable-ssrf-protection` on, the sidecar first checks the prefill target against an allowlist built from `InferencePool` resources. The flag is off by default, and llm-d's P/D guide turns it on. The sidecar then sends the prefill pod a `max_tokens=1` request carrying `kv_transfer_params` for `NixlConnector`, captures the KV transfer parameters from the response, and hands the original request plus those parameters to the local vLLM, which pulls the KV blocks over RDMA and streams tokens.

### SGLang Model Gateway: dual-dispatch `bootstrap_room`

In `--pd-disaggregation` mode, `sgl-model-gateway` eliminates the per-pod sidecar because Rust owns the HTTP data plane directly.[^10][^19] The gateway selects a prefill worker and a decode worker with separate policies (the README's example pairs `--prefill-policy cache_aware` with `--decode-policy power_of_two`), generates a random `u64` **`bootstrap_room`** ID, injects `(bootstrap_host, bootstrap_port, bootstrap_room)` into the payload, and dispatches to **both** workers concurrently.[^19] The decode worker (`--disaggregation-mode=decode`) handshakes with the prefill worker's bootstrap listener using `bootstrap_room` to pull KV pages over Mooncake or NIXL while streaming tokens back through the gateway.

The trade-off is clean. `llm-d`'s sidecar leaves Envoy stock so Kubernetes Gateway API handles TLS, retries, and multi-tenancy unchanged, at the cost of a serial proxy hop inside every decode pod and SSRF allowlist management. SGLang's dual-dispatch gateway deletes that hop and overlaps decode admission with prefill dispatch, at the cost of holding paired upstream state inside a custom proxy. Neither recovers post-handoff authority once a decode scheduler preempts.[^17]

## Picking a Layer 5 architecture

Four operational rules separate a cluster router that scales linearly from one that stalls under skew:

1. **Match state precision to cache churn and tiering.** On homogeneous HBM-only pools with moderate churn, approximate prefix tracking (`sgl-model-gateway`, or llm-d's `approx-prefix-cache-producer`) skips ZMQ plumbing and tokenizer drift, and in the simulation above the SGLang-style policy came in slightly under the composite scorer's p99 at 48 req/s. Switch to ZMQ `KVEvents` and llm-d's `precise-prefix-cache-producer` once you add CPU/NVMe/filesystem KV offloading, rapid eviction churn, or MoE DP ranks.
2. **Enforce the spillover inequality before production.** Never ship a composite scorer with `w_prefix * h_max >= w_queue` without a hard saturation override (`balance_abs` + `balance_rel`, or llm-d's TTFT-budget saturation override). Stress-test with one shared prompt exceeding one replica's suffix-prefill ceiling.
3. **Pin tokenizer parity across L1 and L5.** Any router that tokenizes (`llm-d` precise mode, Dynamo KV router, SGLang gRPC gateway) has hoisted part of L1 into L5. Pin tokenizer files and chat templates across router and engine images to one digest, and alert on predicted-vs-actual prefix hit divergence.
4. **Keep internal DP balancing out of Layer 5's path.** Route directly to the DP rank whose `BlockPool` owns the blocks instead of letting `DPLBAsyncMPClient` scramble affinity inside the pod.

Layer 5 cannot invent GPU FLOPs. It decides whether eight replicas behave like one 8x-larger cache feeding eight balanced prefill engines, or eight duplicate copies of the same hot prompt queuing behind stale metrics.

## References

[^1]: **llm-d Blog, "KV-Cache Wins You Can See" and "Benchmarking Multi-Turn Multimodal Serving in llm-d":** The first measured precise prefix-cache-aware scheduling at a 0.542 s P90 TTFT, 57x faster than approximate scheduling and over 170x faster than random scheduling, with over double the throughput of cache-blind configurations. The second compared llm-d's router, using approximate prefix tracking, against a Kubernetes Service on multi-turn multimodal sessions. It reported up to an 89.7% prefix-cache hit rate and 3.9x to 5.5x lower tail TTFT, and it found that keep-alive connections pinned the Service's traffic to a subset of replicas at low concurrency. ([KV-Cache Wins You Can See](https://llm-d.ai/blog/kvcache-wins-you-can-see), [Benchmarking Multi-Turn Multimodal Serving](https://llm-d.ai/blog/agentic-multimodal-benchmark-llm-d))

[^2]: **LMSYS Blog, "SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs":** Introduces SGLang's cache-aware load balancer backed by approximate per-worker radix trees, reporting up to 1.9x throughput improvement and 3.8x higher cache hit rate over naive routing. ([LMSYS Blog](https://lmsys.org/blog/2024-12-04-sglang-v0-4/))

[^3]: **vLLM KV event emission and ZMQ publisher (vLLM 0.32.0 @ `5df63a7`):** `BlockPool` queues `BlockStored`, `BlockRemoved`, and `AllBlocksCleared` events and evicts from the LRU head of its free queue. `Scheduler.update_from_output` flushes the events per step. `EventBatch` is the only `array_like` struct and carries `data_parallel_rank`, which `ZmqEventPublisher.publish` stamps before queueing the batch on a bounded queue for its background PUB thread. Each DP rank offsets the endpoint port by its rank. ([block_pool.py#L191](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/block_pool.py#L191), [block_pool.py#L681](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/block_pool.py#L681), [kv_cache_utils.py#L257](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_utils.py#L257), [scheduler.py#L2371](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py#L2371), [kv_events.py#L31](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_events.py#L31), [kv_events.py#L306](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_events.py#L306), [kv_events.py#L393](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_events.py#L393), [kv_events.py#L530](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_events.py#L530))

[^4]: **vLLM KV event configuration, replay protocol, and example subscriber @ `5df63a7`:** `KVEventsConfig` defaults (`buffer_steps` 10,000, `max_queue_size` 100,000, an empty `topic`), the replay `ROUTER` that streams every buffered batch from the requested sequence number and then an `END_SEQ` marker, and vLLM's example subscriber. ([config/kv_events.py#L31](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/kv_events.py#L31), [kv_events.py#L509](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_events.py#L509), [kv_events_subscriber.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/examples/features/kv_events/kv_events_subscriber.py))

[^5]: **vLLM Docs (v0.32.0), "Automatic Prefix Caching" design:** Explains chained block hashing combining the parent block hash, token IDs, and extra hashes such as LoRA IDs, multimodal input hashes, and cache salts. ([vLLM prefix caching design](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/))

[^6]: **Kubernetes SIG-Network, "Gateway API Inference Extension" @ `d9fe48d`:** `InferencePool` with `endpointPickerRef.failureMode` (`FailOpen` or the default `FailClose`), Envoy `ext-proc` integration, and the EPP protocol's `x-gateway-destination-endpoint` header plus `envoy.lb` dynamic metadata. The README points to `llm-d/llm-d-router` as the EPP's home. ([GAIE Docs](https://gateway-api-inference-extension.sigs.k8s.io/), [README.md#L18](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/d9fe48d4f357e167a18f0f8de62fc14dbcb224a4/README.md#L18), [inferencepool_types.go#L173](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/d9fe48d4f357e167a18f0f8de62fc14dbcb224a4/api/v1/inferencepool_types.go#L173), [EPP protocol#L52](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/d9fe48d4f357e167a18f0f8de62fc14dbcb224a4/docs/proposals/004-endpoint-picker-protocol/README.md#L52))

[^7]: **llm-d Router (`llm-d/llm-d-router`, formerly `llm-d-inference-scheduler`) @ `f57d82e`:** Houses the EPP's Filter-Score-Pick pipeline (scores in [0, 1]), the scorer and producer plugins (`prefix-cache-scorer`, `queue-scorer`, `kv-cache-utilization-scorer`, `approx-prefix-cache-producer` with its per-pod LRU index and tokenizer-free default, `precise-prefix-cache-producer`), the disaggregation handlers, and the routing sidecar. The release notes record the removal of `precise-prefix-cache-scorer` on 2026-09-15. ([GitHub](https://github.com/llm-d/llm-d-router), [plugins.go#L68](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/framework/interface/scheduling/plugins.go#L68), [prefix plugin.go#L63](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/framework/plugins/scheduling/scorer/prefix/plugin.go#L63), [approximate-prefix README#L13](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/README.md#L13), [precise producer.go#L56](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/framework/plugins/requesthandling/dataproducer/preciseprefixcache/producer.go#L56), [RELEASE-NOTES.md#L270](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/RELEASE-NOTES.md#L270))

[^8]: **llm-d Router built-in scheduling defaults and the "legacy blend":** With no configuration, the EPP weights `queue-scorer` 2, `kv-cache-utilization-scorer` 2, and `prefix-cache-scorer` 3. The "Sticky Until Saturated" post calls these weights, plus a `no-hit-lru-scorer` at 2, the legacy blend, since superseded as the default in llm-d's guides. ([defaults.go#L73](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/config/loader/defaults.go#L73), [Sticky Until Saturated](https://llm-d.ai/blog/sticky-until-saturated-token-aware-routing))

[^9]: **llm-d KV-block index:** The `kvcache`, `kvblock`, and `kvevents` libraries moved from `llm-d/llm-d-kv-cache` to llm-d-router. `kvcache.Indexer` over a `kvblock.Index` consumes engine ZMQ KV events and weights hits by tier (GPU 1.0, CPU 0.8, storage 0.6). llm-d's Token Producer renders and tokenizes through vLLM's `/render` endpoints. ([llm-d-kv-cache README.md#L8](https://github.com/llm-d/llm-d-kv-cache/blob/402f823f66a05d7377a3cb3a8efacce17b4c8e84/README.md#L8), [indexer.go#L51](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/kvcache/indexer.go#L51), [backend.go#L48](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/kvcache/backend.go#L48), [kv-indexer.md#L126](https://github.com/llm-d/llm-d/blob/d0a0eb7c9ef2693cb1e5b60f5dc2b0a610d4882c/docs/architecture/kv-management/kv-indexer.md#L126))

[^10]: **SGLang Model Gateway (SGLang 0.5.22 @ `baa9bef`):** Rust data-plane router implementing `cache_aware` load balancing. The imbalance gate needs both thresholds, the match rate counts characters, and a low match falls back to the least-loaded worker. CLI and Python-launcher defaults are `cache_threshold` 0.3, `balance_abs_threshold` 64, and `balance_rel_threshold` 1.5. Also covers gRPC local tokenization, P/D disaggregation routing, and SGLang's `--kv-events-config` publisher flag. ([sgl-model-gateway README](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/sgl-model-gateway/README.md), [cache_aware.rs#L410](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/sgl-model-gateway/src/policies/cache_aware.rs#L410), [cache_aware.rs#L452](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/sgl-model-gateway/src/policies/cache_aware.rs#L452), [main.rs#L154](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/sgl-model-gateway/src/main.rs#L154), [router_args.py#L59](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/sgl-model-gateway/bindings/python/src/sglang_router/router_args.py#L59), [observability.py#L144](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/arg_groups/fields/observability.py#L144))

[^11]: **Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," NeurIPS 2024:** Introduces RadixAttention for prefix-tree KV cache management inside SGLang workers. ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104))

[^12]: **NVIDIA Dynamo KV Router (`ai-dynamo/dynamo` @ `7b4efaa`):** Rust `KvRouterConfig` expressing prefill overlap credits with load-dependent decay, active decode load, host and disk cache hits, and router temperature in block-equivalent cost units over KV events or TTL prediction. The cost model has no topology term. A separate, experimental topology-aware KV transfer feature constrains decode selection after the prefill pick. ([config.rs#L460](https://github.com/ai-dynamo/dynamo/blob/7b4efaa0a3de799c1b1f5cb791e22770ca585793/lib/router/kv-router/src/scheduling/config.rs#L460), [topology-aware-kv-transfer.md](https://github.com/ai-dynamo/dynamo/blob/7b4efaa0a3de799c1b1f5cb791e22770ca585793/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/topology-aware-kv-transfer.md))

[^13]: **Srivatsa et al., "Preble: Efficient Distributed Prompt Scheduling for LLM Serving":** Formulates distributed prefix caching as an Exploitation-vs-Exploration (E2) problem with dynamic prefix-tree replication across GPUs when hot prefixes saturate a replica. ([arXiv:2407.00023](https://arxiv.org/abs/2407.00023))

[^14]: **llm-d Blog, "Sticky Until Saturated: Token-Aware Routing in llm-d":** Pairs `prefix-cache-affinity-filter` with token-load scoring. The filter's saturation override readmits cold endpoints, with its threshold derived from a calibrated `peakPrefillThroughput` and a `maxTTFTPenaltyMs` budget. The matched configurations sustain 2x to 3x the throughput of Kubernetes Service round-robin on prefill-bound workloads. ([Sticky Until Saturated](https://llm-d.ai/blog/sticky-until-saturated-token-aware-routing))

[^15]: **GAIE Model Server Metrics Protocol, llm-d Router metrics flags, and vLLM's `/metrics` mount:** The protocol defines the gauges polled by the EPP (`vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:kv_cache_usage_perc`, `sglang:num_queue_reqs`, `sglang:token_usage`). The router's `--refresh-metrics-interval` defaults to 50 ms and `--metrics-staleness-threshold` to 2 s. vLLM mounts `/metrics` on the API server's FastAPI app. ([003-model-server-protocol#L30](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/d9fe48d4f357e167a18f0f8de62fc14dbcb224a4/docs/proposals/003-model-server-protocol/README.md#L30), [options.go#L238](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/server/options.go#L238), [engine/config.go#L48](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/engine/config.go#L48), [architecture.md#L485](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/docs/architecture.md#L485), [metrics.py#L77](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/entrypoints/serve/instrumentator/metrics.py#L77))

[^16]: **vLLM internal data-parallel load balancer and coordinator (vLLM 0.32.0 @ `5df63a7`):** `DPLBAsyncMPClient.get_core_engine_for_request` scores DP ranks using `waiting`, `running`, local in-flight scaling, and a linear KV-pressure penalty above 50% usage, fed by `DPCoordinator` updates capped at 100 ms intervals. `needs_dp_coordinator` requires the coordinator for MoE models with DP > 1 and for internal or hybrid load balancing, and an idle DP rank runs a dummy batch. ([core_client.py#L1642](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/core_client.py#L1642), [coordinator.py#L154](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/coordinator.py#L154), [vllm.py#L843](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/vllm.py#L843), [core.py#L2363](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/core.py#L2363))

[^17]: **vLLM RFC #24256, "[RFC]: Add a cache hit threshold to handle Preemptions in PD-Disaggregation and enable lightweight powerful P/D implementations":** Motivated by llm-d field tests ("Tests in the field performed by the llm-d team showed this scenario leads to Decode instances ... locking up"), it documents decode-side preemption cascades and notes that the external router orchestrating P/D has no control over vLLM once the decode instance receives the request. ([vllm-project/vllm#24256](https://github.com/vllm-project/vllm/issues/24256))

[^18]: **llm-d disaggregated prefill/decode routing @ `f57d82e` and `d0a0eb7`:** `disagg-profile-handler` (which replaced `pd-profile-handler`, removed on 2026-08-25) runs the decode profile, consults a decider such as `prefix-based-pd-decider` (`nonCachedTokens`, 0 disables it), and then the prefill profile. The `x-llm-d-prefiller-host-port` header replaced `x-prefiller-host-port` on 2026-10-08. The `pd-sidecar` checks targets against an `InferencePool` allowlist when `--enable-ssrf-protection` is set, which defaults to off and which the P/D guide enables. It sends a `max_tokens=1` prefill with `kv_transfer_params`, and the decode worker pulls the KV cache over NIXL. ([disagg_profile_handler.go#L50](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/framework/plugins/scheduling/profilehandler/disagg/disagg_profile_handler.go#L50), [prefix_based_pd_decider.go#L49](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/epp/framework/plugins/scheduling/profilehandler/disagg/prefix_based_pd_decider.go#L49), [RELEASE-NOTES.md#L208](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/RELEASE-NOTES.md#L208), [RELEASE-NOTES.md#L94](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/RELEASE-NOTES.md#L94), [common.go#L33](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/common/routing/common.go#L33), [allowlist.go#L69](https://github.com/llm-d/llm-d-router/blob/f57d82e4c95bd6ddecdb1d443fe9b2ec82d8838f/pkg/sidecar/proxy/allowlist.go#L69), [pd-disaggregation.md#L54](https://github.com/llm-d/llm-d/blob/d0a0eb7c9ef2693cb1e5b60f5dc2b0a610d4882c/docs/architecture/disaggregation/pd-disaggregation.md#L54), [pd-disaggregation.md#L143](https://github.com/llm-d/llm-d/blob/d0a0eb7c9ef2693cb1e5b60f5dc2b0a610d4882c/docs/architecture/disaggregation/pd-disaggregation.md#L143), [pd-disaggregation.values.yaml#L20](https://github.com/llm-d/llm-d/blob/d0a0eb7c9ef2693cb1e5b60f5dc2b0a610d4882c/guides/pd-disaggregation/router/pd-disaggregation.values.yaml#L20), [disaggregatedset.yaml#L186](https://github.com/llm-d/llm-d/blob/d0a0eb7c9ef2693cb1e5b60f5dc2b0a610d4882c/guides/pd-disaggregation/modelserver/gpu/vllm/base/disaggregatedset.yaml#L186))

[^19]: **SGLang Disaggregated Serving and Model Gateway Rendezvous:** Dual-dispatch prefill/decode routing using `bootstrap_host`, `bootstrap_port`, and a per-request `u64` `bootstrap_room` identifier for Mooncake/NIXL KV transfer. ([sgl-model-gateway README](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/sgl-model-gateway/README.md))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon, Claude Opus 5.5). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
