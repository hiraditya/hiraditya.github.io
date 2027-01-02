---
title: "The KV Cache Ledger: Block Pools, Prefix Trees, and Cache Kinds as Types"
date: 2026-12-29 08:00:00 -0800
categories: [Systems, Inference]
tags: [inference, llm-serving, vllm, sglang, kv-cache, prefix-caching, mla, architecture]
mermaid: true
math: true
---

{% include katex.html %}

*Part 4 of a ten-part series on serving engines from the inside. Pinned to vLLM 0.32.0 ([`5df63a7`](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be)) and SGLang 0.5.22 ([`baa9bef`](https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d)). [Part 3]({% post_url 2026-12-28-vllm-v1-scheduler-token-budgets-and-chunked-prefill %}) took apart Layer 2's scheduling loop. This part dissects Layer 3: the KV cache ledger, prefix trees, and why modern hybrid models forced serving engines to turn cache kinds into types.*

Take Gemma-3-27B and hand it to a 2023-era paged KV allocator. The allocator assumes every transformer layer owns an identical cache tensor shaped `[2, num_blocks, block_size, num_kv_heads, head_size]`.[^1] One global block ID indexes all 62 layers simultaneously. Now feed it a 32,768-token prompt.

The allocator reserves 15.50 GiB of HBM for that single request. Yet 52 of Gemma-3-27B's 62 layers run 1,024-token local sliding-window attention.[^2] Once token 1,025 arrives, those 52 layers never read token 0 again. The old ledger has no vocabulary to free a block in layers 0 through 4 while keeping it pinned in layer 5. So it holds 12.6 GiB of dead keys and values per request until generation ends, wasting 81% of its memory pool.

Now try Qwen3-Next-80B-A3B.[^3] Thirty-six of its 48 layers are Gated DeltaNet recurrences, not softmax attention. Those layers do not grow with sequence length. Each holds a fixed state pair, a short causal convolution buffer plus a recurrent matrix updated in place, about 1.05 MiB per layer in vLLM's default BF16 state dtype. The other 12 layers are wide-head GQA (`head_dim = 256`) that grow linearly with context. An allocator built around one uniform token-page shape cannot represent that model without bolting a second, disconnected allocator onto the side.

That break forced Layer 3 to grow up. [Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}) mapped the five engine layers and where vLLM and SGLang split them across OS processes. Layer 3 owns the CPU-side ledger: which physical slots belong to which request, which slots are free, and which cached prefixes can skip prefill. (The GPU kernels that chase block-table pointers through HBM belong to Layer 4 and get their own walkthrough in [PagedAttention Under the Hood]({% post_url 2026-12-30-pagedattention-under-the-hood-virtual-memory-on-gpus %}).) Hybrid architectures turned cache kinds into a real type system, and long-context prefix reuse split serving engines between hash-chained block pools and token-granularity radix trees.

## Turning cache kinds into types

vLLM V0 treated the KV cache as a geometric constant computed once from `num_hidden_layers`, `num_kv_heads`, and `head_size`. vLLM V1 threw that assumption away and replaced it with a typed specification hierarchy in `vllm/v1/kv_cache_interface.py`.[^4]

At startup, `EngineCore._initialize_kv_caches` asks every worker to inspect its loaded model and return a `dict[str, KVCacheSpec]` keyed by layer name. Every attention or state-space module declares its own cache type by instantiating a concrete subclass of `KVCacheSpec`:

- **`FullAttentionSpec`** (subclass of `AttentionSpec`): standard MHA or GQA where every historical token stays live up to `max_model_len`. Its single-layer page size is $$2 \times \text{block\_size} \times n_{kv} \times d_h \times \text{sizeof}(\text{dtype})$$.
- **`SlidingWindowSpec`**: local attention bounded by `sliding_window`. Historical tokens past the window edge expire and can be reclaimed mid-sequence.
- **`ChunkedLocalAttentionSpec`**: fixed-chunk local attention (used in Llama 4 style architectures) where memory stays bounded by the attention chunk size rather than `max_model_len`.
- **`MLAAttentionSpec`**: DeepSeek-style Multi-head Latent Attention.[^5] Keys and values collapse into a single compressed latent vector plus a decoupled RoPE key (`num_kv_heads = 1`, no separate K/V factor of 2). As [The KV Cache Has No ABI]({% post_url 2026-08-18-the-kv-cache-has-no-abi %}) showed, `fp8_ds_mla` is a 656-byte kernel struct packing 512 FP8 latent bytes, 16 bytes of FP32 tile scales, and 128 bytes of BF16 RoPE keys. vLLM accepts that layout only on the sparse-MLA backends built for DeepSeek-V3.2 (`FLASHMLA_SPARSE` and FlashInfer's sparse MLA).[^4] The dense MLA backends that serve DeepSeek-V3 store FP8 KV as a plain 576-byte row. Because a single latent head cannot be sharded across TP ranks without duplicating the cache, production DeepSeek-V3 runs DP for attention plus EP for MoE (see [Dense Attention Was Blocking the Batch Size MoE Needed]({% post_url 2026-12-23-dense-attention-was-blocking-the-batch-size-moe-needed %})).
- **`CrossAttentionSpec` and `EncoderOnlyAttentionSpec`**: cross-attention (like Whisper) bounds cache usage by `max_num_encoder_input_tokens` (1,500 frames) rather than decoder length; encoder-only pooling layers return `0`.
- **`MambaSpec`** (a direct `KVCacheSpec` subclass): recurrent state-space and linear-attention layers, including Mamba-2 and Gated DeltaNet (`mamba_type = MambaAttentionBackendEnum.GDN_ATTN`).[^6] Instead of head counts, `MambaSpec` declares explicit tuples of state `shapes` and `dtypes` alongside an optional `page_size_padded` field. For Gated DeltaNet, both the convolution state and the recurrent state follow the model dtype (BF16) under the default `--mamba-ssm-cache-dtype auto`. Passing `float32` keeps the recurrent state in FP32.[^4]

The polymorphic `max_memory_usage_bytes` contract in `kv_cache_interface.py` hides a chunked-prefill constraint that naive estimators miss:

```python
# Condensed from vllm/v1/kv_cache_interface.py @ 5df63a7
# and vllm/v1/worker/utils.py @ 5df63a7. Omits spec-decode and DCP handling.

@dataclass(frozen=True, kw_only=True)
class SlidingWindowSpec(AttentionSpec):
    sliding_window: int

    def max_admission_blocks_per_request(self, max_in_flight_tokens, max_model_len):
        # 1. During chunked prefill, a request must retain the previous
        #    (sliding_window - 1) context tokens AND every token scheduled but
        #    not yet settled. VllmConfig.max_in_flight_tokens is
        #    max_concurrent_batches * max_num_batched_tokens, two batches
        #    under default async scheduling.
        num_tokens = min(self.sliding_window - 1 + max_in_flight_tokens, max_model_len)

        # 2. The extra "+ 1" block is load-bearing: the window's left edge
        #    rarely lands on a block_size boundary, so a window spanning W
        #    tokens can straddle cdiv(W, block_size) + 1 physical blocks.
        return cdiv(num_tokens, self.block_size) + 1

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        # 3. One bound sizes both the startup pool check and the runtime
        #    admission gate.
        max_blocks = self.max_admission_blocks_per_request(
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
        )
        return max_blocks * self.page_size_bytes

@dataclass(frozen=True)
class CrossAttentionSpec(AttentionSpec):
    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        # 4. Cross-attention caches encoder outputs once per request. Decoder
        #    generation length does not expand this footprint.
        max_enc = vllm_config.scheduler_config.max_num_encoder_input_tokens
        return cdiv(max_enc, self.block_size) * self.page_size_bytes

# On each GPU worker, after EngineCore finalizes KVCacheConfig:
def allocate_kv_cache(kv_cache_config, device, layout, kernel_block_sizes=None):
    # 5. Every KVCacheTensor is a placement inside ONE untyped int8 allocation.
    sizes = {tensor.size for tensor in kv_cache_config.kv_cache_tensors}
    assert len(sizes) == 1, "KV cache tensors must share one backing allocation."
    buf = torch.zeros(sizes.pop(), dtype=torch.int8, device=device)

    kv_caches = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        group = next(
            g for g in kv_cache_config.kv_cache_groups
            if tensor.layers[0] in g.layer_names
        )
        # 6. Layer l of block b starts at offset + l * layer_stride +
        #    b * block_stride. Cache groups overlay the same bytes, which is
        #    sound because a block ID belongs to one group at a time.
        views = create_kv_cache_views(
            buf, group.kv_cache_spec, kv_cache_config.num_blocks_of(tensor),
            layout, tensor,
        )
        kv_caches.update(zip(tensor.layers, views))
    return kv_caches
```

That `+ 1` and the in-flight token term inside `SlidingWindowSpec` catch engineers off guard during chunked prefill tuning. During steady-state decode (1 new token per step), a 1,024-token window at `block_size = 16` holds $$64 + 1 = 65$$ blocks (1,040 token slots). With a 2,048-token budget and default async scheduling, two batches can be in flight, so the bound becomes `cdiv(1023 + 2 * 2048, 16) + 1 = 321` blocks before the scheduler can drop the expired tail. The same bound sizes the startup pool check and the runtime admission gate. Raising `--max-num-batched-tokens` therefore raises the per-request reservation for every sliding-window layer, even though steady-state decode only needs 65 blocks.

### Why vLLM refuses to run separate physical memory pools

Once a model reports two or more incompatible `KVCacheSpec` types, the obvious engineering shortcut is to partition HBM into separate static pools: give 70% of VRAM to full-attention layers and 30% to sliding-window or Gated DeltaNet layers.

Do not do this. Static pool partitioning is a classic allocator trap, because the memory ratio between layer types is **not a property of the model**. It is a property of the **instantaneous sequence-length distribution** of the live batch.

Take Qwen3-Next-80B-A3B. With BF16 state, each request needs a fixed 37.69 MiB of Gated DeltaNet state across 36 layers regardless of length, plus 24 KiB per token across 12 full-attention layers. At 512-token prompts, each request consumes 3.1 times more Gated DeltaNet memory than attention memory. At 128K-token prompts, each request consumes 81.5 times more attention memory than Gated DeltaNet memory. That is a **256x swing in the memory ratio**, exactly the ratio of the two prompt lengths, between two completely normal production workloads on the exact same checkpoint. Any fixed static split strands tens of gigabytes of HBM on one side of the wall while starving the other.

vLLM V1's Hybrid KV Cache Manager solves this by keeping **one unified physical `BlockPool`** where every block ID represents the exact same number of raw bytes on the GPU.[^7] A block freed by a finishing request's Gated DeltaNet state or an expired Gemma-3 sliding window can be handed straight to a 128K full-attention layer on the very next step.

### Page-size unification and the padding trade-off

Making incompatible layer specs trade pages in one flat `BlockPool` requires one strict invariant: **every `KVCacheGroupSpec` must have the exact same physical group page size.**

Pay attention to the terminology split between vLLM's design doc and its source code, because confusing the two makes `kv_cache_utils.py` unreadable:[^7][^8]

- **Per-layer page size (`KVCacheSpec.page_size_bytes`):** bytes for one block in one layer, equal to $$\text{block\_size} \times \text{kv\_hidden\_size}$$ (or the summed state tensor bytes for `MambaSpec`).
- **Group page size** (what the design doc simply calls "page size"): bytes for one block across all layers in a `KVCacheGroupSpec`, equal to $$\text{num\_layers\_in\_group} \times \text{page\_size\_bytes}$$. This is the actual physical unit of allocation traded in `BlockPool`.

Two different mismatches break uniform group page sizes in real models, and vLLM V1 resolves them with two distinct mechanisms, one in `kv_cache_utils.py` and one in the platform layer:[^8]

1. **Asymmetric layer counts (Gemma-3-27B: 52 SWA layers vs. 10 full layers).** Every layer has the same 128 KiB `page_size_bytes` (`block_size = 16`, 16 KV heads, `head_dim = 128`, BF16), so the mismatch is purely layer count. Putting 10 global layers in Group 0 and 52 SWA layers in Group 1 would make Group 1 blocks 5.2x larger than Group 0 blocks. Instead, vLLM splits the 52 SWA layers into equal-sized groups matching the global group size and pads the partial tail group with dummy layer slots.

   Grouping `(10, 52)` has an easy trap. Picking `group_size = 11` gives 1 global group (padded 10 to 11, 1 dummy layer) and 5 SWA groups (padded 52 to 55, 3 dummy layers), wasting only **4 dummy layers**. Picking `group_size = 10` gives 1 global group (10 layers, 0 dummy) and 6 SWA groups (padded 52 to 60, **8 dummy layers**). Minimizing static dummy layers picks `group_size = 11`, and that choice is **4.3x worse** at 32K context. Every dummy layer in the global group multiplies across all 2,048 sequence blocks, while every dummy layer in an SWA group multiplies across only 65 window blocks. At 32K tokens, `group_size = 10` adds **2.18%** overhead (2.976 GiB vs. 2.913 GiB ideal), whereas `group_size = 11` adds **9.40%** (3.186 GiB). Always weight padding by active blocks per group, never raw layer count.

2. **Mismatched per-layer byte footprints (Qwen3-Next-80B-A3B: 36 Gated DeltaNet layers vs. 12 full GQA layers).** Layer counts divide cleanly at 3:1 (1 full group and 3 GDN groups of 12 layers, zero dummy layers), but per-layer byte sizes collide hard. At `block_size = 16`, one full GQA layer page (`num_kv_heads = 2`, `head_dim = 256`, BF16) is 32 KiB. One GDN layer state (`conv_state` `(3, 8192)` = 49,152 B plus `recurrent_state` `(32, 128, 128)` = 1,048,576 B, both BF16) is **1,097,728 bytes** (1,072 KiB), or **33.5x larger**.

   Padding a 16-token attention page up to 1.05 MiB would waste 97.0% of every attention block. Instead, `Platform._align_hybrid_block_size` scales the full-attention `block_size` *up* to the smallest multiple of the backend's kernel alignment that covers the GDN state. With a 16-token alignment:

   $$\text{block\_size}_{\text{unified}} = 16 \cdot \left\lceil \frac{1{,}097{,}728}{16 \times 2{,}048} \right\rceil = 16 \times 34 = 544\text{ tokens}$$

   Each full-attention page becomes $$544 \times 2{,}048 = 1{,}114{,}112$$ bytes, and each GDN state pads up via `mamba_page_size_padded` by 16,384 bytes (1.49%). Every group page across all four 12-layer groups is identically 12.75 MiB. `unify_kv_cache_spec_page_size` in `kv_cache_utils.py` only finishes the job. It pads Mamba pages, multiplies an attention layer's `block_size` when its page divides the largest, and otherwise pads non-MLA attention pages. With `--mamba-ssm-cache-dtype float32`, the GDN state grows to 2,146,304 bytes and the block size to 1,056 tokens.

   Unification is clean, not free. Raising full-attention `block_size` from 16 to 544 inflates tail-block fragmentation on short prompts: a 1,100-token prompt allocates three 544-token blocks (1,632 slots), leaving 32.6% of its full-attention slots empty (though at 32K tokens, total padding plus tail waste settles at 1.29%). Prefix caching also coarsens from 16-token to 544-token boundaries, unless `--prefix-match-unit` sets a finer hash unit.

On each GPU worker, page-size unification collapses all that type polymorphism into one flat byte slab. Each `KVCacheTensor` declares the `size` of the shared backing allocation, a `layers` list, and the `offset`, `layer_stride`, and `block_stride` that place those layers inside it.[^4] `allocate_kv_cache` in `vllm/v1/worker/utils.py` asserts that every `KVCacheTensor` shares one backing allocation, makes a single `torch.zeros(size, dtype=torch.int8)` buffer, and builds typed per-layer views over it.[^9] Reinterpreting a freed GDN page as a 544-token BF16 attention page costs zero `cudaMalloc`, zero `cudaFree`, and zero copies. Just a pointer view and a CPU ledger update.

### Coordinators, per-type managers, and the `_null_block` trick

On the CPU inside `EngineCore`, `KVCacheManager` delegates group-specific lifecycle rules to a two-tier object graph:[^10]

- **`KVCacheCoordinator`** sits on top. Pure homogeneous models instantiate `UnitaryKVCacheCoordinator` (fast path with one group and no cross-group prefix intersection). Hybrid models instantiate `HybridKVCacheCoordinator`, which batches groups by spec type and intersects prefix hits across them, scanning full attention first when the model has any. When prefix caching is disabled, `KVCacheCoordinatorNoPrefixCache` supports arbitrary numbers of groups with minimal bookkeeping.
- **`SingleTypeKVCacheManager`** owns one `KVCacheGroupSpec` and maintains its per-request block tables, with concrete subclasses `FullAttentionManager`, `SlidingWindowManager`, `ChunkedLocalAttentionManager`, and `MambaManager`. All of them draw from the exact same `BlockPool`.

Look at how `SlidingWindowManager` reclaims memory mid-request without invalidating GPU indexing. When a sequence advances past `sliding_window`, `remove_skipped_blocks()` frees the physical blocks whose tokens fell behind the window's left edge. But it does **not** shift the remaining block IDs left inside the request's block table. Attention kernels map logical token position $$t$$ directly to `block_table[t // block_size]`. Shifting the array would break position addressing across every chunked-prefill and decode kernel unless the runtime also tracked and subtracted a per-request logical offset everywhere.

Instead, `SlidingWindowManager` overwrites the expired slots in the request's block table with `block_pool.null_block`, the first block of the pool, reserved at startup, never cached, and exempt from reference counting.[^10] Logical slot indexing stays invariant, the real physical blocks return to the free queue immediately, and the sliding-window kernel simply masks out positions outside `[t - sliding_window + 1, t]` so it never dereferences `_null_block`.

## Hash-chained block pools vs. token-granularity radix trees

Once every request is mapped onto physical slots, Layer 3 faces its second job: recognizing when an incoming prompt shares a prefix with work the GPU already computed. Here vLLM V1 and SGLang take opposite data-structure bets that ripple all the way up to their process boundaries and cluster routers.

```mermaid
flowchart TB
    subgraph V["vLLM V1: Single Authoritative Ledger in EngineCore"]
        direction TB
        VR["Incoming Request Tokens + extra_keys"] --> VH["Input Thread: SHA-256 / xxhash Block Chain"]
        VH --> VC["KVCacheCoordinator"]
        VC --> VM1["FullAttentionManager (Group 0)"]
        VC --> VM2["SlidingWindow / MambaManager (Group 1..G)"]
        VM1 --> VP["Shared BlockPool + BlockHashToBlockMap"]
        VM2 --> VP
        VP --> VQ["FreeKVCacheBlockQueue (O(1) Intrusive DLL)"]
        VP -.->|"ZMQ PUB: BlockStored / BlockRemoved"| VZ["L5 Cluster Router (llm-d)"]
        VC -->|"SchedulerOutput block_ids via SHM"| VW["TP Workers: Flat int8 Slabs + Layer Views"]
    end

    subgraph S["SGLang 0.5.22: Replicated Ledger per TP Rank"]
        direction TB
        SR["Rank 0 Broadcasts New Requests (Gloo)"] --> ST0["TP Rank 0: UnifiedRadixCache (Trie)"]
        SR --> ST1["TP Rank 1: UnifiedRadixCache (Trie)"]
        ST0 --> SA0["ReqToTokenPool + TokenToKVPoolAllocator"]
        ST1 --> SA1["ReqToTokenPool + TokenToKVPoolAllocator"]
        ST0 --> SE0["evict(): heapq over leaves by logical access counter"]
        ST1 --> SE1["evict(): heapq over leaves by logical access counter"]
        SA0 --> SK0["Local GPU KV Pool (Rank 0 Shard)"]
        SA1 --> SK1["Local GPU KV Pool (Rank 1 Shard)"]
    end
```

### vLLM V1's `BlockPool`: hash chaining and an intrusive O(1) free queue

vLLM V1 treats prefix caching as a content-addressed hash table over fixed-size blocks.[^8][^11] As traced in [Part 2]({% post_url 2026-11-02-a-requests-life-in-vllm-v1 %}), `EngineCore`'s background input thread hashes every full `block_size`-token chunk of an incoming prompt inside `preprocess_add_request` while the GPU is busy executing the previous step.

Each block hash chains from its predecessor through a configurable hash function. SHA-256 is the default, and xxhash is a faster non-cryptographic option:[^8]

$$h_i = H\!\left(h_{i-1},\; \text{tokens}[i \cdot B : (i+1) \cdot B],\; \text{extra\_keys}_i\right)$$

Because $$h_i$$ commits to $$h_{i-1}$$, matching block $$i$$ proves the entire prefix from token 0 through token $$(i+1)B - 1$$ is identical, not just the tokens inside block $$i$$. Inside `BlockPool`, the lookup key is `BlockHashWithGroupId`, which packs the hash together with the `KVCacheGroup` integer ID into a compact byte key so two cache groups never collide in `BlockHashToBlockMap`.[^11]

The `extra_keys` tuple is where production reality lives. Raw token IDs are not enough to guarantee KV equivalence:

- **LoRA adapters:** Two requests with the same system prompt running under different LoRA weights produce completely different K and V projections. Putting the LoRA adapter's name and path into `extra_keys` isolates them cleanly.
- **Multimodal embeddings:** Image or audio placeholder tokens share identical integer token IDs across different images; `extra_keys` binds the content hash of the actual pixel/feature tensor to the blocks spanning that media span.
- **Multi-tenant `cache_salt`:** Automatic prefix caching introduces a textbook timing side channel. An attacker on a shared API endpoint can probe whether another tenant recently sent a confidential system prompt by timing TTFT on candidate prefixes. vLLM accepts an optional `cache_salt` string per request and injects it into `extra_keys` at `start_token_idx == 0`.[^11] Because block hashes chain from block 0, salting block 0 isolates the entire downstream chain for that tenant at zero extra runtime cost.

Eviction in `BlockPool` is built around `FreeKVCacheBlockQueue`, an intrusive doubly-linked list written in Python that links `KVCacheBlock` objects directly via `prev_free_block` and `next_free_block` pointers.[^8][^11] Why not Python's `collections.deque` or `heapq`? Because a cached block sitting in the middle of the free queue gets promoted back to active use the instant a new request hits its hash (`touch()`). Removing an arbitrary element from a `deque` is $$O(N)$$. Updating a `heapq` requires lazy deletion tombstones and heap allocations. On an intrusive doubly-linked list, promoting a hit block out of the middle, appending a newly freed block (`ref_cnt` drops to `0`) to the tail, and evicting the least-recently-used block from the head are all strictly $$O(1)$$ pointer swaps with **zero Python object allocations**.

```python
# Condensed from vllm/v1/core/kv_cache_utils.py and block_pool.py @ 5df63a7.
# Illustrates O(1) intrusive LRU eviction and hash-chained prefix isolation.

class FreeKVCacheBlockQueue:
    def __init__(self, blocks: list[KVCacheBlock]) -> None:
        self.num_free_blocks = len(blocks)
        # 1. Sentinel head/tail nodes eliminate None checks on the hot path.
        self.fake_free_list_head = KVCacheBlock(block_id=-1)
        self.fake_free_list_tail = KVCacheBlock(block_id=-1)
        self._link_initial(blocks)

    def remove(self, block: KVCacheBlock) -> None:
        # 2. O(1) mid-queue unlink when a prefix cache hit revives a block
        #    whose ref_cnt was 0. Allocates zero Python wrapper objects.
        prev_b, next_b = block.prev_free_block, block.next_free_block
        prev_b.next_free_block = next_b
        next_b.prev_free_block = prev_b
        block.prev_free_block = block.next_free_block = None
        self.num_free_blocks -= 1

    def popleft(self) -> KVCacheBlock:
        # 3. Evict LRU victim from the head in O(1); caller deletes its old
        #    BlockHashWithGroupId from BlockHashToBlockMap before reuse.
        victim = self.fake_free_list_head.next_free_block
        self.remove(victim)
        return victim

def generate_block_hash_extra_keys(request, start_token_idx):  # condensed
    # 4. Inject cache_salt only on block 0: hash chaining propagates tenant
    #    isolation to every subsequent block without repeating the salt.
    extra = []
    if request.lora_request:
        lora = request.lora_request
        extra.append(("lora", lora.lora_name, lora.lora_path))
    if start_token_idx == 0 and request.cache_salt:
        extra.append(("cache_salt", request.cache_salt))
    return tuple(extra) if extra else None


def hash_block_tokens(hash_function, parent_block_hash, curr_block_token_ids,
                      extra_keys=None):
    return hash_function((parent_block_hash, tuple(curr_block_token_ids), extra_keys))
```

Hash-chained blocks pay for that simplicity in granularity and hybrid alignment. A block enters `BlockHashToBlockMap` only when completely full (`len == block_size`). If two prompts share a 543-token prefix under Qwen3-Next's 544-token unified block size, vLLM's default hash unit gets **zero** prefix cache hits. Even at `block_size = 16`, ragged prefixes drop up to 15 tokens per boundary.

In `HybridKVCacheCoordinator.find_longest_cache_hit`, usable prefix length is also bounded by the **intersection** across cache groups.[^10] Recurrent states compress history irreversibly: you cannot slice a Gated DeltaNet matrix backward to token 500 if you only checkpointed it at token 544. So vLLM aligns recurrent state checkpoints to block boundaries (`--mamba-cache-mode align`, the default when prefix caching is on) and recomputes from the last aligned checkpoint whenever prompts diverge mid-block. Align mode reserves `2 + num_speculative_blocks + num_prefill_checkpoint_blocks` state blocks per request in each Mamba group, which is two for Gated DeltaNet without speculative decoding.[^4][^8]

### SGLang's radix cache: token-level tries, node splitting, and rank determinism

SGLang builds Layer 3 around a compressed radix tree over two physical pools: `ReqToTokenPool` (a 2D `[max_num_reqs, max_context_len]` tensor mapping each active request's logical positions to physical KV slot indices, rather than vLLM's shorter block table) and `TokenToKVPoolAllocator` (the free-index pool over the GPU KV tensors).[^12][^13] At 0.5.22 the default tree is `UnifiedRadixCache`, which tracks full-attention, sliding-window, and Mamba components on one trie. The classic single-component `RadixCache` in `radix_cache.py` shows the same mechanics in fewer lines.

Each `TreeNode` holds a variable-length token slice (`key`), its tensor of physical KV indices (`value`), a `children` map keyed by the branch's leading token (or page), a `parent` pointer, a `lock_ref` counter of active requests pinning that path, and `last_access_time`. `UnifiedTreeNode` keeps `value` and `lock_ref` per component.[^13]

When a prompt arrives, `match_prefix()` walks the trie from the root comparing token slices against child edges. If it shares the first 113 tokens of a 200-token `TreeNode` and diverges on token 114, `_split_node()` cleaves that node in place into a 113-token parent and an 87-token child, preserving every cached token with **zero block-boundary waste** when `page_size == 1`. It increments `lock_ref` along the ancestor chain (`inc_lock_ref`) so eviction cannot reclaim any in-flight prefix, and decrements it on completion.

Pure token-granularity matching (`page_size = 1`) carries real kernel-side overhead when FlashInfer or FlashAttention expects multi-token pages. With `PagedTokenToKVPoolAllocator` and `page_size > 1` (such as 16 or 64), `insert()` and `match_prefix()` page-align keys to `page_size` multiples.[^13] Paged SGLang deployments therefore trade away sub-page matching too, while keeping the explicit tree topology for Longest Prefix Match (LPM) batch ordering and hierarchical host/disk caching (`HiCache`).

Hybrid architectures exposed another sharp split. Because vLLM unified heterogeneous specs under `KVCacheSpec` and one flat `int8` `BlockPool`, adding a new hybrid family mostly meant writing a `KVCacheSpec` subclass and a `SingleTypeKVCacheManager`. SGLang first grew separate tree classes for hybrids (`SWARadixCache` and `MambaRadixCache`) to track dual pools and recurrent checkpoints independently. It removed both in September 2026 (PR #40313) in favor of `UnifiedRadixCache`, which eliminates the duplicated tree logic. Pools such as `HybridLinearKVPool` still hold the linear-attention state underneath.[^13]

In SGLang at TP > 1, every GPU rank runs its **own** `Scheduler`, radix cache, and `TokenToKVPoolAllocator`. Rank 0 broadcasts only incoming requests over Gloo (`broadcast_pyobj`), never per-step block IDs or eviction victims. Correctness stakes everything on every rank making bit-identical allocation, split, and eviction decisions independently.

Check the eviction path.[^13] Under memory pressure, the full-attention component gathers unlocked leaves (`lock_ref == 0`, no children), heapifies them with `heapq` keyed by eviction priority (`last_access_time` under the default LRU policy), pops the oldest leaf, frees its slots to `TokenToKVPoolAllocator`, and pushes the parent onto the heap whenever losing its last child turns it into a new unlocked leaf. The Mamba component walks intrusive LRU lists instead.

The clock behind `last_access_time` matters here. `UnifiedTreeNode` stamps it from `get_and_increase_time_counter()`, a process-local logical counter, not wall-clock time. Every rank that applies the same operations in the same order produces the same counter values, so LRU order, and with it every eviction, stays identical across ranks. The legacy `RadixCache` still stamps `time.monotonic()`, but within one rank that also follows program order. The real requirement is that every rank sees the same requests in the same order and runs deterministic code on them. SGLang ships an opt-in check for it. `evict` carries `@rank_consensus(same_params=True, same_results=True)`. With `SGLANG_ENABLE_RANK_CONSENSUS_CHECKER` set, a background thread compares SHA-1 digests of those calls across ranks over a dedicated gloo group, and on divergence it logs the events and kills the scheduler process.

I prefer vLLM's single-authoritative-ledger split for multi-GPU serving. Paying a small shared-memory `SchedulerOutput` broadcast per step buys an invariant no replicated state machine gets for free: one `BlockPool`, one eviction decision, and one authoritative stream of `BlockStored` / `BlockRemoved` events to publish upward to cluster routers like llm-d (covered in [Part 6]({% post_url 2026-12-29-cluster-routing-and-kv-aware-scheduling-llm-d %})). Replicating the ledger across TP ranks saves per-step control IPC, but every new cache feature then has to keep each rank's decisions bit-identical, and SGLang needs a dedicated checker to catch a rank that drifts.

| Dimension | vLLM V1 (`BlockPool` + `KVCacheCoordinator`) | SGLang 0.5.22 (`UnifiedRadixCache` + `TokenToKVPoolAllocator`) |
| --- | --- | --- |
| Index structure | Hash-chained `BlockHashWithGroupId` map | Compressed prefix trie (`UnifiedTreeNode` tree) |
| Prefix granularity | Fixed `block_size` (16 default, 544 for Qwen3-Next's default BF16 state) | Token-level (`page_size = 1`) or page-aligned (`page_size > 1`) |
| Free-list / eviction | $$O(1)$$ intrusive doubly-linked list (`FreeKVCacheBlockQueue`) | Leaf min-heap (`heapq`) over unlocked leaves (`lock_ref == 0`) for full KV, intrusive LRU lists for Mamba state |
| Hybrid model strategy | Typed `KVCacheSpec` + unified `int8` slab via page-size alignment | One `UnifiedRadixCache` with full, SWA, and Mamba components (the separate SWA and Mamba trees were removed in PR #40313) |
| Multi-tenant isolation | `extra_keys` (LoRA name and path, multimodal hash, block-0 `cache_salt`) | Namespace/LoRA keys on trie paths |
| Multi-GPU authority (TP > 1) | Single ledger in `EngineCore`; block IDs broadcast per step | Replicated ledger per TP rank; relies on deterministic scheduling and eviction, with an opt-in rank-consensus checker |

## Static KV budgeting vs. startup profiling

Before either ledger can allocate block 0, the engine has to answer one deceptively fragile question: **how many bytes of HBM belong to Layer 3?**

Historically, vLLM refused to calculate that number analytically. Inside `vllm/v1/worker/gpu_worker.py`, `determine_available_memory()` runs an empirical experiment every time the server boots:[^14]

1. Record a device-level memory snapshot (`MemorySnapshot`, via `torch.accelerator.get_memory_info`) when the device initializes, then load model weights.
2. Execute a synthetic worst-case forward pass (`model_runner.profile_run()`) sized to `max_num_batched_tokens` under a `memory_profiling` context manager to observe peak temporary activations and non-PyTorch CUDA workspace memory.
3. Compute available KV bytes as $$\lceil M_{\text{total}} \cdot u \rceil - M_{\text{non-KV}} - M_{\text{cudagraph\_est}}$$, where $$u$$ is `--gpu-memory-utilization` and $$M_{\text{non-KV}}$$ is everything the profiled pass consumed, weights included, plus its transient activation peak.
4. Return each worker's byte budget to `EngineCore`, where `get_kv_cache_configs` cuts every rank down to the **smallest** rank's block count so block ID $$k$$ exists on every GPU.[^8]

SGLang sizes its pool differently inside `KVCacheConfigurator._profile_available_bytes`: `--mem-fraction-static` targets weights plus the KV pool, holding `(1 - mem_fraction_static) * pre_load_free_memory` back as runtime slack rather than capping total utilization directly.[^15]

Empirical startup profiling worked well enough on dense Llama-2 models with standard cuBLAS GEMMs. In modern serving deployments, it has four weak spots:

- **Lazy workspace allocation in custom kernels.** A kernel that allocates workspace lazily, on the first batch shape that hits its dispatch path, allocates after the KV pool is sized if the synthetic `profile_run()` batch never exercised that shape. vLLM's own profiler already works around one such case. The MoE workspace grows in steps during `profile_run()`, and `determine_available_memory` caps allocator block splitting so the freed buffers stay releasable.[^14]
- **Hybrid transient spikes.** In a Gemma-3 or Qwen3-Next deployment running chunked prefill alongside speculative decoding, peak memory depends on the mix of prefill tokens, sliding-window rollover blocks, and recurrent state scratchpads. A single uniform dummy pass can under-measure that peak or over-reserve for it.
- **Allocator state.** The snapshot reads device-level free memory, which counts PyTorch's cached segments as used whether or not live tensors occupy them. The same `determine_available_memory` code notes that a small allocation carved out of a freed multi-GiB block pins that segment and gets "counted as consumed and taken from the KV cache".[^14]
- **Fleet heterogeneity across replicas.** Profiling measures each node's own free memory, so small differences in NCCL communicator buffers or driver overhead can yield different `num_gpu_blocks` across otherwise identical replicas, complicating capacity forecasting and KV-aware cluster routing.

This is why vLLM V1 added **`--kv-cache-memory-bytes`**, turning KV sizing from an empirical guess into an explicit static contract.[^14] When `cache_config.kv_cache_memory_bytes` is set, `gpu_worker.py` still runs `profile_run()` so `torch.compile` and kernel warmup see `max_num_batched_tokens`, but it skips the empirical free-memory subtraction completely and returns your byte budget, less any reservation for multimodal IPC buffers, to `get_kv_cache_configs`.

The analytical budget formula is simple enough to own in version control alongside your deployment manifests:

$$B_{\text{KV}} = \lfloor M_{\text{usable}} \cdot u \rfloor - M_{\text{weights}} - M_{\text{headroom}}, \qquad N_{\text{blocks}} = \left\lfloor \frac{B_{\text{KV}}}{P_{\text{group}}} \right\rfloor$$

Here $$M_{\text{usable}}$$ is the driver-visible HBM (`nvidia-smi` reports `183,359 MiB`, or 179.06 GiB, on a B200, which NVIDIA lists as 180 GB per GPU),[^16] $$M_{\text{weights}}$$ is the per-GPU weight shard, $$M_{\text{headroom}}$$ is an explicit reserve for peak activations, CUDA graphs, and allocator slack (this post assumes 16 GiB on a B200), and $$P_{\text{group}}$$ is the unified group page size. Compute $$B_{\text{KV}}$$ analytically, pin it via `--kv-cache-memory-bytes`, and every replica boots with identical block counts and predictable headroom.

## Analytical KV budget model on a 180 GB B200

Below is a self-contained analytical model comparing physical KV bytes per token, page-unification padding, and maximum concurrent 32,768-token sequences on a 180 GB B200 across four real cache specs: Llama-3-70B (dense GQA),[^17] Gemma-3-27B (5:1 SWA + GQA),[^2] DeepSeek-V3 (MLA in BF16 and FP8),[^5] and Qwen3-Next-80B-A3B (3:1 Gated DeltaNet + wide-head GQA).[^3]

The script reports two concurrency columns: a **normalized 100 GiB KV pool** (isolating pure cache-spec efficiency from weight size), and a **realistic per-B200 static KV budget** (`0.90 * 179.06 GiB - W_shard - 16.0 GiB headroom`). Weights assume FP8 on 1x B200 for Llama-3-70B (65.8 GiB) and Qwen3-Next-80B-A3B (74.5 GiB), BF16 on 1x B200 for Gemma-3-27B (51.0 GiB), and DP=8/EP=8 FP8 shards across an 8x B200 node for DeepSeek-V3 (~17B replicated non-expert weights plus 654B / 8 routed experts = 92.0 GiB per GPU, so each rank holds local MLA KV with zero TP duplication). Qwen3-Next's Gated DeltaNet state is BF16 (the `--mamba-ssm-cache-dtype auto` default), and the script reserves two state blocks per request in each GDN group, as prefix caching's default align mode does.

```python
import math
from dataclasses import dataclass

def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b

GIB = 1024 ** 3
SEQ_LEN = 32_768
BASE_BLOCK = 16

# 1. nvidia-smi reports 183,359 MiB (~179.06 GiB) on a B200.
#    At u = 0.90, total cap is 161.16 GiB.
B200_USABLE_GIB = 183_359 / 1024.0
UTIL = 0.90
HEADROOM_GIB = 16.0  # Explicit static reserve: activations, CUDA graphs, NCCL/allocator
NORM_KV_POOL = 100 * GIB
# Prefix caching's default "align" mode keeps 2 state blocks per request per GDN group.
GDN_STATE_BLOCKS = 2

@dataclass(frozen=True)
class ModelResult:
    name: str
    weight_gib: float
    ideal_bytes: int
    unified_bytes: int
    group_page_bytes: int
    effective_block_size: int
    grouping: str

def analyze_models() -> list[ModelResult]:
    results = []

    # 2. Llama-3-70B (GQA, BF16 KV): 80 layers, 8 KV heads, head_dim=128.
    #    Homogeneous single group: zero unification padding.
    llama_tok_layer = 2 * 8 * 128 * 2
    llama_page = BASE_BLOCK * llama_tok_layer
    llama_seq = 80 * cdiv(SEQ_LEN, BASE_BLOCK) * llama_page
    results.append(ModelResult(
        "Llama-3-70B (GQA, BF16)", 65.8, llama_seq, llama_seq,
        80 * llama_page, BASE_BLOCK, "1 Full x 80L",
    ))

    # 3. Gemma-3-27B (5:1 SWA+GQA, BF16 KV): 10 global + 52 SWA (window=1024),
    #    16 KV heads, head_dim=128. Steady-state SWA holds cdiv(1024, 16)+1 = 65 blocks.
    gemma_tok_layer = 2 * 16 * 128 * 2
    gemma_page = BASE_BLOCK * gemma_tok_layer
    g_full_blks = cdiv(SEQ_LEN, BASE_BLOCK)
    g_swa_blks = cdiv(1024, BASE_BLOCK) + 1
    g_naive = 62 * g_full_blks * gemma_page
    g_ideal = (10 * g_full_blks + 52 * g_swa_blks) * gemma_page
    # HMA grp=10 pads 8 SWA layers (low block count); grp=11 pads 1 global + 3 SWA.
    g_hma10 = (1 * g_full_blks + 6 * g_swa_blks) * 10 * gemma_page
    g_hma11 = (1 * g_full_blks + 5 * g_swa_blks) * 11 * gemma_page
    results.append(ModelResult(
        "Gemma-3-27B (no HMA)", 51.0, g_naive, g_naive,
        62 * gemma_page, BASE_BLOCK, "1 Full x 62L",
    ))
    results.append(ModelResult(
        "Gemma-3-27B (HMA grp=10)", 51.0, g_ideal, g_hma10,
        10 * gemma_page, BASE_BLOCK, "1 Full + 6 SWA x 10L",
    ))
    results.append(ModelResult(
        "Gemma-3-27B (HMA grp=11)", 51.0, g_ideal, g_hma11,
        11 * gemma_page, BASE_BLOCK, "1 Full + 5 SWA x 11L",
    ))

    # 4. DeepSeek-V3 (dense MLA): 61 layers, kv_lora_rank=512 + qk_rope_head_dim=64 = 576.
    #    BF16 stores 1,152 B/tok/layer. FP8 stores 576 B. (The 656-B fp8_ds_mla
    #    layout belongs to DeepSeek-V3.2's sparse-MLA backends, not V3.)
    ds_bf16_page = BASE_BLOCK * (576 * 2)
    ds_bf16_seq = 61 * cdiv(SEQ_LEN, BASE_BLOCK) * ds_bf16_page
    ds_fp8_page = BASE_BLOCK * 576
    ds_fp8_seq = 61 * cdiv(SEQ_LEN, BASE_BLOCK) * ds_fp8_page
    results.append(ModelResult(
        "DeepSeek-V3 (MLA, BF16)", 92.0, ds_bf16_seq, ds_bf16_seq,
        61 * ds_bf16_page, BASE_BLOCK, "1 MLA x 61L",
    ))
    results.append(ModelResult(
        "DeepSeek-V3 (MLA, FP8)", 92.0, ds_fp8_seq, ds_fp8_seq,
        61 * ds_fp8_page, BASE_BLOCK, "1 MLA x 61L",
    ))

    # 5. Qwen3-Next-80B-A3B (3:1 Gated DeltaNet + Full GQA): 36 GDN + 12 Full GQA.
    #    Full GQA: 2 KV heads, head_dim=256, BF16 -> 2,048 B/tok/layer.
    #    GDN state/layer: conv_state (3, 8192) + recurrent_state (32, 128, 128),
    #    both BF16 under the default --mamba-ssm-cache-dtype auto.
    q_full_tok = 2 * 2 * 256 * 2
    q_gdn_state = (4 - 1) * (2 * 16 * 128 + 32 * 128) * 2 + 32 * 128 * 128 * 2
    q_ideal = 12 * SEQ_LEN * q_full_tok + 36 * GDN_STATE_BLOCKS * q_gdn_state

    # 6. _align_hybrid_block_size scales Full GQA block_size up to 544 tokens so
    #    one Full GQA page (1,114,112 B) covers one GDN state (1,097,728 B), 1.49% pad.
    q_bs = cdiv(q_gdn_state, q_full_tok * BASE_BLOCK) * BASE_BLOCK
    q_page = q_bs * q_full_tok
    q_unified = (cdiv(SEQ_LEN, q_bs) + 3 * GDN_STATE_BLOCKS) * 12 * q_page
    results.append(ModelResult(
        "Qwen3-Next-80B (3:1 GDN+GQA)", 74.5, q_ideal, q_unified,
        12 * q_page, q_bs, "1 Full + 3 GDN x 12L",
    ))
    return results

cap_gib = B200_USABLE_GIB * UTIL
for r in analyze_models():
    eff_b = r.unified_bytes / SEQ_LEN
    pad_pct = (r.unified_bytes / r.ideal_bytes - 1.0) * 100.0
    blks_per_seq = r.unified_bytes // r.group_page_bytes
    norm_seqs = (NORM_KV_POOL // r.group_page_bytes) // blks_per_seq
    kv_gib = cap_gib - r.weight_gib - HEADROOM_GIB
    b200_seqs = (int(kv_gib * GIB) // r.group_page_bytes) // blks_per_seq
    print(f"{r.name:<30} eff={eff_b:7,.0f} B/tok  unif={r.unified_bytes/GIB:6.3f} GiB  "
          f"pad={pad_pct:5.2f}%  @100GiB={norm_seqs:3d}  kv={kv_gib:4.1f} GiB  @B200={b200_seqs:2d}")

# 7. An 80/20 static split of a 100 GiB Qwen3-Next pool vs. the unified pool.
GDN_PER_SEQ = 36 * GDN_STATE_BLOCKS * 1_097_728
UNIFIED_PAGES = NORM_KV_POOL // (12 * 544 * 2_048)
for seq_len in (512, 32_768, 131_072):
    full_per_seq = 12 * cdiv(seq_len, BASE_BLOCK) * BASE_BLOCK * 2_048
    full_cap, gdn_cap = int(0.8 * NORM_KV_POOL), int(0.2 * NORM_KV_POOL)
    static = min(full_cap // full_per_seq, gdn_cap // GDN_PER_SEQ)
    unified = UNIFIED_PAGES // (cdiv(seq_len, 544) + 3 * GDN_STATE_BLOCKS)
    print(f"{seq_len:>7} tok  static={static:4d}  stranded full={(full_cap - static * full_per_seq) / GIB:5.2f} GiB  "
          f"gdn={(gdn_cap - static * GDN_PER_SEQ) / GIB:5.2f} GiB  unified={unified:4d}  x{unified / static:.2f}")
```

Executing that script yields this analytical capacity profile at 32,768 tokens. It is model output, not a measurement:

| Model / Cache Spec | Group Layout (`block_size`) | Effective Bytes/Token | Ideal 32K Seq | Unified 32K Seq | Unification Pad | Max 32K Seqs (100 GiB Pool) | Per-B200 KV Budget | Max 32K Seqs (180 GB B200) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Llama-3-70B** (GQA, BF16) | 1 Full x 80L (`16`) | 327,680 B | 10.000 GiB | 10.000 GiB | 0.00% | 10 | 79.4 GiB | 7 |
| **Gemma-3-27B** (no HMA) | 1 Full x 62L (`16`) | 507,904 B | 15.500 GiB | 15.500 GiB | 0.00% | 6 | 94.2 GiB | 6 |
| **Gemma-3-27B** (HMA `grp=10`) | 1 Full + 6 SWA x 10L (`16`) | 97,520 B | 2.913 GiB | 2.976 GiB | 2.18% | 33 | 94.2 GiB | 31 |
| **Gemma-3-27B** (HMA `grp=11`) | 1 Full + 5 SWA x 11L (`16`) | 104,412 B | 2.913 GiB | 3.186 GiB | 9.40% | 31 | 94.2 GiB | 29 |
| **DeepSeek-V3** (MLA, BF16) | 1 MLA x 61L (`16`) | 70,272 B | 2.145 GiB | 2.145 GiB | 0.00% | 46 | 53.2 GiB | 24 |
| **DeepSeek-V3** (MLA, FP8) | 1 MLA x 61L (`16`) | 35,136 B | 1.072 GiB | 1.072 GiB | 0.00% | 93 | 53.2 GiB | 49 |
| **Qwen3-Next-80B** (3:1 GDN+GQA) | 1 Full + 3 GDN x 12L (`544`) | 27,336 B | 0.824 GiB | 0.834 GiB | 1.29% | 119 | 70.7 GiB | 84 |

**A typed KV ledger is worth a 5.2x concurrency multiplier on the exact same weights.** Turning on vLLM V1's Hybrid KV Cache Manager for Gemma-3-27B lifts a single B200 from 6 concurrent 32K requests to 31 without touching quantization. Picking `grp=11` over `grp=10` quietly forfeits two full 32K slots per GPU because that single padded global layer replicates across 2,048 blocks per sequence.

**Cache architecture dominates raw parameter count.** Qwen3-Next-80B-A3B carries 10 billion *more* parameters than Llama-3-70B, yet its unified 3:1 Gated DeltaNet + GQA ledger packs **84 concurrent 32K sequences** onto one B200 against Llama-3-70B's **7** (a 12x jump). DeepSeek-V3 with FP8 KV packs **49 concurrent 32K sequences per B200** while holding a 92.0 GiB shard of a 671B-parameter MoE, or 392 concurrent 32K sessions across one 8-GPU HGX B200 node.

**Paying 1.29% internal padding for a unified pool crushes static partitioning when sequence lengths shift.** Compare an 80/20 static split on a 100 GiB Qwen3-Next KV pool (80 GiB for Full GQA at `block_size = 16`, 20 GiB for unpadded BF16 GDN states, two per layer per request as in align mode) against vLLM's unified pool of 12.75 MiB group pages across three prompt regimes. Step 7 of the script prints these rows:

| Workload Regime (100 GiB Qwen3-Next Pool) | 80/20 Static Split Concurrency | Stranded VRAM in Static Split | Unified Page Pool Concurrency | Unified Speedup |
| --- | --- | --- | --- | --- |
| **512-token short prompts** | 271 seqs | 76.82 GiB Full, 0.05 GiB GDN | **1,147 seqs** | **4.23x** |
| **32K-token medium prompts** | 106 seqs | 0.50 GiB Full, 12.20 GiB GDN | **119 seqs** | **1.12x** |
| **128K-token long prompts** | 26 seqs | 2.00 GiB Full, 18.09 GiB GDN | **32 seqs** | **1.23x** |

Even at 32K tokens, near the static split's hand-tuned sweet spot, the unified pool wins by 12% because it never strands 12.20 GiB behind the GDN fence. Under short 512-token tool-call prompts, the static split strands 76.82 GiB of full-attention VRAM while the unified pool serves 4.23x more concurrent requests.

Layer 3 ends at integer page IDs. Once `KVCacheCoordinator` sends block tables down in `SchedulerOutput`, or SGLang's radix cache hands token-pool indices to its batch metadata, the ledger's work is done. Turning non-contiguous page IDs into coalesced HBM loads inside Tensor Core kernels, and capturing the execution path into CUDA graphs, belongs to Layer 4. [Part 5]({% post_url 2026-12-29-serving-execution-engine-cuda-graphs-and-kernels %}) dissects the execution engine and CUDA graph capture, and [PagedAttention Under the Hood]({% post_url 2026-12-30-pagedattention-under-the-hood-virtual-memory-on-gpus %}) goes straight into the GPU kernels implementing virtual memory on silicon.

## References

[^1]: **Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023:** The original PagedAttention block-table formulation and fixed-size KV block allocator. ([arXiv](https://arxiv.org/abs/2309.06180))

[^2]: **Gemma Team, Google DeepMind, "Gemma 3 Technical Report," arXiv:2503.19786 (2025), and Google's `gemma_pytorch` model configs:** The report specifies the 5:1 local-to-global interleaving with a 1,024-token local window. `get_config_for_27b_v3` gives Gemma-3-27B's 62 layers, 16 KV heads, and head dimension 128. ([arXiv](https://arxiv.org/abs/2503.19786), [gemma/config.py#L277](https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/config.py#L277))

[^3]: **Qwen Team, "Qwen3-Next-80B-A3B" Model Configuration (2025):** Specifies the 48-layer 3:1 hybrid architecture combining 36 Gated DeltaNet layers (`linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `linear_conv_kernel_dim=4`) with 12 full GQA layers (`num_key_value_heads=2`, `head_dim=256`). ([Hugging Face](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct))

[^4]: **vLLM V1 KV cache specs and state formats @ `5df63a7`:** `vllm/v1/kv_cache_interface.py` defines `KVCacheSpec`, `AttentionSpec`, `FullAttentionSpec`, `SlidingWindowSpec`, `ChunkedLocalAttentionSpec`, `MLAAttentionSpec`, `CrossAttentionSpec`, `EncoderOnlyAttentionSpec`, `MambaSpec` (with its align-mode block reservation), `KVCacheGroupSpec`, and `KVCacheTensor`. `mamba_utils.py` derives Mamba state dtypes from `--mamba-ssm-cache-dtype`. `flashmla_sparse.py` documents the 656-byte DeepSeek-V3.2 `fp8_ds_mla` layout, and `mla_attention.py` maps FP8 to it only for sparse-MLA backends. ([kv_cache_interface.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_interface.py), [MambaSpec](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_interface.py#L1035), [KVCacheTensor](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_interface.py#L1409), [mamba_utils.py#L98](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/mamba/mamba_utils.py#L98), [flashmla_sparse.py#L80](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/attention/backends/mla/flashmla_sparse.py#L80), [mla_attention.py#L358](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/attention/mla_attention.py#L358))

[^5]: **DeepSeek-AI, "DeepSeek-V3 Technical Report," arXiv:2412.19437 (2024):** Details Multi-head Latent Attention across 61 layers (`kv_lora_rank=512`, `qk_rope_head_dim=64`, 671B total parameters, 37B active). ([arXiv](https://arxiv.org/abs/2412.19437))

[^6]: **Yang et al., "Gated Delta Networks: Improving Mamba2 with Delta Rule," arXiv:2412.06464 (2024):** Derives the Gated DeltaNet linear recurrence combining data-dependent decay gating with the Householder delta-rule matrix state update. ([arXiv](https://arxiv.org/abs/2412.06464))

[^7]: **vLLM Design Docs, "Hybrid KV Cache Manager":** Documents layer grouping into `KVCacheGroup` instances, the distinction between `KVCacheSpec.page_size_bytes` and group page size, shared physical pool unification, and block allocation for asymmetric hybrids like Gemma 3. ([docs.vllm.ai](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/))

[^8]: **vLLM V1 KV cache utilities and hybrid block sizing @ `5df63a7`:** `vllm/v1/core/kv_cache_utils.py` implements `get_kv_cache_configs` (including the cut to the smallest per-worker block count), layer grouping, `unify_kv_cache_spec_page_size`, `FreeKVCacheBlockQueue`, and `hash_block_tokens`. `Platform._align_hybrid_block_size` raises the attention block size to cover the Mamba state and pads the Mamba page. `CacheConfig` sets the prefix-caching hash (`sha256` by default), `prefix_match_unit`, and `mamba_cache_mode`. ([kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_utils.py), [interface.py#L939](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/platforms/interface.py#L939), [cache.py#L143](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/cache.py#L143))

[^9]: **vLLM V1 worker KV allocation, `vllm/v1/worker/utils.py` @ `5df63a7`:** `allocate_kv_cache` asserts that every `KVCacheTensor` shares one backing allocation, makes a single flat `torch.int8` buffer, and builds per-layer views from each tensor's offset and strides. ([GitHub](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/utils.py#L596))

[^10]: **vLLM V1 Coordinators and Per-Type Managers, `kv_cache_coordinator.py` and `single_type_kv_cache_manager.py`:** Implements `UnitaryKVCacheCoordinator`, `HybridKVCacheCoordinator`, `KVCacheCoordinatorNoPrefixCache`, `FullAttentionManager`, `SlidingWindowManager`, `ChunkedLocalAttentionManager`, `MambaManager`, `_null_block` replacement, and `remove_skipped_blocks`. ([kv_cache_coordinator.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/kv_cache_coordinator.py), [single_type_kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/single_type_kv_cache_manager.py))

[^11]: **vLLM V1 Block Pool and Automatic Prefix Caching, `vllm/v1/core/block_pool.py`:** Manages `KVCacheBlock` reference counts, `BlockHashWithGroupId` lookup maps, `FreeKVCacheBlockQueue` LRU eviction, `cache_salt` isolation via `extra_keys`, and KV event queueing. ([GitHub](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/block_pool.py))

[^12]: **Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," NeurIPS 2024:** Introduces RadixAttention, token-granularity radix-tree prefix caching, node splitting, and LRU leaf eviction. ([arXiv](https://arxiv.org/abs/2312.07104))

[^13]: **SGLang memory cache subsystem @ `baa9bef`:** `default_radix_cache_factory` builds `UnifiedRadixCache` for ordinary models. `UnifiedTreeNode` stamps `last_access_time` from the logical `get_and_increase_time_counter()`, the full-attention component evicts leaves through `heapq`, and `evict` carries `@rank_consensus`. The legacy `RadixCache` and `TreeNode` (`time.monotonic()`, `match_prefix`, `_split_node`) live in `radix_cache.py`. `memory_pool.py` holds `ReqToTokenPool` and `HybridLinearKVPool`, and `allocator/token.py` holds `TokenToKVPoolAllocator`. PR #40313 removed `SWARadixCache` and `MambaRadixCache` on 2026-09-20. ([registry.py#L83](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/registry.py#L83), [unified_tree_core.py#L112](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L112), [base.py#L160](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/unified_cache/components/base.py#L160), [full.py#L205](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/unified_cache/components/full.py#L205), [unified_radix_cache.py#L641](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/unified_radix_cache.py#L641), [rank_consensus_checker.py#L28](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/utils/rank_consensus_checker.py#L28), [radix_cache.py](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/radix_cache.py), [memory_pool.py](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/memory_pool.py), [token.py#L28](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/allocator/token.py#L28), [PR #40313](https://github.com/sgl-project/sglang/pull/40313))

[^14]: **vLLM V1 startup memory profiling and static budget override, `vllm/v1/worker/gpu_worker.py` @ `5df63a7`:** Implements `determine_available_memory()`, `profile_run()`, the allocator split cap that keeps profiled MoE workspaces releasable, and the `--kv-cache-memory-bytes` override path that skips empirical VRAM subtraction while still compiling graphs for `max_num_batched_tokens`. ([gpu_worker.py#L740](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_worker.py#L740), [gpu_worker.py#L683](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_worker.py#L683))

[^15]: **SGLang KV Pool Sizing, `kv_cache_configurator.py`:** Implements `_profile_available_bytes` using `--mem-fraction-static` and runtime slack reservation. ([GitHub](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2688))

[^16]: **NVIDIA DGX B200 specifications and a sample B200 `nvidia-smi` readout:** DGX B200 lists 8 Blackwell GPUs with 1,440 GB total GPU memory and 64 TB/s HBM3e bandwidth, or 180 GB and 8 TB/s per GPU. Modal's GPU glossary shows `nvidia-smi` on a B200 reporting 183359MiB per GPU. ([nvidia.com](https://www.nvidia.com/en-us/data-center/dgx-b200/), [modal.com](https://modal.com/gpu-glossary/host-software/nvidia-smi))

[^17]: **Meta AI, "The Llama 3 Herd of Models," arXiv:2407.21783 (2024):** Specifies the Llama-3-70B dense GQA architecture (80 layers, 64 query heads, 8 KV heads, head dimension 128). ([arXiv](https://arxiv.org/abs/2407.21783))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon, Claude Opus 5.5). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
