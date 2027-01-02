---
title: "PagedAttention Under the Hood: Virtual Memory Without a Hardware TLB"
date: 2026-12-30 04:00:00 -0800
categories: [Systems, GPU Architecture]
tags: [pagedattention, vllm, cuda, gpu, kv-cache, virtual-memory, kernels]
mermaid: true
math: true
---

{% include katex.html %}

Open `nvidia-smi` on a 2022-era LLM server running contiguous KV caches and HBM reads as nearly full, while the decode batch stays small and Streaming Multiprocessors (SMs) sit underused. The memory is reserved, not used.

In their SOSP 2023 paper, Kwon et al. measured how much allocated KV cache actually held real token states in their own reimplementations of Orca-style contiguous allocators (Fig. 2).[^1] Only **20.4% to 38.2%**. Even an impossible oracle (`Orca (Oracle)`) that knows every request's exact output length before generation begins left **61.8%** of KV memory without token state, while max-length pre-allocation (`Orca (Max)`) utilized just **20.4%**. Between 62% and 80% of the KV-cache memory held no token state, capping batch sizes and starving GEMMs downstream.

PagedAttention broke that wall by borrowing virtual memory paging from operating systems, lifting KV utilization to **96.3%** (3.7% waste) and boosting throughput 2x to 4x.[^1] That headline is famous. Less examined is what happens on the GPU when you build virtual memory in user-space CUDA kernels with no hardware Translation Lookaside Buffer (TLB) caching your page table.

[Part 4 of the serving-engine series]({% post_url 2026-12-29-kv-cache-ledger-and-cache-kinds-as-types %}) covered Layer 3's host-side ledger on the CPU. Everything below lives in Layer 4 on the device, where `block_table` indirection collides with warp coalescing, Hopper TMA tiles, Blackwell `gather4`, and the GPU's real hardware MMU.

## Three ways contiguous KV allocation burns HBM

Contiguous attention kernels expect each sequence's keys and values in a flat buffer indexed linearly by token position. Because autoregressive decoding stops only on an end-of-sequence token, a contiguous allocator cannot know at prefill how big that buffer must grow.

That constraint breaks HBM efficiency three ways:

1. **Reserved future slots.** Even an oracle revealing $$S_{\text{final}}$$ at admission forces a contiguous allocator to reserve all $$S_{\text{final}}$$ slots upfront so the tensor never relocates. A 200-token prompt generating 1,800 tokens holds 1,800 empty slots on step 1 and averages about 45% empty reserved capacity over its decode lifetime. Reservation is not the whole story. Fig. 2 charges 25.2% of `Orca (Oracle)`'s KV memory to reservation and 36.6% to external fragmentation and other overhead, which leaves 38.2% average utilization.[^1]
2. **Internal fragmentation from over-estimation.** Without an oracle, engines reserve `max_model_len` (`Orca (Max)`) or round up to powers of two (`Orca (Pow2)`). On Llama-3.1-70B in BF16 (`max_position_embeddings = 131072`, 80 layers, 8 KV heads, `head_dim = 128`), one full-context sequence costs 40 GiB across a TP=4 node (10 GiB per GPU).[^2] Pre-allocating 4,096 tokens for chat turns finishing at 450 tokens wastes nearly 90% of every slab.
3. **External fragmentation between slabs.** As variable-length requests finish and free contiguous slabs, HBM fractures into gaps. A GPU with 12 GiB free in scattered 60 MiB pockets rejects a 128 MiB request unless the runtime stalls the batch to compact memory.

Do not try to dodge pre-allocation by growing slabs dynamically with `cudaMalloc` and `cudaFree`. NVIDIA's programming guide states that managing allocations with `cudaMalloc` and `cudaFree` makes the GPU synchronize across all executing CUDA streams.[^3] Moving to CUDA's stream-ordered allocator (`cudaMallocAsync` and `cudaFreeAsync`) removes the global sync stall, not the contiguity tax.[^3] Doubling a live sequence still copies its entire KV history across HBM and still fragments the pool with mismatched slab sizes.

## Software paging on a GPU, and the TLB you did not get

PagedAttention discards virtual contiguity altogether. The runtime reserves one large physical KV pool at startup, partitioned into fixed-size blocks holding $$B$$ tokens each. Each active sequence carries a compact integer array, `block_tables[seq_idx, logical_block]`, mapping logical token blocks to arbitrary physical block IDs in that pool.[^1]

| OS Virtual Memory | PagedAttention (Software) | `vAttention` (CUDA VMM / UVM) |
| :--- | :--- | :--- |
| Virtual address space | Logical token slots $$0 \dots S-1$$ | Contiguous `cuMemAddressReserve` range |
| Physical page frame | Fixed KV block ($$B$$ tokens) | GPU physical page (2 MiB stock; 64-256 KiB patched) |
| Page table | `int32 block_tables[num_seqs, max_blocks]` in HBM | GPU hardware page tables in driver |
| Demand allocation | CPU ledger pops free block ID (no driver call) | `cuMemMap` / `vMemMap` host driver call |
| Fork + Copy-on-Write | Refcounts + block copy (V0 `copy_blocks` kernel; V1 `copy_kv_cache_blocks_inplace`) | Virtual aliasing via `cuMemMap` (page-aligned) |
| Translation cache | **None in hardware** (L1/L2 data cache only) | GPU hardware L1/L2 TLB |

Copy-on-Write follows directly from that software page table. During beam search, parallel sampling, or shared system prompts, multiple sequences point their `block_table` entries at the same physical block IDs while the ledger increments reference counts.[^1] Shared blocks stay read-only. In the original vLLM design, when diverging paths appended into a shared tail block (`refcount > 1`), the engine allocated one free block, copied the old one with a `copy_blocks` CUDA kernel in `csrc/cache_kernels.cu`, decremented the old refcount, and flipped one `int32` entry. vLLM removed that unused op in December 2025 ([#30967](https://github.com/vllm-project/vllm/pull/30967)). At the series pin (`5df63a7`), V1 needs copy-on-write only when a prefix-cache hit ends inside a block. The KV cache manager redirects the shared tail to a private block, and the worker copies it with `copy_kv_cache_blocks_inplace`, a batched tensor copy.[^4] Zero driver calls either way. Zero page faults.

Now drop the OS analogy and check the silicon.

On a CPU, dedicated L1/L2 hardware TLBs sit beside address generation and resolve virtual addresses in parallel with virtually indexed L1 cache lookups. NVIDIA GPUs ship with a real hardware MMU and TLB hierarchy too. Microbenchmarking Volta, Jia et al. showed a virtually indexed L1 data cache, a physically indexed L2 cache, and a two-level hardware TLB covering 32 MiB at L1 (via 2 MiB entries) and 8,192 MiB at L2.[^5] Luo et al.'s Hopper microbenchmarks cover the partitioned L2, TMA and `wgmma`, but report no TLB measurements, so the TLB figures in this post are Volta's.[^6]

**PagedAttention does not replace the GPU's hardware MMU. It stacks a second, unaccelerated software translation layer on top of it.**

```mermaid
flowchart LR
    subgraph HW["1. Native Hardware MMU (Contiguous KV)"]
        H1["Kernel VA: base + tok * stride"] --> H2["Hardware L1/L2 TLB"]
        H2 --> H3["Direct HBM/L2 fetch (1 memory op)"]
    end

    subgraph SW["2. PagedAttention (Double Translation)"]
        S1["logical_blk = tok / B"] --> S2["SW load: phys = block_table[logical_blk]"]
        S2 --> S3["64-bit IMAD: base + phys * blk_stride + off"]
        S3 --> S4["Hardware L1/L2 TLB (backing slab)"]
        S4 --> S5["HBM/L2 fetch of K/V (2 dependent ops)"]
    end

    subgraph VA["3. vAttention (Driver-Managed VMM)"]
        V1["Contiguous VA: base + tok * stride"] --> V2["Hardware L1/L2 TLB (64 KiB or 2 MiB)"]
        V2 --> V3["HBM/L2 fetch (32x PTE pressure at 64 KiB)"]
        V4["Host CPU thread: vMemMap / cuMemMap"] -.-> V2
    end
```

vLLM allocates its KV backing slab once at startup. NVIDIA does not document which page size the driver uses for an ordinary allocation, and Jia et al.'s Volta L2 TLB reach of about 8 GiB is smaller than a 40 GiB slab, so the hardware layer is not free either.[^5] Above it, the silicon knows nothing about `block_tables`. Inside the classic PagedAttention kernel's inner loop, threads execute an explicit software page-table walk:

```cpp
const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);
```

At the SASS and SM level, that line levies four concrete taxes per block transition:

1. **Dependent load serialization.** The warp cannot form the physical K or V address until `block_table[block_idx]` returns from L1, L2, or HBM, placing an `LDG.E.32` straight on the critical path ahead of every block's KV loads.
2. **64-bit address arithmetic.** That `static_cast<int64_t>` is mandatory. On an 80 GB H100 holding a 40+ GiB KV slab, `physical_block_number * kv_block_stride` overflows signed 32-bit integers, forcing wider `IMAD.WIDE` instructions and extra 32-bit register pairs to hold live 64-bit base pointers.
3. **Data-cache contention.** Without dedicated TLB SRAM, `block_table` lines compete with K/V vectors for L1/L2 residence. At `B = 16`, the table stays tiny; at `B = 1` across 64 concurrent 32K requests, active `block_tables` swell to **8.0 MiB**, claiming 16% of Hopper's 50 MiB L2 cache just for pointers.
4. **Attention kernel latency overhead.** Kwon et al. measured PagedAttention's decode kernel running **20% to 26% slower** per attention call than FasterTransformer's contiguous kernel due to block-table accesses, extra branches, and variable sequence lengths.[^1] They judged the overhead small because it touches only the attention operator, and vLLM still won end to end.

FlashInfer generalized software page tables into a Block Sparse Row (BSR) layout (`paged_kv_indptr`, `paged_kv_indices`, `paged_kv_last_page_len`), unifying ragged prefill and paged decode.[^7] It also exposed a blind spot in naive page sharing. Pointing 64 requests' `block_tables` at shared system-prompt blocks cuts HBM **capacity** 64x, yet during decode every request still reads those K/V blocks independently through its own query head. You saved VRAM, not HBM bandwidth. FlashInfer's **Cascade Attention** splits shared prefix blocks from per-request suffixes, evaluates the shared prefix once as a batched Tensor Core GEMM across all 64 queries, and merges partial suffix outputs via online log-sum-exp rescaling.[^7]

## Inside `PagedAttention V1` and `V2`: coalescing tricks and Split-K

Open vLLM's classic PagedAttention kernel and the physical tensor shapes look bizarre at first glance. This kernel is history. Its last version lived in [`csrc/libtorch_stable/attention/attention_kernels.cuh` at `258f8de`](https://github.com/vllm-project/vllm/blob/258f8de91f99b40a4dfb234e55a09e9493c6ece8/csrc/libtorch_stable/attention/attention_kernels.cuh), and vLLM deleted the V1 and V2 kernels in July 2026 ([#47361](https://github.com/vllm-project/vllm/pull/47361)). At the pin, decode runs through the V1 attention backends in [`vllm/v1/attention/backends/`](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/attention/backends) (FlashAttention, FlashInfer, Triton and others). The classic kernel still teaches the mechanism, and the cache-write kernel that produces its layout, `reshape_and_cache`, still ships.[^4] Instead of one uniform `[num_blocks, block_size, num_kv_heads, head_size]` layout, `K` and `V` use two completely different memory orders:

- **`K_cache`:** `[num_blocks, num_kv_heads, head_size / x, block_size, x]`, with $$x = 16 / \text{sizeof}(\text{scalar\_t})$$ ($$x = 8$$ elements for FP16 or BF16).
- **`V_cache`:** `[num_blocks, num_kv_heads, head_size, block_size]`.

Both shapes were engineered backwards from the 32-thread warp access pattern needed to pull 100% coalesced 128-byte L2 cache lines during SIMT decode.

Trace the byte offsets lane by lane for BF16 (`sizeof(scalar_t) = 2`, $$x = 8$$ elements = 16 bytes), `HEAD_SIZE = 128`, and `BLOCK_SIZE = 16`.

In the $$QK^T$$ dot product, one 32-lane warp computes dot products between a single query vector $$q \in \mathbb{R}^{128}$$ and all 16 key tokens in a block concurrently. Lanes split into cooperative **thread groups**:

$$\text{THREAD\_GROUP\_SIZE} = \max\left(\frac{\text{WARP\_SIZE}}{\text{BLOCK\_SIZE}}, 1\right) = \frac{32}{16} = 2$$

That gives 16 thread groups per warp, one per token. The 2 lanes inside each thread group split one 16-byte `x = 8` chunk in half:

$$\text{VEC\_SIZE} = \max\left(\frac{16}{\text{THREAD\_GROUP\_SIZE} \times \text{sizeof}(\text{scalar\_t})}, 1\right) = \frac{16}{2 \times 2} = 4\text{ elements (8 bytes)}$$

If `K_cache` used a plain `[block_size, head_size]` layout, adjacent tokens would sit 256 bytes apart. When 16 thread groups issue their first 8-byte loads simultaneously, their addresses jump across 4,096 bytes in 256-byte strides, shattering memory coalescing.

Splitting `head_size` into `[head_size / x, block_size, x]` eliminates the stride. Fix outer slice `v_idx` in `[0, 16)`. The trailing `[block_size, x]` dims pack token 0's 16-byte slice directly beside token 1's slice through token 15. When lanes 0 through 31 issue their load for `v_idx`:
- Lane 0 (token 0, sub-lane 0) reads bytes `[0..7]`; lane 1 (token 0, sub-lane 1) reads `[8..15]`.
- Lane 2 (token 1, sub-lane 0) reads bytes `[16..23]`; lane 3 reads `[24..31]`.
- Lane 31 (token 15, sub-lane 1) reads bytes `[248..255]`.

One warp instruction fetches **256 contiguous bytes**: two full 128-byte L2 cache lines (eight 32-byte HBM sectors), zero wasted bytes. At `BLOCK_SIZE = 32`, `THREAD_GROUP_SIZE` drops to 1, `VEC_SIZE` widens to 8 elements (`uint4` / `LDG.128`), and the warp fetches **512 contiguous bytes** per issue. After 16 slices, one `__shfl_xor_sync` sums each thread group's partial dot product.

Now check $$PV$$. Output dimension $$o_d = \sum_t p_t V_{d, t}$$ reduces across **tokens** $$t$$ for a fixed head coordinate $$d$$. Putting `block_size` innermost in `[num_blocks, num_kv_heads, head_size, block_size]` places all 16 tokens for coordinate $$d$$ inside 32 adjacent bytes. Each lane issues a 16-byte `LDG.128` (`V_VEC_SIZE = min(16 / sizeof(scalar_t), BLOCK_SIZE) = 8` BF16 elements), so `NUM_V_VECS_PER_ROW = 16 / 8 = 2` lanes cover one `head_size` row, and 32 lanes cover 16 rows in parallel:
- Lanes 0 and 1 read `d = 0`, tokens `0..7` and `8..15` (bytes `[0..31]`).
- Lanes 2 and 3 read `d = 1`, tokens `0..7` and `8..15` (bytes `[32..63]`).
- Lanes 30 and 31 read `d = 15`, tokens `0..7` and `8..15` (bytes `[480..511]`).

Again, **512 unbroken contiguous bytes** in one `LDG.128` warp transaction, followed by a warp shuffle across the 2 lanes per row.

The kernel below strips template macros and FP8 scaling out of the last version of vLLM's `attention_kernels.cuh` (`258f8de`) while preserving the exact `block_table` indirection, `X = 16 / sizeof(bf16)` vectorization, and coalesced `K`/`V` indexing:[^4]

```cpp
// Condensed walkthrough of vLLM PagedAttention inner-loop memory math
// (BF16 / FP16, HEAD_SIZE=128, BLOCK_SIZE=16, WARP_SIZE=32).
#include <cuda_bf16.h>
#include <stdint.h>

template <int HEAD_SIZE = 128, int BLOCK_SIZE = 16, int NUM_WARPS = 4>
__global__ void paged_attention_decode_walkthrough(
    __nv_bfloat16* __restrict__ out,            // [num_seqs, num_q_heads, HEAD_SIZE]
    const __nv_bfloat16* __restrict__ q,        // [num_seqs, num_q_heads, HEAD_SIZE]
    const __nv_bfloat16* __restrict__ k_cache,  // [num_blocks, num_kv_heads, HEAD_SIZE/8, BLOCK_SIZE, 8]
    const __nv_bfloat16* __restrict__ v_cache,  // [num_blocks, num_kv_heads, HEAD_SIZE, BLOCK_SIZE]
    const int32_t* __restrict__ block_tables,   // [num_seqs, max_num_blocks_per_seq]
    const int32_t* __restrict__ seq_lens,       // [num_seqs]
    const int num_kv_heads,
    const int num_queries_per_kv,
    const int max_num_blocks_per_seq,
    const int64_t k_block_stride,
    const int64_t v_block_stride,
    const float scale) {
  constexpr int WARP_SIZE = 32;
  // 1. Vectorization factor x = 16 / sizeof(bf16) = 8 elements (16-byte LDG.128 unit).
  constexpr int X = 16 / sizeof(__nv_bfloat16);
  // 2. For BLOCK_SIZE=16, 2 lanes collaborate on 1 key token -> 16 tokens in parallel per warp.
  constexpr int THREAD_GROUP_SIZE = (WARP_SIZE / BLOCK_SIZE) > 1 ? (WARP_SIZE / BLOCK_SIZE) : 1;
  constexpr int VEC_SIZE = 16 / (THREAD_GROUP_SIZE * sizeof(__nv_bfloat16)); // 4 bf16 = 8 bytes (uint2)
  constexpr int NUM_VECS_PER_THREAD = HEAD_SIZE / (THREAD_GROUP_SIZE * VEC_SIZE); // 128 / 8 = 16

  const int head_idx = blockIdx.x;
  const int seq_idx = blockIdx.y;
  const int kv_head_idx = head_idx / num_queries_per_kv;
  const int seq_len = seq_lens[seq_idx];
  const int num_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

  const int warp_idx = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  const int tg_idx = lane / THREAD_GROUP_SIZE;     // 0..15: token offset inside the 16-token block
  const int tg_offset = lane % THREAD_GROUP_SIZE;  // 0..1:  half of the 16-byte X=8 slice

  // 3. Per-sequence software page table base pointer (lives in global HBM, cached in L2).
  const int32_t* block_table = block_tables + static_cast<int64_t>(seq_idx) * max_num_blocks_per_seq;

  extern __shared__ float smem[];
  float* logits = smem; // [num_blocks * BLOCK_SIZE]

  // 4. Load this thread's slice of query vector q into registers once before the KV loop.
  uint2 q_vecs[NUM_VECS_PER_THREAD];
  const __nv_bfloat16* q_ptr = q + (static_cast<int64_t>(seq_idx) * gridDim.x + head_idx) * HEAD_SIZE;
  #pragma unroll
  for (int i = 0; i < NUM_VECS_PER_THREAD; ++i) {
    const int d = i * X + tg_offset * VEC_SIZE;
    q_vecs[i] = *reinterpret_cast<const uint2*>(q_ptr + d);
  }

  float qk_max = -1e30f;

  // 5. Warp-strided loop over logical KV blocks: each warp owns disjoint logical blocks.
  for (int block_idx = warp_idx; block_idx < num_blocks; block_idx += NUM_WARPS) {
    // 6. SOFTWARE PAGE TABLE WALK: dependent global-memory load + 64-bit cast to prevent
    //    32-bit stride overflow on multi-GiB KV pools. No hardware TLB caches this lookup.
    const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);

    const __nv_bfloat16* k_block_ptr =
        k_cache + physical_block_number * k_block_stride +
        static_cast<int64_t>(kv_head_idx) * HEAD_SIZE * BLOCK_SIZE;

    float qk = 0.0f;
    #pragma unroll
    for (int i = 0; i < NUM_VECS_PER_THREAD; ++i) {
      // 7. Because K is [HEAD_SIZE/X, BLOCK_SIZE, X], lanes 0..31 read bytes [0..255]
      //    contiguously for slice i: two full 128-byte L2 cache lines, 100% coalesced.
      const int k_elem_offset = (i * BLOCK_SIZE + tg_idx) * X + tg_offset * VEC_SIZE;
      const uint2 k_raw = *reinterpret_cast<const uint2*>(k_block_ptr + k_elem_offset);

      const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_vecs[i]);
      const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
      #pragma unroll
      for (int j = 0; j < VEC_SIZE / 2; ++j) {
        float2 qf = __bfloat1622float2(q2[j]);
        float2 kf = __bfloat1622float2(k2[j]);
        qk += qf.x * kf.x + qf.y * kf.y;
      }
    }

    // 8. Reduce partial dot product across the 2 lanes of this thread group.
    qk += __shfl_xor_sync(0xffffffff, qk, 1);
    const int token_idx = block_idx * BLOCK_SIZE + tg_idx;
    if (tg_offset == 0) {
      // Padded slots in the last block get 0 so the P*V pass never reads uninitialized SMEM.
      const bool valid = token_idx < seq_len;
      qk *= scale;
      logits[token_idx] = valid ? qk : 0.0f;
      if (valid) qk_max = fmaxf(qk_max, qk);
    }
  }

  // (Block-wide max reduction and softmax normalization over logits[0..seq_len-1] omitted.
  //  vLLM also zeroes V for the padded tail tokens so 0 * garbage cannot produce NaN.)
  __syncthreads();

  // 9. P * V phase: V is [HEAD_SIZE, BLOCK_SIZE] so 16 tokens for one head dim sit contiguous.
  //    V_VEC_SIZE=8 bf16 (16B = uint4 / LDG.128), 2 lanes cover 1 row -> 16 rows per warp step.
  constexpr int V_VEC_SIZE = 8;
  constexpr int NUM_V_VECS_PER_ROW = BLOCK_SIZE / V_VEC_SIZE;       // 2
  constexpr int NUM_ROWS_PER_ITER = WARP_SIZE / NUM_V_VECS_PER_ROW; // 16
  constexpr int NUM_ROWS_PER_THREAD = HEAD_SIZE / NUM_ROWS_PER_ITER; // 8

  const int row_base = lane / NUM_V_VECS_PER_ROW;          // 0..15
  const int v_vec_idx = lane % NUM_V_VECS_PER_ROW;         // 0..1 (tokens 0..7 vs 8..15)
  float accs[NUM_ROWS_PER_THREAD] = {0.0f};

  for (int block_idx = warp_idx; block_idx < num_blocks; block_idx += NUM_WARPS) {
    // 10. Second software page-table walk for V (unless cached in registers/SMEM from K pass).
    const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);
    const __nv_bfloat16* v_block_ptr =
        v_cache + physical_block_number * v_block_stride +
        static_cast<int64_t>(kv_head_idx) * HEAD_SIZE * BLOCK_SIZE;

    const float* p_block = logits + block_idx * BLOCK_SIZE + v_vec_idx * V_VEC_SIZE;

    #pragma unroll
    for (int r = 0; r < NUM_ROWS_PER_THREAD; ++r) {
      const int head_dim = row_base + r * NUM_ROWS_PER_ITER;
      // 11. All 32 lanes issue 16-byte LDG.128 over 512 contiguous bytes (16 rows x 32 bytes).
      const uint4 v_raw = *reinterpret_cast<const uint4*>(
          v_block_ptr + head_dim * BLOCK_SIZE + v_vec_idx * V_VEC_SIZE);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
      #pragma unroll
      for (int j = 0; j < V_VEC_SIZE / 2; ++j) {
        float2 vf = __bfloat1622float2(v2[j]);
        accs[r] += p_block[2 * j] * vf.x + p_block[2 * j + 1] * vf.y;
      }
    }
  }
  // (Final warp shuffle across NUM_V_VECS_PER_ROW=2 and cross-warp SMEM reduction write `out`.)
}
```

Lines 6 and 10 expose two structural costs. First, coalesced decode reads require a scatter-transpose kernel (`reshape_and_cache` in `csrc/cache_kernels.cu`) on every write to pack linear GEMM outputs into 5D `K` and transposed 4D `V` blocks.[^4] Second, as [The KV Cache Has No ABI]({% post_url 2026-08-18-the-kv-cache-has-no-abi %}) showed, every attention backend stamps its load instruction into tensor memory. `PagedAttention V1/V2` needed 5D `K` and transposed `V` because it is a **SIMT CUDA-core kernel** streaming straight into registers. Tensor Core decode kernels in FlashAttention-2/3 and FlashInfer pack GQA query heads (8 per KV head on Llama-3.1-70B) into the `M` dimension of an MMA, stage 2D `[block_size, head_dim]` tiles into swizzled SMEM via `cp.async` or TMA, and use plain 4D NHD or HND layouts instead.[^7]

### Why `PagedAttention V1` starves Hopper SMs, and how `V2` (Split-K) saves it

`PagedAttention V1` launched `dim3 grid(num_heads, num_seqs, 1)`: one CTA per `(head, seq)` pair, looping serially over that sequence's entire KV cache.

That grid collapses at low batch size and long context. Take a hypothetical V1 launch on a TP=4 H100 SXM5 running Llama-3.1-70B (132 SMs, 16 query heads per GPU): 4 concurrent users decoding 32K contexts would launch just $$16 \times 4 = 64$$ thread blocks. **More than half the chip would sit idle**, and each CTA would pin a 32K-float `logits` array (128 KiB) in SMEM, capping occupancy at one CTA per SM. vLLM's dispatcher never ran V1 that far. The heuristic below sent anything over 8,192 tokens to V2.

`PagedAttention V2` fixed SM starvation with sequence-level parallelism ([#1348](https://github.com/vllm-project/vllm/pull/1348), October 2023), the same split-K reduction Dao et al. describe as **Flash-Decoding**.[^8] `V2` sliced each sequence along `grid.z` into `_PARTITION_SIZE = 512`-token chunks:

$$\text{num\_partitions} = \left\lceil \frac{S}{512} \right\rceil$$

On our 4-sequence, 32K batch, `grid.z` becomes 64, expanding the grid from 64 to $$16 \times 4 \times 64 = 4{,}096$$ CTAs while shrinking per-CTA `logits` SMEM from 128 KiB to 2 KiB. Each partition writes its local max logit $$m_p$$, local denominator $$\ell_p = \sum_{t \in p} e^{s_t - m_p}$$, and partial output $$o_p$$ to scratch buffers (`max_logits`, `exp_sums`, `tmp_out`). A second kernel, `paged_attention_v2_reduce_kernel`, merges partitions via online-softmax rescaling:

$$M = \max_p m_p, \qquad O = \frac{\sum_p \ell_p \cdot e^{m_p - M} \cdot o_p}{\sum_p \ell_p \cdot e^{m_p - M}}$$

When concurrency is already high, `V2`'s extra launch and global scratch round-trips cost more than they save. So vLLM's V0 dispatcher switched dynamically ([`paged_attn.py` in v0.6.0](https://github.com/vllm-project/vllm/blob/v0.6.0/vllm/attention/ops/paged_attn.py#L119-L127)):[^4]

```python
use_v1 = (
    max_seq_len <= 8192
    and (max_num_partitions == 1 or num_seqs * num_heads > 512)
)
```

Above 8,192 tokens, `V1`'s logits buffer would exceed 32 KiB per CTA (8,192 × 4 bytes), and the source comment says V2 runs there "to avoid shared memory shortage". Below 8,192 tokens, `num_seqs * num_heads > 512` means at least 513 CTAs, about 3.9 per H100 SM, enough parallel work that V1 can skip V2's reduction pass.

## The block-size tension: fragmentation vs. TMA and `gather4`

Kwon et al.'s 2023 A100 sweep (§7.2) found block sizes 16 to 128 performed best on ShareGPT. On Alpaca only 16 and 32 worked well, because sequences became shorter than the block. Blocks that are too small "may not fully utilize the GPU's parallelism". They settled on `B = 16` as vLLM's default, and it is still the default at the pin.[^1][^4]

Four competing forces pull on that `B = 16` default on Hopper and Blackwell:

1. **Prefix-caching resolution pulls `B` toward 1.** When two prompts share a 250-token instruction, `B = 16` matches 240 tokens and recomputes 10; `B = 128` matches 128 and recomputes 122. SGLang and FlashInfer even support `page_size = 1` for token-granular radix trees and sparse tree masks, cutting tail waste to 0.00%.[^7]
2. **Tail internal fragmentation pulls `B` down.** Every active sequence wastes $$(B - 1)/2$$ token slots on average inside its final block across all layers. Going from `B = 16` to `B = 256` multiplies tail HBM waste roughly 16x on short batches.
3. **Hopper TMA (`cp.async.bulk.tensor`) and `WGMMA` pull `B` up, but only for prefill-shaped work.** FlashAttention-3 (`SM90`) reaches up to 740 TFLOPs/s in FP16 and close to 1.2 PFLOPs/s in FP8 by dedicating producer warps to Hopper's hardware **Tensor Memory Accelerator (TMA)** via `cp.async.bulk.tensor`, streaming whole 2D tiles into swizzled SMEM while consumer warpgroups execute asynchronous `WGMMA` instructions.[^9] Check `get_pagedkv_tma` in FlashAttention-3's `hopper/flash_api.cpp`:[^10]

```cpp
// Dao-AILab/flash-attention @ c840ef8: hopper/flash_api.cpp, get_pagedkv_tma().
// kBlockM and kBlockN come from tile_size_fwd_sm90(...), the same config the kernel launches with.
// Heuristic: when seqlen_q <= kBlockM, we're not compute bound, and somehow using TMA is slower,
// at least for MLA.
return params.page_size % kBlockN == 0 && params.seqlen_q * (params.h / params.h_k) > kBlockM;
```

Both conditions matter. For `head_dim = 128`, `tile_size_fwd_sm90` sets `kBlockM = 128` and `kBlockN = 128` for causal or local BF16 attention, 176 for non-causal BF16, and 224 for FP8. So `B = 16` and `B = 64` never pass the modulo check, and `B = 128` passes only for causal BF16. Hopper's TMA moves contiguous 2D boxes, and one descriptor cannot jump between scattered pages mid-tile. The second condition rules out decode entirely. One query token times a GQA group of 8 (Llama-3.1-70B) is 8 rows, far below `kBlockM = 128`, so FA3 skips paged TMA for single-token decode at any page size. Without TMA, FA3's `PagedKVManager` loads paged K/V with thread-issued `cp.async` (`LDGSTS`), spending warp issue slots on address generation.[^10] On Hopper, paged TMA is a prefill and chunked-prefill optimization that needs `B` to be a multiple of `kBlockN`.

4. **Blackwell (`SM100`) `.tile::gather4` narrows the gap without erasing it.** Blackwell's 5th-generation Tensor Cores (`tcgen05.mma` plus 256 KiB per-SM Tensor Memory, TMEM) add `cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes`.[^11] Instead of one contiguous box, `.tile::gather4` takes one column anchor and four runtime row indices `{col_idx, r0, r1, r2, r3}` to gather four non-contiguous rows directly into SMEM in one TMA issue.[^11] That gives smaller blocks a TMA path Hopper lacks. Still, filling a 128-row `tcgen05` tile at `B = 1` demands 32 `gather4` issues and 128 software `block_table` loads, whereas `B = 128` takes one descriptor and one lookup.

## Why `vAttention` asked: GPUs already have an MMU

Software page tables force every new attention kernel, Tensor Core ISA (`WGMMA`, `tcgen05`), and model variant to re-implement `block_table` indirection and TMA fallbacks. Yet every GPU already has a hardware MMU and TLB on the die.

Prabhu et al. (ASPLOS 2025) put that question to the test in **vAttention**.[^12] CUDA's Driver Virtual Memory Management (VMM) API separates virtual reservation from physical backing across four calls:[^13] `cuMemAddressReserve` reserves contiguous virtual addresses (zero physical HBM), `cuMemCreate` allocates a physical handle (`CUmemGenericAllocationHandle`), `cuMemMap` binds that handle into the virtual range, and `cuMemSetAccess` grants GPU access permissions.

`vAttention` reserves a contiguous `max_model_len` virtual buffer per request slot upfront and maps physical pages on demand as tokens grow.[^12] Attention kernels see flat, contiguous tensors. The non-paged kernels of FlashAttention-2, FlashAttention-3, and FlashInfer run unchanged with zero `block_table` reads. Prabhu et al. measured up to **1.99x higher decode throughput** than vLLM's PagedAttention kernel, and up to **1.18x and 1.23x higher end-to-end throughput** than the paged kernels of FlashAttention-2 and FlashInfer. With FlashAttention-3, which shipped without paging support, vAttention delivered 1.26x to 1.5x the throughput of paged FlashAttention-2.[^12]

That speedup is genuine. Three hardware and driver traps still stop `vAttention` from replacing `PagedAttention` in production fleets.

### Trap 1: 2 MiB CUDA VMM granularity vs. GQA and Tensor Parallelism

Stock CUDA VMM maps physical memory in **2 MiB** pages (2,097,152 bytes). vAttention's API table notes that the `cu*` calls "support only 2MB pages".[^12] The driver reference documents the query, `cuMemGetAllocationGranularity`, but not the values it returns.[^13] You cannot map 16 KiB physical pages through stock CUDA VMM.

On a modern GQA model sharded across Tensor Parallelism, 2 MiB is brutally coarse. Run the numbers for **Llama-3.1-70B** (`L = 80` layers, `H_kv = 8` KV heads, `head_dim = 128`, BF16) at **TP=4** (4x H100 80 GB, ~40 GiB KV budget per GPU):[^2]
- Each GPU holds $$8 / 4 = 2$$ KV heads per layer.
- One token's `K` (or `V`) vector in one layer is $$2 \times 128 \times 2 = 512\text{ bytes}$$.
- Because contiguous FlashAttention expects separate `K` and `V` buffers per layer, one 2 MiB physical page mapped to a single layer's `K` buffer spans:

$$\frac{2{,}097{,}152\text{ bytes}}{512\text{ bytes/token}} = 4{,}096\text{ tokens per page}$$

On token one of a fresh request, mapping one 2 MiB page to each of the 160 tensors (80 layers, separate `K` and `V`) consumes **320 MiB per GPU** (1.25 GiB across TP=4), wasting **87.5%** on a 512-token prompt. At TP=8 (1 KV head/GPU, 256 bytes/token), one 2 MiB page spans **8,192 tokens**, still burning 320 MiB/GPU (2.5 GiB cluster-wide) for a 50-token prompt. Even packing `K` and `V` together leaves 2,048 tokens per page at TP=4.

Prabhu et al. hit this wall directly. `microsoft/vattention` forks and patches NVIDIA's Linux `open-gpu-kernel-modules` UVM driver (`nvidia-vattn-uvm-driver`) to expose **64 KiB, 128 KiB, and 256 KiB** physical page groups (`vMemReserve`, `vMemCreate`, `vMemMap`).[^12][^14] At 64 KiB on TP=4 Llama-3.1-70B, one page drops to 128 tokens. That works in a research cluster, but maintaining an out-of-tree GPU kernel driver across production fleets and rebasing on every NVIDIA security update is a heavy operational tax to dodge a `block_table` load.

### Trap 2: Host-CPU driver latency on the mapping path

Allocating a PagedAttention block pops an integer from a CPU free list in nanoseconds. Growing a `vAttention` buffer crosses into the OS kernel driver to update GPU page tables. Prabhu et al. measured these per-call host latencies (Table 3). The last two rows are this post's arithmetic on them:[^12]

| Operation | Stock CUDA VMM (2 MiB) | `vAttention` 64 KiB | `vAttention` 128 KiB | `vAttention` 256 KiB |
| :--- | :---: | :---: | :---: | :---: |
| Virtual reserve (`cuMemAddressReserve` / `vMemReserve`) | $$2\ \mu\text{s}$$ | $$18\ \mu\text{s}$$ | $$17\ \mu\text{s}$$ | $$16\ \mu\text{s}$$ |
| Physical handle (`cuMemCreate` / `vMemCreate`) | $$29\ \mu\text{s}$$ | $$1.7\ \mu\text{s}$$ | $$2.0\ \mu\text{s}$$ | $$2.1\ \mu\text{s}$$ |
| Map to VA (`cuMemMap` / `vMemMap` with access) | $$2\ \mu\text{s}$$ | $$8.0\ \mu\text{s}$$ | $$8.5\ \mu\text{s}$$ | $$9.0\ \mu\text{s}$$ |
| Enable access (`cuMemSetAccess`) | $$38\ \mu\text{s}$$ | integrated | integrated | integrated |
| **Total map + enable (pre-allocated handle)** | **$$40\ \mu\text{s}$$** | **$$8.0\ \mu\text{s}$$** | **$$8.5\ \mu\text{s}$$** | **$$9.0\ \mu\text{s}$$** |
| **160 tensors (80L K+V) synchronous growth** | **6.40 ms** | **1.28 ms** | **1.36 ms** | **1.44 ms** |

Crossing one page boundary on Llama-3.1-70B triggers **160 mappings per GPU**. Even with pre-allocated physical handles, stock 2 MiB `cuMemMap + cuMemSetAccess` takes **6.40 ms** synchronously on the host (11.04 ms if `cuMemCreate` runs inline). Even patched 64 KiB `vMemMap` takes **1.28 ms** per page growth; admitting a 4,096-token prompt (32 pages across 160 tensors = 5,120 mappings) burns **40.96 ms** if synchronous.

`vAttention` hides this behind **overlapped allocation** (a background CPU thread pre-maps the next page while the GPU decodes) and **deferred reclamation** (finished requests leave mappings warm for incoming slots).[^12] Steady-state single-token decode gives the background thread plenty of lead time. Bursty prefill arrivals can drain that pre-mapped buffer and push driver latency right back onto TTFT.

### Trap 3: Coarse prefix sharing, not TLB reach

Dropping physical pages 32x from 2 MiB to 64 KiB multiplies page table entries (PTEs) for a 40 GiB KV pool from **20,480** to **655,360**. That looks like a TLB trap. On Volta, Jia et al. measured an L1 TLB reach of 32 MiB with 2 MiB entries, and a 1,029-cycle access when both L2 and the TLB miss.[^5] vAttention tested the fear directly and found no trap. Attention kernel latency "remains largely unaffected" with 64 KB pages compared with 2 MB pages, and the result held for Llama-3-70B and GPT-3-175B (§7.6.3). The authors credit attention's regular access pattern.[^12]

Prefix sharing is the real limit. Unlike `cudaMallocManaged` (which lacks aliasing), `cuMemMap` and `vMemMap` can alias multiple virtual buffers onto one physical page for shared prefixes or Copy-on-Write.[^12] Yet sharing granularity remains welded to the hardware page size (128 tokens at 64 KiB, or 4,096 tokens at stock 2 MiB), and virtual aliasing only deduplicates HBM capacity, never FlashInfer Cascade's shared-prefix read bandwidth. The moment your kernel becomes prefix-aware to batch shared reads across queries, the "zero kernel modification" premise is already gone.

## Quantifying the trade-off on Llama-3.1-70B (TP=4)

Put concrete numbers on these competing forces for **Llama-3.1-70B (BF16, TP=4)** across software block sizes `B = 1` through `256`, `vAttention` 64 KiB pages, and stock 2 MiB CUDA VMM pages. Every value in the first table below comes from this Python model. The second table is direct arithmetic on the same constants:

```python
import math
import random

# 1. Llama-3.1-70B (BF16) sharded at TP=4 (e.g., 4x H100 80 GB).
LAYERS = 80
H_Q_TOTAL, H_KV_TOTAL, TP = 64, 8, 4
H_Q = H_Q_TOTAL // TP    # 16 query heads per GPU
H_KV = H_KV_TOTAL // TP  # 2 KV heads per GPU
HEAD_DIM = 128
DTYPE_BYTES = 2          # BF16

K_OR_V_BYTES_PER_TOK = H_KV * HEAD_DIM * DTYPE_BYTES   # 512 B per tensor per layer
KV_BYTES_PER_TOK_LAYER = 2 * K_OR_V_BYTES_PER_TOK      # 1,024 B (1 KiB) per layer
KV_BYTES_PER_TOK_ALL = LAYERS * KV_BYTES_PER_TOK_LAYER # 81,920 B (80 KiB) across 80 layers

# 2. Fixed-seed mixed-length batches (N=64 concurrent requests):
#    short chat regime (mean 670.8 tokens) and long-context regime (mean 12,897.3 tokens).
rng = random.Random(42)
short_batch = [max(64, min(2048, int(rng.lognormvariate(math.log(512), 0.75)))) for _ in range(64)]
long_batch = [max(2048, min(32768, int(rng.lognormvariate(math.log(12288), 0.55)))) for _ in range(64)]

def batch_waste(lengths, block_tokens):
    used = sum(lengths)
    alloc = sum(math.ceil(s / block_tokens) * block_tokens for s in lengths)
    waste_tokens = alloc - used
    return 100.0 * waste_tokens / alloc, (waste_tokens * KV_BYTES_PER_TOK_ALL) / (1024 ** 2)

# 3. Compare software PagedAttention block sizes vs. hardware VMM physical pages (separate K/V).
configs = [
    ("Paged B=1", 1, True),
    ("Paged B=16", 16, True),
    ("Paged B=32", 32, True),
    ("Paged B=64", 64, True),
    ("Paged B=128", 128, True),
    ("Paged B=256", 256, True),
    ("vAttn 64 KiB (sep K/V)", (64 * 1024) // K_OR_V_BYTES_PER_TOK, False),
    ("CUDA VMM 2 MiB (sep K/V)", (2 * 1024 * 1024) // K_OR_V_BYTES_PER_TOK, False),
]

for name, B, is_sw in configs:
    k_blk_kib = (B * K_OR_V_BYTES_PER_TOK) / 1024
    all80_mib = (B * KV_BYTES_PER_TOK_ALL) / (1024 ** 2)
    sw_pct, sw_mib = batch_waste(short_batch, B)
    lw_pct, _ = batch_waste(long_batch, B)
    if is_sw:
        blks_32k = math.ceil(32768 / B)
        tbl_64_kib = (64 * blks_32k * 4) / 1024
        hops_128 = math.ceil(128 / B)
        tma64_pct = 100.0 * min(B, 64) / 64
        tma128_pct = 100.0 * min(B, 128) / 128
        # 4. Per-layer CTA-level int32 block_table reads (16 Q-head CTAs * 4 B) vs. physical KV bytes.
        cta_idx_tax_pct = 100.0 * (H_Q * 4) / (B * KV_BYTES_PER_TOK_LAYER)
    else:
        tbl_64_kib, hops_128, tma64_pct, tma128_pct, cta_idx_tax_pct = 0.0, 1, 100.0, 100.0, 0.0
    print(f"{name:<25} B={B:>4d} K={k_blk_kib:>6.1f}KiB 80L={all80_mib:>6.2f}MiB "
          f"Short={sw_pct:>5.2f}% ({sw_mib:>7.1f}MiB) Long={lw_pct:>5.2f}% "
          f"Tbl={tbl_64_kib:>6.1f}KiB Hops128={hops_128:>3d} "
          f"TMA64={tma64_pct:>5.1f}% TMA128={tma128_pct:>5.1f}% IdxTax={cta_idx_tax_pct:>5.3f}%")
```

On one TP=4 H100 GPU (80 KiB per token across 80 layers; short batch spanning 107 to 2,048 tokens with mean 670.8; long batch spanning 2,946 to 32,768 tokens with mean 12,897.3):

| Scheme | Tokens / Block | K Block (1L) | All 80L (K+V) | Short Batch Waste (64 seqs) | Long Batch Waste (64 seqs) | `block_table` (64x32K) | Page Hops / 128-Tile | Single-Box TMA (64 / 128) | CTA Index-to-KV Tax |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paged `B = 1`** | 1 | 0.5 KiB | 0.08 MiB | 0.00% (0.0 MiB) | 0.00% | 8,192 KiB | 128 | 1.6% / 0.8% | 6.250% |
| **Paged `B = 16`** | 16 | 8.0 KiB | 1.25 MiB | 1.09% (37.0 MiB) | 0.06% | 512 KiB | 8 | 25.0% / 12.5% | 0.391% |
| **Paged `B = 32`** | 32 | 16.0 KiB | 2.50 MiB | 2.14% (73.3 MiB) | 0.11% | 256 KiB | 4 | 50.0% / 25.0% | 0.195% |
| **Paged `B = 64`** | 64 | 32.0 KiB | 5.00 MiB | 4.57% (160.8 MiB) | 0.22% | 128 KiB | 2 | **100%** / 50.0% | 0.098% |
| **Paged `B = 128`** | 128 | 64.0 KiB | 10.00 MiB | 7.85% (285.8 MiB) | 0.47% | 64 KiB | **1** | **100% / 100%** | 0.049% |
| **Paged `B = 256`** | 256 | 128.0 KiB | 20.00 MiB | 14.87% (585.8 MiB) | 0.88% | 32 KiB | **1** | **100% / 100%** | 0.024% |
| **`vAttention` 64 KiB** | 128 | 64.0 KiB | 10.00 MiB | 7.85% (285.8 MiB) | 0.47% | 0 KiB | **1** | **100% / 100%** | 0.000% |
| **CUDA VMM 2 MiB** | 4,096 | 2,048 KiB | 320.00 MiB | **83.62% (17,125.8 MiB)** | **12.00%** | 0 KiB | **1** | **100% / 100%** | 0.000% |

Pair that with the per-decode-step translation workload for one 32,768-token sequence across 80 layers (16 non-fused query-head CTAs per layer) and the hardware PTE count for a 40 GiB KV pool:

| Configuration | Logical Blocks / 32K Seq | CTA Lookups / Step / Seq | Layer Index Traffic vs. 32 MiB KV | 40 GiB Pool Hardware PTEs |
| :--- | :---: | :---: | :---: | :---: |
| **Paged `B = 1`** | 32,768 | 41,943,040 | 2,048 KiB (6.250%) | 20,480 (if mapped with 2 MiB pages) |
| **Paged `B = 16`** | 2,048 | 2,621,440 | 128 KiB (0.391%) | 20,480 (if mapped with 2 MiB pages) |
| **Paged `B = 64`** | 512 | 655,360 | 32 KiB (0.098%) | 20,480 (if mapped with 2 MiB pages) |
| **Paged `B = 128`** | 256 | 327,680 | 16 KiB (0.049%) | 20,480 (if mapped with 2 MiB pages) |
| **`vAttention` 64 KiB** | 0 (HW MMU) | 0 | 0 KiB | **655,360** (64 KiB UVM) |
| **CUDA VMM 2 MiB** | 0 (HW MMU) | 0 | 0 KiB | 20,480 (2 MiB VMM) |

The numbers draw three hard operational lines:

- **Do not default to `B = 1` for long-context decode.** Zero fragmentation hides 8.0 MiB of page tables competing for Hopper's 50 MiB L2 cache, 41.9 million CTA lookups per step per sequence, and 128 page hops per 128-row tile. Reserve `B = 1` for radix-tree or sparse-tree workloads running GQA-fused FlashInfer kernels.
- **Stock 2 MiB CUDA VMM fails on TP-sharded GQA.** Wasting **83.62%** (16.72 GiB per GPU) on a 64-sequence short batch and **12.00%** even at 12.9K mean context recreates the 2022 contiguous-allocation failure.
- **`B = 64` and `B = 128` are the better long-context defaults.** Moving from `B = 16` to `B = 64` adds just 123.8 MiB of tail waste across a 64-sequence short batch (0.3% of a 40 GiB KV pool) and 0.22% at long context, while cutting `block_table` lookups 4x. Going to `B = 128` adds another 125 MiB on short batches (0.47% at long context) and shrinks translation traffic to 0.049% of KV bytes. On Hopper, `B = 128` also matches FlashAttention-3's `kBlockN` for causal BF16 at `head_dim = 128`, which its paged TMA path needs for prefill. Single-token decode does not take that path at any block size.

## What it would take for the hardware MMU to win

Software `block_table` paging is a workaround for two gaps in today's GPU memory stack.

If NVIDIA shipped native 64 KiB granularity in stock CUDA VMM (no out-of-tree UVM driver fork) and added a stream-ordered, device-triggerable batch remap primitive so 160 layers remap without host round-trips, `vAttention` would become hard to beat on dense attention.

Even then, software page tables will not vanish. Hybrid models mixing sliding windows, state-space recurrences, and MLA need unified byte slabs that recycle physical slots across incompatible layer geometries without touching the OS driver (see [The KV Cache Ledger]({% post_url 2026-12-29-kv-cache-ledger-and-cache-kinds-as-types %})). Shared-prefix traffic needs FlashInfer Cascade's hierarchical metadata to avoid reading identical system prompts 64 times per step, and speculative decoding plus sparse attention index arbitrary non-contiguous token subsets inside a sequence.

Until stock CUDA VMM offers fine-grained, batch-remappable mappings, stop clinging to the `B = 16` default inherited from 2023 Ampere SIMT kernels. Align `block_size` to your kernel's KV tile (a multiple of `kBlockN`, which is 128 for FlashAttention-3's causal BF16 prefill at `head_dim = 128`), fuse GQA query heads so software page-table loads amortize across the group, and let the hardware TLB translate the flat backing slab underneath.

## References

[^1]: **Efficient Memory Management for Large Language Model Serving with PagedAttention:** Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica, SOSP 2023 (arXiv:2309.06180). Fig. 2 breakdown of KV-cache memory in the authors' Orca-style baselines (20.4% to 38.2% token states) and vLLM (96.3%), the §7.1 kernel microbenchmark (20% to 26% higher attention latency than FasterTransformer), and the §7.2 block-size study. ([arXiv](https://arxiv.org/abs/2309.06180))

[^2]: **Llama-3.1-70B Model Architecture (`config.json`):** Meta AI. 80 transformer layers, 64 query attention heads, 8 GQA KV heads, `head_dim = 128`, `bfloat16`, `max_position_embeddings = 131072`. ([Hugging Face](https://huggingface.co/meta-llama/Llama-3.1-70B))

[^3]: **NVIDIA CUDA Programming Guide, §4.3 Stream-Ordered Memory Allocator:** "Managing memory allocations using cudaMalloc and cudaFree causes the GPU to synchronize across all executing CUDA streams", and the stream-ordered `cudaMallocAsync`/`cudaFreeAsync` alternative. ([NVIDIA Docs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html))

[^4]: **vLLM PagedAttention and KV cache kernels, historical and at the pin:** The classic kernels as last shipped at `258f8de` ([`attention_kernels.cuh`](https://github.com/vllm-project/vllm/blob/258f8de91f99b40a4dfb234e55a09e9493c6ece8/csrc/libtorch_stable/attention/attention_kernels.cuh#L130), [`paged_attention_v1.cu`](https://github.com/vllm-project/vllm/blob/258f8de91f99b40a4dfb234e55a09e9493c6ece8/csrc/libtorch_stable/attention/paged_attention_v1.cu#L89), [`paged_attention_v2.cu`](https://github.com/vllm-project/vllm/blob/258f8de91f99b40a4dfb234e55a09e9493c6ece8/csrc/libtorch_stable/attention/paged_attention_v2.cu#L46)), deleted in [#47361](https://github.com/vllm-project/vllm/pull/47361). The `use_v1` heuristic and `_PARTITION_SIZE = 512` in [v0.6.0 `paged_attn.py`](https://github.com/vllm-project/vllm/blob/v0.6.0/vllm/attention/ops/paged_attn.py#L119-L127). The last [`copy_blocks_kernel`](https://github.com/vllm-project/vllm/blob/dd424571c8edaf7c68fe4ff400da8ef9f26a1e48/csrc/cache_kernels.cu#L75), removed in [#30967](https://github.com/vllm-project/vllm/pull/30967). At the pin `5df63a7`: [`reshape_and_cache`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/csrc/cache_kernels.cu#L773), the [partial-hit CoW redirect](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/single_type_kv_cache_manager.py#L389), [`copy_kv_cache_blocks_inplace`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/utils.py#L909), and [`DEFAULT_BLOCK_SIZE = 16`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/cache.py#L72).

[^5]: **Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking:** Zhe Jia, Marco Maggioni, Benjamin Staiger, and Daniele Paolo Scarpazza (arXiv:1804.06826). Empirical characterization of virtually indexed L1 data cache, physically indexed L2 cache, two-level GPU TLB reach (32 MiB L1 via 2 MiB pages, 8,192 MiB L2), and a 1,029-cycle access when both L2 and the TLB miss (Fig. 3.2). ([arXiv](https://arxiv.org/abs/1804.06826))

[^6]: **Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis:** Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Hongyuan Liu, Qiang Wang, and Xiaowen Chu (arXiv:2501.12084). Hopper memory hierarchy, L2 cache partitioning, TMA, and `wgmma` microbenchmarks. The paper reports no TLB measurements. ([arXiv](https://arxiv.org/abs/2501.12084))

[^7]: **FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving:** Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, and Luis Ceze, MLSys 2025 (arXiv:2501.01005). Block Sparse Row (BSR) KV representation (`indptr`, `indices`), NHD/HND layouts, `page_size` trade-offs, and Cascade Attention for shared prefixes. ([arXiv](https://arxiv.org/abs/2501.01005))

[^8]: **Flash-Decoding for Long-Context Inference:** Tri Dao, Daniel Haziza, Francisco Massa, and Grigory Sizov, PyTorch Blog / Stanford CRFM (October 2023). Split-K sequence-length parallelization and online-softmax partition reduction for low-batch long-context decoding. ([PyTorch Blog](https://pytorch.org/blog/flash-decoding/))

[^9]: **FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision:** Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao, NeurIPS 2024 (arXiv:2407.08608). Warp-specialized Hopper TMA (`cp.async.bulk.tensor`) and `WGMMA` execution reaching up to 740 TFLOPs/s in FP16 and close to 1.2 PFLOPs/s in FP8. ([arXiv](https://arxiv.org/abs/2407.08608))

[^10]: **Dao-AILab FlashAttention repository at `c840ef8`:** The paged-KV TMA predicate [`get_pagedkv_tma` in `hopper/flash_api.cpp`](https://github.com/Dao-AILab/flash-attention/blob/c840ef83157aa79e3edf521076883cecea2c8e7b/hopper/flash_api.cpp#L415-L424), the SM90 forward tile sizes in [`hopper/tile_size.h`](https://github.com/Dao-AILab/flash-attention/blob/c840ef83157aa79e3edf521076883cecea2c8e7b/hopper/tile_size.h#L31-L33) (FP8 at [L46-L47](https://github.com/Dao-AILab/flash-attention/blob/c840ef83157aa79e3edf521076883cecea2c8e7b/hopper/tile_size.h#L46-L47)), and the `cp.async` fallback in [`hopper/paged_kv.h`](https://github.com/Dao-AILab/flash-attention/blob/c840ef83157aa79e3edf521076883cecea2c8e7b/hopper/paged_kv.h#L43).

[^11]: **NVIDIA Parallel Thread Execution (PTX) ISA Documentation:** Specification of Hopper/Blackwell `cp.async.bulk.tensor`, Blackwell `sm_100` `.tile::gather4` four-row indexed TMA gather, and 5th-generation `tcgen05.mma` Tensor Core instructions. ([NVIDIA Docs](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html))

[^12]: **vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention:** Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ramachandran Ramjee, and Ashish Panwar, ASPLOS 2025 (arXiv:2405.04437). Table 3 latencies for the CUDA VMM APIs (2 MB pages only) and the custom UVM APIs (64 KB, 128 KB, 256 KB page groups), overlapped allocation, deferred reclamation, up to 1.99× decode throughput over vLLM, up to 1.18× and 1.23× end-to-end throughput over paged FlashAttention-2 and FlashInfer, 1.26× to 1.5× with FlashAttention-3, and the §7.6.3 finding that 64 KB pages leave attention kernel latency largely unaffected. ([arXiv](https://arxiv.org/abs/2405.04437))

[^13]: **NVIDIA CUDA Driver API: Virtual Memory Management:** Reference specifications for `cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`, and `cuMemGetAllocationGranularity`. The reference does not list granularity values. ([NVIDIA Docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html))

[^14]: **Microsoft `vattention` Repository:** Source code including `nvidia-vattn-uvm-driver`, modifying NVIDIA's Linux open GPU kernel modules to expose sub-2 MiB physical page sizes for GPU virtual memory mapping. ([GitHub](https://github.com/microsoft/vattention))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon, Claude Opus 5.5). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
