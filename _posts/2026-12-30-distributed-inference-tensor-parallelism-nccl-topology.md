---
title: "Distributed Inference: Tensor Parallelism, NCCL Collectives, and Wire Topology"
date: 2026-12-30 05:30:00 -0800
categories: [Systems, Distributed Systems]
tags: [inference, tensor-parallelism, nccl, nvlink, rdma, gpu, distributed-systems]
mermaid: true
math: true
---

{% include katex.html %}

Shard Llama-3-70B in BF16 across eight H100 SXM5 GPUs with Tensor Parallelism (`TP = 8`).[^1] Its 80 transformer layers hold 136.90 GB of weights (141.10 GB with embeddings and the output head), or 17.11 GB per GPU. Against an H100's 2.80 TB/s effective HBM3 read bandwidth (3.35 TB/s peak), streaming those weights sets a zero-context decode floor of **6.11 milliseconds per token**, or 163 tokens per second before KV-cache reads.

Now decode a batch of `B = 8` requests and watch a 128 KiB tensor eat a third of your step time.

At `B = 8` and hidden width $$d = 8{,}192$$ in BF16, one activation tensor is $$8 \times 8{,}192 \times 2 = 131{,}072$$ bytes (**128 KiB**). Putting 128 KiB onto an H100's 450 GB/s unidirectional NVLink 4 links takes **291 nanoseconds** of raw serialization. Yet Megatron-LM Tensor Parallelism inserts **two blocking `AllReduce` barriers per layer**, totaling **160 global synchronizations per generated token**. Run those 160 tiny payloads through a standard NCCL Ring `AllReduce` and each barrier burns ~21.5 microseconds, inflating 46 microseconds of wire traffic into **3.44 milliseconds of stalled SMs**. Move that exact `TP = 8` deployment off NVSwitch onto a dual-socket PCIe Gen5 server or across 400 Gb/s InfiniBand nodes, and 160 barriers cost **11.55 to 16.34 milliseconds**. Your GPUs spend longer waiting on 128 KiB packets than reading 70 billion weights from HBM.

Tensor Parallelism is not a logical sharding flag you dial up in a serving config. It is a physical contract with the wire fabric under your GPUs. Standard training collectives were engineered for hundred-megabyte gradient buckets, not hundred-kilobyte decode barriers. Cross an NVLink switch boundary with `TP`, and the physics flips against you.

## Why Megatron-LM locks you into 160 blocking barriers per token

Modern serving engines inherit their `TP` sharding layout straight from the 2019 Megatron-LM paper by Shoeybi et al.[^2] The design pairs a **Column-Parallel** projection with a **Row-Parallel** projection so intermediate nonlinearities stay GPU-local and only one `AllReduce` runs per sub-layer.

Trace one Llama-3-70B layer ($$d = 8{,}192$$, $$n_q = 64$$ query heads, $$n_{kv} = 8$$ GQA key-value heads, $$d_h = 128$$, SwiGLU width $$d_{\text{ffn}} = 28{,}672$$) sharded across $$N$$ ranks:

1. **Self-Attention block.** Weight matrices $$W_Q, W_K, W_V$$ are partitioned **by columns** along the head axis. Every GPU reads the identical replicated hidden state $$X \in \mathbb{R}^{B \times d}$$ and computes $$n_q / N$$ query heads plus $$n_{kv} / N$$ KV heads. Softmax attention and paged KV-cache reads are strictly head-local, requiring zero communication. Each rank produces a column-sharded output $$A_r \in \mathbb{R}^{B \times (d / N)}$$. The output matrix $$W_O$$ is partitioned **by rows** along its input dimension into $$W_{O,r} \in \mathbb{R}^{(d / N) \times d}$$, yielding a partial product $$Y_r = A_r W_{O,r} \in \mathbb{R}^{B \times d}$$. Reconstructing the true hidden update requires summing across all $$N$$ ranks:

$$Y = \sum_{r=0}^{N-1} A_r W_{O,r}$$

Every rank needs the full $$Y$$ before residual addition and RMSNorm. That is **Barrier #1**: a blocking `AllReduce(SUM)` over $$2Bd$$ bytes.

2. **SwiGLU MLP block.** The same pairing repeats. Both $$W_{\text{gate}}$$ and $$W_{\text{up}}$$ split **column-parallel**, giving each GPU $$d_{\text{ffn}} / N$$ intermediate channels (3,584 per GPU at `TP = 8`). Because $$\operatorname{SiLU}(X W_{\text{gate},r}) \odot (X W_{\text{up},r})$$ is elementwise, it commutes with column sharding with zero sync. The down projection $$W_{\text{down}}$$ splits **row-parallel** along its input axis, producing partial sums $$Z_r \in \mathbb{R}^{B \times d}$$ whose global sum is $$Z = \sum_{r=0}^{N-1} Z_r$$. That is **Barrier #2**: a second blocking `AllReduce(SUM)` over $$2Bd$$ bytes.

Neither barrier is optional without altering the model's math. RMSNorm requires the global squared norm across all $$d = 8{,}192$$ channels, and the next Column-Parallel GEMM expects every rank to hold the identical normalized hidden vector. Over 80 layers, every decoded token hits 160 synchronous fences.

Attention sharding also creates a hard ceiling that trips up cluster sizing: **the KV-head wall**. Llama-3-70B has $$n_{kv} = 8$$ KV heads. At `TP = 8`, every GPU owns 8 query heads and exactly 1 KV head. Push `TP` to 16 and you have no KV heads left to split. Adjacent ranks must duplicate identical KV heads in HBM, halving KV-cache memory scaling while doubling the ranks in every `AllReduce`. Never scale `TP` past $$n_{kv}$$ unless weight capacity leaves you no choice.

## Collective physics: why Ring fails decode, and how P2P and NVLS rescue it

Treating `all_reduce` as a black box hides why 128 KiB takes 21.5 microseconds on one code path and 3.5 microseconds on another. Collective runtime obeys the Hockney ($$\alpha\text{-}\beta$$) model: every transfer pays a fixed startup and per-hop synchronization latency ($$\alpha$$) plus a wire serialization term ($$S / BW$$).[^3]

### The Ring trap in NCCL

In a Ring `AllReduce`, $$N$$ GPUs form a logical cycle and split payload $$S$$ into $$N$$ chunks of $$S / N$$ bytes.[^4] A **Reduce-Scatter** circulates chunks for $$N - 1$$ sequential hops until every rank owns one reduced slice. An **All-Gather** then circulates those slices for $$N - 1$$ more hops. Each rank transmits $$2(N - 1)$$ chunks of size $$S / N$$:

$$T_{\text{ring}}(N, S) = \alpha_{\text{launch}} + 2(N - 1)\alpha_{\text{hop}} + 2\frac{N - 1}{N}\frac{S}{BW_{\text{eff}}}$$

For training, Ring is ideal. Gradient buckets run tens to hundreds of megabytes, and the bandwidth factor $$2(N - 1)/N$$ stays bounded below 2 at any GPU count, pegging every link near line rate.

For small-batch decode, Ring falls apart. Plug Llama-3-70B at `TP = 8` on H100 NVLink 4 into the formula ($$BW_{\text{eff}} = 380\text{ GB/s}$$, $$\alpha_{\text{launch}} = 2.0\ \mu\text{s}$$, $$\alpha_{\text{hop}} = 1.35\ \mu\text{s}$$):

- At `B = 1` ($$S = 16\text{ KiB}$$): wire serialization takes **75 nanoseconds**. Startup plus 14 ring hops take **20.9 microseconds**. **99.6% of the barrier is pure hop latency.**
- At `B = 8` ($$S = 128\text{ KiB}$$): wire serialization takes **0.60 microseconds** against **20.9 microseconds** of hop overhead. **97.2% of your NVLink bandwidth sits idle.**

NCCL tunes around payload sizes using three transport protocols and algorithmic switching:[^4]

| NCCL Protocol | Wire Framing & Sync Mechanism | Hop Latency | Effective BW | Sweet Spot |
| --- | --- | --- | --- | --- |
| **LL (Low-Latency)** | 4B data + 4B inline flag per 8B atomic write; receiver spins on flag | ~1 us | ~50% peak | Tiny payloads (a few KiB) |
| **LL128** | 128B atomic NVLink write: 120B payload + 8B flag (relies on 128B ordering) | ~2 us | ~95% peak | Small-to-medium NVLink payloads |
| **Simple** | Decoupled bulk copies + explicit fences (`__threadfence_system`) and tail flags | ~6 us startup | ~100% peak | Multi-MiB training tensors |

NCCL also switches from Ring to a **Double Binary Tree** for small messages, dropping hop count from $$2(N - 1)$$ to $$2\lceil \log_2 N \rceil$$ (6 hops instead of 14 at $$N = 8$$) at a bandwidth factor of $$2.0 \cdot S / BW$$ for $$N \ge 4$$. Across InfiniBand nodes, Tree saves tens of microseconds. Inside an 8-GPU NVSwitch box, even a 6-hop software tree still pays unnecessary channel-proxy overhead 160 times per token.

### vLLM `CustomAllReduce`: direct P2P loads over mapped IPC memory

Inference engines bypassed NCCL for intra-node decode altogether. vLLM's `CustomAllReduce` (`csrc/custom_all_reduce.cuh`) drops rings, trees, and proxies for payloads up to 8 MiB inside an NVLink domain.[^5]

At startup, each rank allocates a symmetric communication buffer, exports a handle via `cudaIpcGetMemHandle` (wrapping the driver API `cuIpcGetMemHandle`), exchanges handles with peers, and maps every peer's HBM into its own virtual address space with `cudaIpcOpenMemHandle(..., cudaIpcMemLazyEnablePeerAccess)`.[^5] Remote GPU HBM becomes a raw device pointer. During CUDA graph capture (`register_graph_buffers`, detailed in [Serving Execution Engine, CUDA Graphs, and Kernels]({% post_url 2026-12-29-serving-execution-engine-cuda-graphs-and-kernels %})), those peer addresses bake statically into the graph, removing CPU launch jitter on replay.

Inside `custom_all_reduce.cuh`, vLLM selects between two direct P2P kernels:

- **One-stage (`cross_device_reduce_1stage`).** Every rank writes its partial output, completes a single volatile P2P flag barrier synchronized across matching thread IDs (`tid`), and issues 128-bit (`uint4`) P2P loads directly from **all $$N - 1$$ peers** over the NVSwitch crossbar. Reduction finishes in registers in one sweep:

$$T_{\text{p2p-1s}}(N, S) = \alpha_{\text{1s}} + \frac{(N - 1)S}{BW_{\text{eff}}}$$

At `TP = 8, B = 1`, one-stage P2P hits **3.5 microseconds** (0.56 ms total), a **6.0x win over Ring**. Its flaw sits right in the numerator: every GPU reads $$(N - 1)S$$ bytes. At `B = 256` ($$S = 4\text{ MiB}$$), pulling 28 MiB per rank blows latency up to **84.8 microseconds** (13.56 ms per token), worse than Ring.

- **Two-stage (`cross_device_reduce_2stage`).** Past the small-payload crossover, vLLM switches to a two-stage P2P kernel. Stage 1 reduces a disjoint $$S / N$$ slice per rank directly from peers (P2P Reduce-Scatter). After a second flag barrier, Stage 2 gathers the $$N - 1$$ reduced slices (P2P All-Gather). Wire volume drops back to $$2\frac{N - 1}{N}S$$ with two barriers instead of $$2(N - 1)$$ hops:

$$T_{\text{p2p-2s}}(N, S) = \alpha_{\text{2s}} + 2\frac{N - 1}{N}\frac{S}{BW_{\text{eff}}}$$

With $$\alpha_{\text{1s}} = 3.2\ \mu\text{s}$$ and $$\alpha_{\text{2s}} = 5.6\ \mu\text{s}$$, the `TP = 8` analytical crossover falls at **158 KiB**, closely tracking vLLM's empirical 256 to 512 KiB switchover heuristic. Above 8 MiB, `CustomAllReduce` hands back to NCCL.

### NVLink SHARP (`NVLS`) and in-switch `multimem` reduction

Hopper (NVSwitch Gen3), Blackwell (NVSwitch Gen4), and Rubin (NVSwitch Gen5) move the reduction ALUs off the GPU SMs and straight into the switch silicon.[^6]

CUDA 12.1 and NCCL 2.17/2.18 introduced **multicast memory objects** via `cuMulticastCreate` and `cuMulticastBindAddr`.[^7] Every GPU binds its local buffer to one shared multicast virtual address. Inside a kernel, SMs issue two Hopper-and-later PTX instructions:

- `multimem.ld_reduce.global.add.bf16x2`: a single load to the multicast address. The NVSwitch fetches all $$N$$ copies, sums them in-flight inside switch hardware, and returns the reduced vector to the thread's registers.
- `multimem.st.global`: a single store that the NVSwitch fans out to every peer GPU simultaneously.

Each GPU sends $$S$$ bytes into the switch and receives $$S$$ bytes back, eliminating the $$2(N - 1)/N$$ ring traffic penalty:

$$T_{\text{nvls}}(S) = \alpha_{\text{nvls}} + \frac{S}{BW_{\text{SHARP}}}$$

On an HGX H100, NVSwitch Gen3 sustains roughly 400 GB/s effective (450 GB/s raw) SHARP algorithmic bandwidth per GPU, nearly **doubling** effective `AllReduce` bandwidth over Ring.[^6] Modern stacks (vLLM's `symm_mem` path and TensorRT-LLM MNNVL) converge on a clean rule: 1-stage P2P or one-shot `multimem` at tiny `B = 1` payloads, and NVLS SHARP from `B = 8` onward.

## Fusing `AllReduce` + Residual Add + RMSNorm removes an HBM round-trip

Cutting collective latency to 3.5 microseconds immediately uncovers the next tax right behind it: **redundant HBM round-trips and kernel boundaries**.

Count HBM bytes moved after `W_O` or `W_down` finishes on a tensor of size $$S = 2Bd$$:

1. **Unfused (3 kernels: `AllReduce` -> `ResidualAdd` -> `RMSNorm`):** `AllReduce` reads `x_partial` ($$S$$) and writes `x_red` ($$S$$). `ResidualAdd` reads `x_red` ($$S$$) and `residual` ($$S$$), writing `residual_out` ($$S$$). `RMSNorm` reads `residual_out` ($$S$$) and writes `norm_out` ($$S$$). Total: **$$7S$$ bytes**, **3 kernel launches**.
2. **Semi-fused (2 kernels: `AllReduce` -> `fused_add_rms_norm`):** `AllReduce` still writes `x_red` ($$S$$) to HBM and drains the grid. The next kernel immediately reads `x_red` ($$S$$) right back out alongside `residual` ($$S$$) and writes `residual_out` ($$S$$) and `norm_out` ($$S$$). Total: **$$6S$$ bytes**, **2 kernel launches**.
3. **Fully fused (1 kernel: `fused_allreduce_add_rmsnorm`):** The thread block sums peers directly into registers, loads `residual` ($$S$$), forms `res_new = residual + x_red` in FP32, writes `res_new` ($$S$$) once, reduces `res_new * res_new` across warps and shared memory without re-reading HBM, and stores `norm_out` ($$S$$) (optionally quantizing to FP8/NVFP4 on the way out). Total: **$$4S$$ bytes**, **1 kernel launch**.

Fusion deletes an entire **$$2S$$ HBM round-trip** (`x_red` never touches HBM) and removes **160 grid-drain boundaries** per token. At `B = 256` ($$S = 4\text{ MiB}$$), eliminating $$2S \times 160$$ saves **1,280 MiB (1.25 GiB) of HBM traffic per token** (0.48 ms on H100). At `B = 1` or `B = 8`, eliminating 160 dependent kernel boundaries shaves ~0.3 to 0.5 ms right off decode latency. That is why vLLM enables `allreduce_rms_fusion.py` (`PassConfig.fuse_allreduce_rms = True`) under `torch.compile`, and FlashInfer/TensorRT-LLM ship `trtllm_mnnvl_fused_allreduce_add_rmsnorm`.[^8]

Below is a realistic 1-stage P2P CUDA kernel fusing the cross-GPU barrier, peer reduction, residual update, and RMSNorm into a single pass, followed by the Megatron Python block calling it. Notice step 1 in the CUDA kernel: each rank *pushes* its arrival epoch to remote peers' local signal arrays and spins on its *own* local memory so spin-waiting stays inside local L2 cache instead of flooding NVLink with remote polling reads.

```cpp
// Fused 1-stage P2P CustomAllReduce + Residual Add + RMSNorm (BF16, D = 8192).
// Symmetric IPC buffers opened via cudaIpcOpenMemHandle; gridDim.x = B (1 CTA/token).
// Each thread keeps its FP32 res_new slice in registers so x_red never hits HBM.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

template <int N_GPUS, int BLOCK_SIZE>
__global__ void fused_p2p_ar_add_rmsnorm_bf16(
    __nv_bfloat16* __restrict__ norm_out,           // [B, D] normalized input for next ColumnParallel
    __nv_bfloat16* __restrict__ residual,           // [B, D] updated in-place: residual += sum_r(partial_r)
    const __nv_bfloat16* __restrict__ gamma,        // [D] RMSNorm weights
    const __nv_bfloat16* const* __restrict__ peers, // [N_GPUS] IPC pointers to Row-Parallel partials
    volatile uint32_t* const* __restrict__ peer_sig,// [N_GPUS] peer_sig[dst][token * N_GPUS + src]
    volatile uint32_t* __restrict__ local_sig,      // local_sig[token * N_GPUS + src] in local HBM/L2
    uint32_t seq_id,                                // monotonic barrier epoch (avoids resetting flags)
    int rank,
    int hidden_dim,
    float eps
) {
    // 1. Push-based P2P barrier: flush local GEMM writes, push seq_id to each peer's local slot,
    //    then spin on local_sig so polling hits local L2 instead of hammering NVLink reads.
    const int token_idx = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid == 0) {
        __threadfence_system();
        const int sig_base = token_idx * N_GPUS;
        #pragma unroll
        for (int r = 0; r < N_GPUS; ++r) {
            if (r == rank) continue;
            peer_sig[r][sig_base + rank] = seq_id;  // One-shot P2P write to peer r's signal array.
        }
        #pragma unroll
        for (int r = 0; r < N_GPUS; ++r) {
            if (r == rank) continue;
            while (local_sig[sig_base + r] < seq_id) {} // Local L2 spin until peer r publishes.
        }
    }
    __syncthreads();

    // 2. Vectorized 128-bit (8 x BF16) P2P loads + in-register reduction + residual add.
    //    D = 8192 and BLOCK_SIZE = 256 -> 4 uint4 packs (32 FP32 values live in registers/thread).
    constexpr int VEC = 8;
    constexpr int MAX_PACKS = 4;
    float reg_res[MAX_PACKS][VEC];
    float local_sq_sum = 0.0f;

    const int vec_cols = hidden_dim / VEC;
    const int row_vec_offset = token_idx * vec_cols;
    int pack_idx = 0;

    for (int col = tid; col < vec_cols; col += BLOCK_SIZE, ++pack_idx) {
        float acc[VEC] = {0.0f};

        // 3. Direct NVLink P2P reads from all N_GPUS peers (zero staging buffer, zero HBM spill).
        #pragma unroll
        for (int r = 0; r < N_GPUS; ++r) {
            const uint4 raw = reinterpret_cast<const uint4*>(peers[r])[row_vec_offset + col];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(v2[k]);
                acc[2 * k]     += f.x;
                acc[2 * k + 1] += f.y;
            }
        }

        // 4. Fuse residual_out = residual + x_red, write residual_out once, keep FP32 in reg_res.
        const uint4 res_raw = reinterpret_cast<const uint4*>(residual)[row_vec_offset + col];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&res_raw);
        uint4 res_out_raw;
        __nv_bfloat162* ro2 = reinterpret_cast<__nv_bfloat162*>(&res_out_raw);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 rf = __bfloat1622float2(r2[k]);
            float s0 = rf.x + acc[2 * k];
            float s1 = rf.y + acc[2 * k + 1];
            reg_res[pack_idx][2 * k]     = s0;
            reg_res[pack_idx][2 * k + 1] = s1;
            local_sq_sum += s0 * s0 + s1 * s1;
            ro2[k] = __floats2bfloat162_rn(s0, s1);
        }
        reinterpret_cast<uint4*>(residual)[row_vec_offset + col] = res_out_raw;
    }

    // 5. Block-wide sum of squares via warp shuffles + shared memory.
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sq_sum += __shfl_xor_sync(0xffffffff, local_sq_sum, offset);
    }
    __shared__ float smem_sq[32];
    if ((tid & 31) == 0) smem_sq[tid >> 5] = local_sq_sum;
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < (BLOCK_SIZE / 32); ++w) total += smem_sq[w];
        inv_rms = rsqrtf(total / static_cast<float>(hidden_dim) + eps);
    }
    __syncthreads();

    // 6. Scale register-resident res_new by inv_rms * gamma and emit norm_out in one pass.
    pack_idx = 0;
    for (int col = tid; col < vec_cols; col += BLOCK_SIZE, ++pack_idx) {
        const uint4 g_raw = reinterpret_cast<const uint4*>(gamma)[col];
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
        uint4 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(g2[k]);
            o2[k] = __floats2bfloat162_rn(
                reg_res[pack_idx][2 * k]     * inv_rms * gf.x,
                reg_res[pack_idx][2 * k + 1] * inv_rms * gf.y
            );
        }
        reinterpret_cast<uint4*>(norm_out)[row_vec_offset + col] = out_raw;
    }
}
```

```python
import torch
import torch.nn.functional as F

class MegatronTPRMSBlock(torch.nn.Module):
    """Llama-style TP transformer layer binding the two fused communication-norm barriers."""
    def __init__(self, d_model: int, d_ffn: int, n_q: int, n_kv: int, tp_size: int, fused_ar_rms):
        super().__init__()
        self.d_h = d_model // n_q
        self.local_q = n_q // tp_size
        self.local_kv = n_kv // tp_size
        self.fused_ar_rms = fused_ar_rms  # Calls fused_p2p_ar_add_rmsnorm_bf16 / NVLS epilogue

        # 1. Column-parallel QKV and Gate+Up projections (split along output axis).
        qkv_out = (self.local_q + 2 * self.local_kv) * self.d_h
        self.w_qkv = torch.nn.Parameter(torch.empty(qkv_out, d_model, dtype=torch.bfloat16))
        self.w_gate_up = torch.nn.Parameter(torch.empty(2 * (d_ffn // tp_size), d_model, dtype=torch.bfloat16))

        # 2. Row-parallel W_O and W_down projections (split along input axis -> partial sums).
        self.w_o = torch.nn.Parameter(torch.empty(d_model, self.local_q * self.d_h, dtype=torch.bfloat16))
        self.w_down = torch.nn.Parameter(torch.empty(d_model, d_ffn // tp_size, dtype=torch.bfloat16))

        self.post_attn_gamma = torch.nn.Parameter(torch.ones(d_model, dtype=torch.bfloat16))
        self.next_layer_gamma = torch.nn.Parameter(torch.ones(d_model, dtype=torch.bfloat16))

    def forward(self, norm_x: torch.Tensor, residual: torch.Tensor, paged_attn_fn):
        # 3. Local head-sharded attention -> Row-Parallel W_O into symmetric IPC buffer.
        qkv = F.linear(norm_x, self.w_qkv)
        attn_partial = F.linear(paged_attn_fn(qkv), self.w_o)

        # 4. Barrier #1: Fused AllReduce + residual += attn_sum + post-attention RMSNorm.
        mlp_in, residual = self.fused_ar_rms(attn_partial, residual, self.post_attn_gamma)

        # 5. Local SwiGLU -> Row-Parallel W_down into symmetric IPC buffer.
        gate, up = F.linear(mlp_in, self.w_gate_up).chunk(2, dim=-1)
        mlp_partial = F.linear(F.silu(gate) * up, self.w_down)

        # 6. Barrier #2: Fused AllReduce + residual += mlp_sum + next layer's input RMSNorm.
        next_norm_x, residual = self.fused_ar_rms(mlp_partial, residual, self.next_layer_gamma)
        return next_norm_x, residual
```

Step 6 folds the *next* layer's pre-attention RMSNorm right into layer $$\ell$$'s second barrier, leaving exactly two communication-norm kernels per layer and zero standalone residual kernels. Watch register pressure in step 2: storing 32 FP32 values in `reg_res[4][8]` keeps total usage near ~64 registers/thread, well below Hopper's 255-register ceiling. If $$d$$ grows to $$16{,}384$$, double `BLOCK_SIZE` to 512 so `reg_res` never silently spills to local memory and ruins the fusion win.

## Wire topology reality: NVLink domains vs. dual-socket PCIe Gen5 vs. InfiniBand

All of that kernel engineering assumes a flat, non-blocking switch between GPUs. Step off NVSwitch and the fabric physics drops off a cliff.

| Interconnect Domain | Per-GPU Rate (Uni / Bi) | Scale-Up Scope | Latency Profile | TP Suitability |
| --- | --- | --- | --- | --- |
| **NVLink 4 + NVSwitch Gen3** (H100 SXM5)[^6] | 450 / 900 GB/s (18 links) | 8 GPUs / HGX (3.6 TB/s bisection) | 3.2 to 5.5 us (P2P / NVLS) | Clean `TP = 8` decode |
| **NVLink 5 + NVSwitch Gen4** (B200 / GB200 NVL72)[^9] | 900 / 1,800 GB/s (18 links) | 72 GPUs / rack (130 TB/s agg.) | Single copper domain | `TP = 8` plus wide `EP = 72` |
| **NVLink 6 + NVSwitch Gen5** (Vera Rubin NVL72)[^10] | 1,800 / 3,600 GB/s (36 links) | 72 GPUs / rack (260 TB/s agg.) | Single copper domain | 4x H100 per-GPU rate |
| **PCIe Gen5 x16** (Single Socket / Switch) | 63.0 GB/s raw (~50 GB/s eff P2P) | 2 to 4 GPUs on one CPU | ~3 us/hop (ACS off) | Usable for `TP = 2..4` |
| **PCIe Gen5 x16** (Dual-Socket NUMA `SYS`) | Capped ~25 to 32 GB/s across UPI/xGMI | 8 GPUs split 4+4 | ~12+ us `SYS` hops | Destroys `TP = 8` decode |
| **InfiniBand NDR (400 Gb/s)** / RoCEv2 | 50 GB/s raw (~45 GB/s eff RDMA) | Multi-node fabric | ~6.5 us/hop (NCCL RDMA) | Fatal for `TP`; built for `PP` / `EP` |

Dual-socket PCIe Gen5 boxes are the single worst procurement trap in inference deployments. On paper, PCIe Gen5 x16 quotes 64 GB/s unidirectional (32 GT/s times 16 lanes with 128b/130b encoding equals 63.015 GB/s payload, or ~50 GB/s effective DMA after TLP headers). Teams assume small decode tensors do not care about 7x slower links.

Run `nvidia-smi topo -m` on that server and the illusion dies. Four GPUs sit under CPU Socket 0; four sit under Socket 1. Default enterprise BIOS settings leave **PCIe Access Control Services (ACS)** enabled, forcing peer traffic up through the CPU root complex instead of across a local PCIe switch (`PIX`). Even with ACS disabled, an 8-GPU ring **must cross the inter-socket CPU link** (Intel UPI or AMD xGMI, labeled `SYS`) twice per collective. Because a ring runs at the speed of its slowest edge, those two `SYS` crossings (often bounced through host DRAM `SHM` when IOMMU or chipset constraints block cross-socket P2P) choke the ring down to ~28 GB/s and add ~12 microseconds of NUMA hop delay each.

Moving across nodes onto 400 Gb/s InfiniBand NDR (or 400GbE RoCEv2) delivers clean ~45 GB/s unidirectional GPUDirect RDMA per ConnectX-7 port without touching host DRAM. Every hop still crosses the GPU's PCIe Gen5 link to the NIC, rings an RDMA doorbell, traverses an IB switch, posts a completion entry, and synchronizes NCCL's proxy or GPU-initiated engine. Spending ~6.5 microseconds per hop is invisible once per stage and fatal 160 times per token.

```mermaid
flowchart TB
    subgraph INTRA["Single HGX Node: 8-GPU NVSwitch Domain (TP = 8)"]
        direction LR
        G0["GPU 0 (Heads 0-7, KV 0)"] <--> SW["NVSwitch Gen3/4/5 Crossbar (900-3,600 GB/s bi/GPU, NVLS SHARP)"]
        G1["GPU 1 (Heads 8-15, KV 1)"] <--> SW
        G2["GPU 2..6"] <--> SW
        G7["GPU 7 (Heads 56-63, KV 7)"] <--> SW
        NOTE1["160 AllReduces/token stay on copper NVSwitch (0.56-2.51 ms total)"]
    end

    subgraph INTER["Multi-Node Fabric: 400 Gb/s InfiniBand NDR / RoCEv2"]
        direction LR
        N0["Node 0: Layers 0-39 (Intra-Node TP = 8)"] -- "PP = 2: 1 P2P Activation Send/token (8.4-101 us)" --> N1["Node 1: Layers 40-79 (Intra-Node TP = 8)"]
        N0 -. "Cross-Node TP = 16: 160 IB Reductions/token (3.10-17.95 ms tax!)" .-> N1
        N0 == "MoE Wide-EP: Async FP8 AllToAllv (DeepEP) + DP Attention" ==> N1
    end
```

## Proving it quantitatively: an analytical model for Llama-3-70B decode

Below is a reproducible Python analytical model computing exact per-barrier (us) and 160-barrier per-token (ms) communication overhead for Llama-3-70B (BF16, 80 layers, $$d = 8{,}192$$) across `TP = 2, 4, 8` and `B = 1, 8, 64, 256`. Link rates use standard SI units (1 GB/s = $$10^3$$ bytes/us) against binary tensor payloads ($$S = 2Bd$$). For 400 Gb/s InfiniBand NDR, the script evaluates **both** Ring and Double Binary Tree so cross-node `TP` gets NCCL's real small-message tree path.

```python
import math

# Llama-3-70B exact dimensions (arXiv:2407.21783)
LAYERS, D_MODEL, D_FFN, N_Q, N_KV, D_H = 80, 8192, 28672, 64, 8, 128
TOTAL_ALLREDUCES = LAYERS * 2  # 160 blocking barriers per decoded token
LAYER_PARAMS = (
    D_MODEL * (N_Q * D_H) + 2 * D_MODEL * (N_KV * D_H) + (N_Q * D_H) * D_MODEL
    + 3 * D_MODEL * D_FFN
)
LAYER_WEIGHT_BYTES_BF16 = LAYERS * LAYER_PARAMS * 2  # 136.90 GB
H100_HBM3_EFF_GBS = 2800.0                           # Effective HBM3 weight read BW

def nvlink4_ring_us(tp: int, s: int) -> float:
    # 1. Hockney Ring: alpha_launch + 2*(N-1)*alpha_hop + 2*((N-1)/N)*(S / BW_eff)
    return 2.0 + 2 * (tp - 1) * 1.35 + 2 * ((tp - 1) / tp) * (s / 380e3)

def nvlink4_fast_us(tp: int, s: int) -> tuple[float, str]:
    # 2. Intra-node fast paths: vLLM 1-stage P2P, 2-stage P2P, and NVSwitch Gen3 NVLS SHARP.
    t_1s   = 3.2 + ((tp - 1) * s) / 360e3
    t_2s   = 5.6 + 2 * ((tp - 1) / tp) * (s / 380e3)
    t_nvls = 5.2 + s / 400e3
    return min((t_1s, "1-stage P2P"), (t_2s, "2-stage P2P"), (t_nvls, "NVLS SHARP"))

def pcie_gen5_ring_us(tp: int, s: int) -> float:
    # 3. Dual-socket PCIe Gen5 (4 GPUs/socket): TP <= 4 stays on one socket (~50 GB/s P2P);
    #    TP = 8 crosses UPI/xGMI NUMA twice (2 SYS hops @ 12 us, ring BW capped at ~28 GB/s).
    if tp <= 4:
        return 4.0 + 2 * (tp - 1) * 3.0 + 2 * ((tp - 1) / tp) * (s / 50e3)
    return 4.0 + (12 * 3.0 + 2 * 12.0) + 2 * ((tp - 1) / tp) * (s / 28e3)

def ib_ndr_best_us(tp: int, s: int) -> tuple[float, str, float]:
    # 4. Cross-node 400 Gb/s IB NDR (50 GB/s line, ~45 GB/s eff GPUDirect RDMA).
    t_ring = 6.0 + 2 * (tp - 1) * 6.5 + 2 * ((tp - 1) / tp) * (s / 45e3)
    bw_factor = 1.0 if tp == 2 else 2.0
    t_tree = 6.0 + 2 * math.ceil(math.log2(tp)) * 6.5 + bw_factor * (s / 45e3)
    best, mode = (t_tree, "Tree") if t_tree <= t_ring else (t_ring, "Ring")
    return best, mode, t_ring

for tp in (2, 4, 8):
    w_ms = ((LAYER_WEIGHT_BYTES_BF16 / tp) / 1e9 / H100_HBM3_EFF_GBS) * 1e3
    print(f"=== TP={tp} (zero-context HBM3 weight floor: {w_ms:.2f} ms) ===")
    for b in (1, 8, 64, 256):
        s = b * D_MODEL * 2
        r_us = nvlink4_ring_us(tp, s)
        f_us, f_mode = nvlink4_fast_us(tp, s)
        p_us = pcie_gen5_ring_us(tp, s)
        ib_us, ib_mode, ib_r_us = ib_ndr_best_us(tp, s)
        print(
            f"  B={b:3d} ({s//1024:4d} KiB) | NVL4-Ring: {r_us:4.1f}us ({r_us*0.16:4.2f}ms) | "
            f"NVL4-Fast: {f_us:4.1f}us ({f_us*0.16:4.2f}ms, {f_mode}) | "
            f"PCIe5: {p_us:5.1f}us ({p_us*0.16:5.2f}ms) | "
            f"IB400-{ib_mode}: {ib_us:5.1f}us ({ib_us*0.16:5.2f}ms; Ring {ib_r_us*0.16:5.2f}ms)"
        )
```

Executed locally, the model yields the full communication matrix (per-barrier microseconds, followed by 160-barrier milliseconds per decoded token):

| `TP` (HBM3 Floor) | `B` | Payload $$S$$ | NVLink 4 Ring NCCL | NVLink 4 Custom P2P / NVLS | Dual-Socket PCIe Gen5 | 400 Gb/s IB NDR (Best / Ring) |
| --- | --- | --- | --- | --- | --- | --- |
| `TP = 2` (24.45 ms) | 1 | 16 KiB | 4.7 us (0.76 ms) | 3.2 us (0.52 ms, 1-stage P2P) | 10.3 us (1.65 ms) | 19.4 us (3.10 ms, Tree / 3.10 ms) |
| `TP = 2` (24.45 ms) | 8 | 128 KiB | 5.0 us (0.81 ms) | 3.6 us (0.57 ms, 1-stage P2P) | 12.6 us (2.02 ms) | 21.9 us (3.51 ms, Tree / 3.51 ms) |
| `TP = 2` (24.45 ms) | 64 | 1 MiB | 7.5 us (1.19 ms) | 6.1 us (0.98 ms, 1-stage P2P) | 31.0 us (4.96 ms) | 42.3 us (6.77 ms, Tree / 6.77 ms) |
| `TP = 2` (24.45 ms) | 256 | 4 MiB | 15.7 us (2.52 ms) | 14.9 us (2.38 ms, 1-stage P2P) | 93.9 us (15.02 ms) | 112.2 us (17.95 ms, Tree / 17.95 ms) |
| `TP = 4` (12.22 ms) | 1 | 16 KiB | 10.2 us (1.63 ms) | 3.3 us (0.53 ms, 1-stage P2P) | 22.5 us (3.60 ms) | 32.7 us (5.24 ms, Tree / 7.29 ms) |
| `TP = 4` (12.22 ms) | 8 | 128 KiB | 10.6 us (1.70 ms) | 4.3 us (0.69 ms, 1-stage P2P) | 25.9 us (4.15 ms) | 37.8 us (6.05 ms, Tree / 7.90 ms) |
| `TP = 4` (12.22 ms) | 64 | 1 MiB | 14.2 us (2.28 ms) | 7.8 us (1.25 ms, NVLS SHARP) | 53.5 us (8.55 ms) | 78.6 us (12.58 ms, Tree / 12.79 ms) |
| `TP = 4` (12.22 ms) | 256 | 4 MiB | 26.7 us (4.27 ms) | 15.7 us (2.51 ms, NVLS SHARP) | 147.8 us (23.65 ms) | 184.8 us (29.57 ms, Ring / 29.57 ms) |
| `TP = 8` (6.11 ms) | 1 | 16 KiB | 21.0 us (3.36 ms) | **3.5 us (0.56 ms, 1-stage P2P)** | 65.0 us (10.40 ms) | 45.7 us (7.32 ms, Tree / 15.62 ms) |
| `TP = 8` (6.11 ms) | 8 | 128 KiB | 21.5 us (3.44 ms) | **5.5 us (0.88 ms, NVLS SHARP)** | 72.2 us (11.55 ms) | 50.8 us (8.13 ms, Tree / 16.34 ms) |
| `TP = 8` (6.11 ms) | 64 | 1 MiB | 25.7 us (4.12 ms) | **7.8 us (1.25 ms, NVLS SHARP)** | 129.5 us (20.73 ms) | 91.6 us (14.66 ms, Tree / 22.04 ms) |
| `TP = 8` (6.11 ms) | 256 | 4 MiB | 40.2 us (6.43 ms) | **15.7 us (2.51 ms, NVLS SHARP)** | 326.1 us (52.18 ms) | 231.4 us (37.03 ms, Tree / 41.62 ms) |

Four hard results stand out:

1. **Inside NVSwitch, leaving Ring enabled is self-sabotage.** At `TP = 8, B = 1`, NVLink 4 Ring burns 3.36 ms against a 6.11 ms weight floor (35.4% overhead). Direct 1-stage P2P cuts that to **0.56 ms (8.4%)**. At `B = 64` to 256, NVLS SHARP drops Ring's 4.12 to 6.43 ms down to **1.25 to 2.51 ms** by removing both 14 hop stalls and the $$1.75\times$$ ring traffic factor.
2. **Doubling `TP` from 4 to 8 on a dual-socket PCIe Gen5 box makes decode slower.** Sum the weight floor and communication time. At `B = 1`, single-socket `TP = 4` takes $$12.22 + 3.60 = 15.82\text{ ms}$$. Cross the UPI/xGMI socket bridge for `TP = 8` and total time rises to $$6.11 + 10.40 = 16.51\text{ ms}$$. At `B = 64`, `TP = 4` takes 20.77 ms while `TP = 8` degrades to 26.84 ms. At `B = 256`, PCIe `TP = 8` burns **52.18 ms** just moving activations. You bought four extra GPUs and got worse latency at every batch size. On 8-GPU PCIe servers, pin two independent `TP = 4` replicas to Socket 0 and Socket 1 instead.
3. **Cross-node `TP` loses even with 400 Gb/s IB NDR Double Binary Tree.** Logarithmic tree steps still burn **7.32 ms** at `B = 1` (54.5% of step time) and **37.03 ms** at `B = 256`. Remember that 6.11 ms is the zero-context floor: at `B = 256` with 4K context, each GPU also streams ~42.9 GB of GQA-8 KV cache (~15.3 ms) and executes ~5.8 ms of BF16 compute near H100's 295 FLOP/byte knee (see [Prefill and Decode Want Different Computers]({% post_url 2026-08-16-prefill-and-decode-want-different-computers %})). Under that full 4K-context step, NVLS SHARP's 2.51 ms drops to ~10% overhead, while IB NDR's 37.03 ms and dual-socket PCIe's 52.18 ms still dominate wall-clock time.
4. **Two-node `PP = 2` beats two-node `TP = 16` by two orders of magnitude on wire time.** Even a hierarchical `TP = 16` collective (NVLink intra-node, IB inter-node) crosses InfiniBand 160 times per token, burning **3.10 ms at `B = 1`** and **17.95 ms at `B = 256`** of pure IB wait. Switching those same two HGX nodes to `PP = 2` (two `TP = 8` stages) crosses InfiniBand **once per token** between layers 39 and 40: **8.4 microseconds at `B = 1`** and **101.2 microseconds at `B = 256`**, cutting IB wall-time by **177x to 370x**.

## Can you hide TP barriers with `AsyncTP`, or do you switch parallelism?

When engineers spot a multi-millisecond collective bar in Nsight Systems, the reflex is stream overlap: launch NCCL on a side CUDA stream while the GEMM runs on the main stream.

Naive stream overlap fails on Megatron `AllReduce` because of strict data dependencies. Row-Parallel `W_O` must finish an output tile before it enters the reduction, and the next Column-Parallel GEMM cannot start until `AllReduce` and RMSNorm complete. Two streams simply serialize through CUDA events while fighting over SMs.

Real overlap requires two structural shifts:

1. **Sequence Parallelism (SP) decomposition.** Korthikanti et al. factored each `AllReduce` into a `ReduceScatter` right after Row-Parallel GEMMs (sharding tokens across ranks so RMSNorm runs on $$1/N$$ of the batch per GPU) followed by an `AllGather` before Column-Parallel GEMMs.[^11] Wire bytes stay identical, but the graph splits into pipelineable chunks.
2. **Tile-level fused overlap (`FLUX` and PyTorch `AsyncTP`).** ByteDance's **FLUX** (`arXiv:2406.06858`)[^12] and PyTorch **AsyncTP** on `torch.distributed._symmetric_memory` (`fused_all_gather_matmul`, `fused_matmul_reduce_scatter`)[^13] over-decompose both the GEMM and collective along token tiles inside one fused kernel. In `AllGather + GEMM`, Tensor Cores multiply peer chunk $$k$$ the instant it lands in symmetric memory while chunk $$k + 1$$ streams over NVLink. In `GEMM + ReduceScatter`, each finished GEMM tile pushes its partial reduction directly into peer memory while remaining tiles compute. In compute-bound regimes, FLUX hides up to ~96% of TP wire latency.

Here is the hard limit: **`AsyncTP` only hides communication when GEMM compute lasts longer than the wire.**

During long-prompt prefill ($$M = 4{,}096$$ tokens), `W_O` or `W_down` runs for hundreds of microseconds across dozens of $$M = 128$$ Tensor Core tiles. Slicing into 8 micro-tiles of 512 tokens keeps Hopper `wgmma` and Blackwell `tcgen05` pipelines saturated while burying a 10 to 15 microsecond collective.

Try `AsyncTP` on interactive decode at `B = 8` or `B = 16` and it backfires. The entire Row-Parallel GEMM is a skinny $$(8 \times 1{,}024) \times (1{,}024 \times 8{,}192)$$ product lasting ~8 microseconds, already starving a 64-row Tensor Core tile. Splitting 8 tokens into 1-token chunks destroys weight reuse and occupancy, and there is no compute slack to hide behind anyway. Do not count on `AsyncTP` for low-batch decode. Shrink the barrier itself with 1-stage P2P, NVLS SHARP, and RMSNorm fusion.

## Crossing the node boundary: Pipeline Parallelism vs. `DP-Attention + Wide-EP`

Once a model exceeds one NVLink domain (8 GPUs on HGX H100, or 72 GPUs on GB200/Rubin NVL72), `TP` stops at the chassis edge. Crossing InfiniBand or RoCEv2 gives you two viable exits depending on whether the model is dense or sparse MoE.

### Exit 1: Pipeline Parallelism (`PP`) for dense models

With `PP = P`, you partition layers vertically across nodes. On two HGX H100 nodes, Node 0 executes layers 0 to 39 (`TP = 8`) and fires a single GPUDirect RDMA point-to-point send of shape $$(B, d)$$ to Node 1 for layers 40 to 79 (`TP = 8`).

The trade-off is blunt:

- **Cross-node wire cost vanishes.** You trade 160 collectives for $$P - 1$$ unidirectional sends per token (8.4 to 101 us at `PP = 2`).
- **Single-stream latency degrades.** For one isolated request ($$M = 1$$ micro-batch), one node always sits idle while the other runs. You get zero latency speedup over a single node, pay $$(P - 1)/P$$ bubble waste, and add stage-handoff serialization.
- **High-concurrency throughput scales cleanly.** Feed vLLM's continuous batching engine $$M \ge P$$ concurrent micro-batches, and Stage 0 decodes micro-batch B while Stage 1 decodes micro-batch A. Aggregate throughput scales nearly linearly across nodes, hiding the 10 to 100 us RDMA hop behind milliseconds of stage compute. Watch micro-batch variance: a long prefill chunk on micro-batch A stalls downstream decode unless you enforce tight chunked-prefill token budgets or disaggregate prefill and decode pools.

### Exit 2: `DP-Attention + Wide-EP` for sparse MoE and MLA

Frontier sparse MoE architectures paired with Multi-head Latent Attention (DeepSeek-V3/R1, Kimi K2) break the dense `TP + PP` playbook entirely.

As detailed in [Dense Attention Was Blocking the Batch Size MoE Needed]({% post_url 2026-12-23-dense-attention-was-blocking-the-batch-size-moe-needed %}), MLA compresses all 128 query heads' KV cache into **one shared 576-element latent vector** per token. Sharding MLA with `TP = 8` replicates that latent vector 8 times across GPUs, wasting 8x of your HBM KV capacity. Running **Data Parallelism (`DP`)** on attention assigns distinct requests to distinct GPUs: every card stores 100% unique KV cache with **zero attention communication**.

Leaving attention, the cluster shifts to **Wide Expert Parallelism (`EP`)** for the MoE FFNs. DeepSeek-V3's production serving stack runs `DP32 + EP32` across 4 nodes in prefill and scales to `DP144 + EP144` across 18 nodes in decode, placing 2 routed experts and 1 shared expert on each GPU.[^14] Instead of dense `AllReduce` barriers, MoE runs two irregular **`AllToAllv`** steps per layer: `dispatch` routes each token's FP8 activation to the GPUs owning its top-8 experts, and `combine` returns weighted expert outputs to the originating `DP` rank.

Standard NCCL collectives stall on small, dynamic token counts. DeepSeek's **`DeepEP`** solves this the same way vLLM solved intra-node `TP`: bypassing generic rings with one-sided NVLink P2P intra-node and NVSHMEM / GPUDirect RDMA inter-node, dispatching in FP8 to halve wire volume, and overlapping micro-batch B's `AllToAllv` against micro-batch A's attention and expert GEMMs.[^14]

That also explains why NVIDIA built **GB200 NVL72** (1,800 GB/s NVLink 5) and **Vera Rubin NVL72** (3,600 GB/s NVLink 6) as 72-GPU copper domains.[^9][^10] Nobody runs `TP = 72` on a 70B dense model where 8 KV heads cap sensible `TP` at 8. Seventy-two-GPU NVSwitch racks exist so `DP72 + EP72` MoE `AllToAllv` traffic stays inside multi-terabyte copper instead of slamming into 400 Gb/s NICs.

## The topology contract to enforce before deploying

Every distributed inference latency regression I have debugged over the past two years violated one of five physical rules:

- **Check `nvidia-smi topo -m` first.** `NV#` links support clean `TP = 8`. `PIX` PCIe switches require disabling ACS and capping `TP` inside one CPU socket (`TP = 2` or `4`). If a `TP` group touches a single `SYS` link across UPI or xGMI, split it into socket-local replicas immediately.
- **Cap `TP` at `min(NVLink domain, n_kv_heads)` for GQA models.** Crossing `n_kv_heads` duplicates KV cache across GPUs and inflates barrier latency for diminishing weight-read gains.
- **Ban bare NCCL Ring for low-batch NVSwitch decode.** Confirm 1-stage/2-stage P2P `CustomAllReduce`, NVLS SHARP (`NCCL_NVLS_ENABLE=1`), or `symm_mem` multicast is active inside CUDA graphs, with `fuse_allreduce_rms` eliminating the `x_red` HBM round-trip.
- **Use `AsyncTP` for prefill and big batches, not small decode.** Fused tile overlap (`FLUX`, PyTorch `AsyncTP`) hides collectives when $$M$$ reaches hundreds of tokens; at `B = 1` to 16 there is no compute slack to hide behind.
- **Change parallelism at the NIC.** Over InfiniBand or RoCEv2, use `PP` for dense multi-node throughput and `DP-Attention + Wide-EP` (`AllToAllv`) for sparse MoE with MLA.

Keep 160 synchronous barriers inside copper NVSwitch fabrics where a collective costs 3.5 microseconds. Save the network fabric for work that crosses the wire once per stage or overlaps asynchronously across batches. Fight the wire topology and the wire always wins.

---

## References

[^1]: **Meta AI, *"The Llama 3 Herd of Models,"* arXiv:2407.21783 (July 2024).** Specifies the Llama-3-70B transformer geometry: 80 layers, $$d_{\text{model}} = 8{,}192$$, 64 query heads, 8 GQA key-value heads ($$d_h = 128$$), SwiGLU FFN intermediate dimension 28,672, and 128,256 vocabulary size. ([arXiv](https://arxiv.org/abs/2407.21783))

[^2]: **Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro, *"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism,"* arXiv:1909.08053 (September 2019).** Introduces intra-layer Column-Parallel and Row-Parallel tensor sharding for multi-head attention and MLP blocks, establishing the two `AllReduce` barriers per transformer layer. ([arXiv](https://arxiv.org/abs/1909.08053))

[^3]: **Rajeev Thakur, Rolf Rabenseifner, and William Gropp, *"Optimization of Collective Communication Operations in MPICH,"* The International Journal of High Performance Computing Applications, Vol. 19, No. 1, pp. 49-66 (2005).** Formalizes the Hockney ($$\alpha\text{-}\beta$$) analytical cost model for `AllReduce`, contrasting latency-optimal logarithmic algorithms against bandwidth-optimal Reduce-Scatter plus All-Gather ring pipelines. ([Argonne National Laboratory](https://www.mcs.anl.gov/~thakur/papers/ijhpca-coll.pdf))

[^4]: **NVIDIA Collective Communications Library (NCCL) and `nccl-tests`.** Open-source implementation of Ring, Double Binary Tree, and NVLS collective algorithms alongside LL, LL128, and Simple transport protocols and microbenchmarking tools (`all_reduce_perf`). ([NCCL GitHub](https://github.com/NVIDIA/nccl), [nccl-tests GitHub](https://github.com/NVIDIA/nccl-tests))

[^5]: **vLLM Project, `csrc/custom_all_reduce.cuh`.** Implements direct P2P `cross_device_reduce_1stage` and `cross_device_reduce_2stage` CUDA kernels using `cudaIpcOpenMemHandle` peer mappings, volatile P2P signal barriers, and static CUDA graph buffer registration for low-latency intra-node TP decode. ([GitHub](https://github.com/vllm-project/vllm/blob/main/csrc/custom_all_reduce.cuh))

[^6]: **NVIDIA, *"NVIDIA H100 Tensor Core GPU Architecture"* Whitepaper (2022).** Details H100 SXM5 HBM3 bandwidth (3.35 TB/s), BF16 Tensor Core peak (989 TFLOPS), NVLink 4 (18 links, 900 GB/s bidirectional / 450 GB/s unidirectional per GPU), and NVSwitch Gen3 (3.6 TB/s full-bisectional bandwidth across 8 GPUs and hardware SHARP in-network reduction). ([NVIDIA Whitepaper PDF](https://nvdam.widen.net/content/hj0uek1pxq/original/nvidia-h100-tensor-core-hopper-whitepaper.pdf))

[^7]: **NVIDIA CUDA Parallel Thread Execution (PTX) ISA and CUDA Driver API.** Documents hardware multicast memory objects (`cuMulticastCreate`, introduced in CUDA 12.1) and Hopper/Blackwell `multimem.ld_reduce` and `multimem.st` instructions powering NVLS in-switch collectives. ([NVIDIA PTX Docs](https://docs.nvidia.com/cuda/parallel-thread-execution/))

[^8]: **vLLM Project, `vllm/compilation/passes/fusion/allreduce_rms_fusion.py`, and FlashInfer / TensorRT-LLM Fused Collectives.** Graph-level compilation pass (`PassConfig.fuse_allreduce_rms`) and MNNVL/P2P fused `AllReduce + Residual Add + RMSNorm` kernels eliminating intermediate HBM round-trips and kernel launch boundaries. ([vLLM GitHub](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/passes/fusion/allreduce_rms_fusion.py))

[^9]: **NVIDIA Blackwell Architecture Technical Brief (2024-2025).** Specifies NVLink 5 (18 links, 1,800 GB/s bidirectional / 900 GB/s unidirectional per GPU), NVSwitch Gen4, and the 72-GPU GB200 NVL72 rack domain delivering 130 TB/s aggregate scale-up bandwidth. ([NVIDIA Blackwell](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/))

[^10]: **NVIDIA Vera Rubin Platform Announcements (GTC 2025-2026).** Specifies NVLink 6 (36 links, 3,600 GB/s bidirectional per GPU) and Vera Rubin NVL72 delivering 260 TB/s of aggregate rack-scale all-to-all bandwidth across 72 GPUs. ([NVIDIA Newsroom](https://nvidianews.nvidia.com/))

[^11]: **Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro, *"Reducing Activation Recomputation in Large Transformer Models,"* arXiv:2205.05198 (May 2022).** Introduces Sequence Parallelism alongside Tensor Parallelism, factoring each `AllReduce` into `ReduceScatter` and `AllGather` across LayerNorm/RMSNorm boundaries. ([arXiv](https://arxiv.org/abs/2205.05198))

[^12]: **Li-Wen Chang, Wenlei Bao, Qi Hou, Chengquan Jiang, Ningxin Zheng, Yinmin Zhong, Xuanrun Zhang, Zuquan Song, Ziheng Jiang, Haibin Lin, Xin Jin, and Xin Liu, *"FLUX: Fast Software-based Communication Overlap on GPUs through Kernel Fusion,"* arXiv:2406.06858 (June 2024).** Over-decomposes GEMM and TP collectives into fused CUTLASS kernels (`AllGather+GEMM`, `GEMM+ReduceScatter`) to overlap NVLink transfers with Tensor Core execution. ([arXiv](https://arxiv.org/abs/2406.06858))

[^13]: **PyTorch Distributed & Symmetric Memory (`torch.distributed._symmetric_memory`).** Exposes GPU-initiated symmetric address spaces and `torch.compile`-lowered `fused_all_gather_matmul` and `fused_matmul_reduce_scatter` primitives enabling Async Tensor Parallelism. ([PyTorch Docs](https://pytorch.org/docs/stable/distributed.html))

[^14]: **DeepSeek-AI, *"DeepSeek-V3 Technical Report,"* arXiv:2412.19437 (December 2024), and `DeepEP` Communication Library (2025).** Details MLA with DP-Attention paired with Wide-EP (`EP32` prefill across 4 nodes, `EP144` decode across 18 nodes) and `DeepEP`'s custom FP8 `AllToAllv` dispatch/combine kernels over NVLink and GPUDirect RDMA. ([arXiv](https://arxiv.org/abs/2412.19437), [DeepEP GitHub](https://github.com/deepseek-ai/DeepEP))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
