---
title: "Distributed Inference: Tensor Parallelism, NCCL Collectives, and Wire Topology"
date: 2026-12-30 05:30:00 -0800
categories: [Systems, Distributed Systems]
tags: [inference, tensor-parallelism, nccl, nvlink, rdma, gpu, distributed-systems]
mermaid: true
math: true
---

{% include katex.html %}

Shard Llama-3-70B in BF16 across eight H100 SXM5 GPUs with Tensor Parallelism (`TP = 8`).[^1] Its 80 transformer layers hold 136.90 GB of weights (141.10 GB with embeddings and the output head), or 17.11 GB per GPU. H100 SXM peaks at 3.35 TB/s of HBM3 bandwidth.[^2] Assume 2.80 TB/s effective for weight streaming, and those weights set a zero-context decode floor of **6.11 milliseconds per token**, or 163 tokens per second before KV-cache reads.

Now decode a batch of `B = 8` requests and watch a 128 KiB tensor eat a third of your step time.

At `B = 8` and hidden width $$d = 8{,}192$$ in BF16, one activation tensor is $$8 \times 8{,}192 \times 2 = 131{,}072$$ bytes (**128 KiB**). Putting 128 KiB onto an H100's 450 GB/s unidirectional NVLink 4 links takes **291 nanoseconds** of raw serialization. Yet Megatron-LM Tensor Parallelism inserts **two blocking `AllReduce` barriers per layer**, totaling **160 global synchronizations per generated token**. This post's Ring model, with its latency assumptions spelled out below, charges each of those barriers ~21.5 microseconds, inflating 46 microseconds of wire traffic into **3.44 milliseconds of stalled SMs**. Move that exact `TP = 8` deployment off NVSwitch onto a dual-socket PCIe Gen5 server and the same model charges **11.55 milliseconds** for the 160 barriers. Across 400 Gb/s InfiniBand nodes it charges **8.13 milliseconds**, even on the tree path. Your GPUs spend longer waiting on 128 KiB packets than reading 70 billion weights from HBM.

Tensor Parallelism is not a logical sharding flag you dial up in a serving config. It is a physical contract with the wire fabric under your GPUs. Standard training collectives were engineered for hundred-megabyte gradient buckets, not hundred-kilobyte decode barriers. Cross an NVLink switch boundary with `TP`, and the physics flips against you.

## Why Megatron-LM locks you into 160 blocking barriers per token

Modern serving engines inherit their `TP` sharding layout straight from the 2019 Megatron-LM paper by Shoeybi et al.[^3] The design pairs a **Column-Parallel** projection with a **Row-Parallel** projection so intermediate nonlinearities stay GPU-local and only one `AllReduce` runs per sub-layer.

Trace one Llama-3-70B layer ($$d = 8{,}192$$, $$n_q = 64$$ query heads, $$n_{kv} = 8$$ GQA key-value heads, $$d_h = 128$$, SwiGLU width $$d_{\text{ffn}} = 28{,}672$$) sharded across $$N$$ ranks:

1. **Self-Attention block.** Weight matrices $$W_Q, W_K, W_V$$ are partitioned **by columns** along the head axis. Every GPU reads the identical replicated hidden state $$X \in \mathbb{R}^{B \times d}$$ and computes $$n_q / N$$ query heads plus $$n_{kv} / N$$ KV heads. Softmax attention and paged KV-cache reads are strictly head-local, requiring zero communication. Each rank produces a column-sharded output $$A_r \in \mathbb{R}^{B \times (d / N)}$$. The output matrix $$W_O$$ is partitioned **by rows** along its input dimension into $$W_{O,r} \in \mathbb{R}^{(d / N) \times d}$$, yielding a partial product $$Y_r = A_r W_{O,r} \in \mathbb{R}^{B \times d}$$. Reconstructing the true hidden update requires summing across all $$N$$ ranks:

$$Y = \sum_{r=0}^{N-1} A_r W_{O,r}$$

Every rank needs the full $$Y$$ before residual addition and RMSNorm. That is **Barrier #1**: a blocking `AllReduce(SUM)` over $$2Bd$$ bytes.

2. **SwiGLU MLP block.** The same pairing repeats. Both $$W_{\text{gate}}$$ and $$W_{\text{up}}$$ split **column-parallel**, giving each GPU $$d_{\text{ffn}} / N$$ intermediate channels (3,584 per GPU at `TP = 8`). Because $$\operatorname{SiLU}(X W_{\text{gate},r}) \odot (X W_{\text{up},r})$$ is elementwise, it commutes with column sharding with zero sync. The down projection $$W_{\text{down}}$$ splits **row-parallel** along its input axis, producing partial sums $$Z_r \in \mathbb{R}^{B \times d}$$ whose global sum is $$Z = \sum_{r=0}^{N-1} Z_r$$. That is **Barrier #2**: a second blocking `AllReduce(SUM)` over $$2Bd$$ bytes.

Neither barrier is optional without altering the model's math. RMSNorm requires the global squared norm across all $$d = 8{,}192$$ channels, and the next Column-Parallel GEMM expects every rank to hold the identical normalized hidden vector. Over 80 layers, every decoded token hits 160 synchronous fences.

Attention sharding also creates a hard ceiling that trips up cluster sizing: **the KV-head wall**. Llama-3-70B has $$n_{kv} = 8$$ KV heads. At `TP = 8`, every GPU owns 8 query heads and exactly 1 KV head. Push `TP` to 16 and you have no KV heads left to split. Adjacent ranks must duplicate identical KV heads in HBM, halving KV-cache memory scaling while doubling the ranks in every `AllReduce`. Never scale `TP` past $$n_{kv}$$ unless weight capacity leaves you no choice.

## Collective physics: why Ring fails decode, and how P2P and NVLS rescue it

Treating `all_reduce` as a black box hides why this post's model charges 128 KiB 21.5 microseconds on one code path and 5.5 microseconds on another. Collective runtime obeys the Hockney ($$\alpha\text{-}\beta$$) model: every transfer pays a fixed startup and per-hop synchronization latency ($$\alpha$$) plus a wire serialization term ($$S / BW$$).[^4]

### The Ring trap in NCCL

In a Ring `AllReduce`, $$N$$ GPUs form a logical cycle and split payload $$S$$ into $$N$$ chunks of $$S / N$$ bytes.[^5] A **Reduce-Scatter** circulates chunks for $$N - 1$$ sequential hops until every rank owns one reduced slice. An **All-Gather** then circulates those slices for $$N - 1$$ more hops. Each rank transmits $$2(N - 1)$$ chunks of size $$S / N$$:

$$T_{\text{ring}}(N, S) = \alpha_{\text{launch}} + 2(N - 1)\alpha_{\text{hop}} + 2\frac{N - 1}{N}\frac{S}{BW_{\text{eff}}}$$

For training, Ring is ideal. Gradient buckets run tens to hundreds of megabytes, and the bandwidth factor $$2(N - 1)/N$$ stays bounded below 2 at any GPU count, pegging every link near line rate.

For small-batch decode, Ring falls apart. Plug Llama-3-70B at `TP = 8` on H100 NVLink 4 into the formula with this post's assumed values ($$BW_{\text{eff}} = 380\text{ GB/s}$$, $$\alpha_{\text{launch}} = 2.0\ \mu\text{s}$$, $$\alpha_{\text{hop}} = 1.35\ \mu\text{s}$$). NCCL's own tuner uses a 6.6 µs base plus 0.6 µs per NVLink hop for Ring with the LL protocol, which gives 15.0 µs of latency at 14 hops instead of 20.9.[^5] Either way, latency dominates:

- At `B = 1` ($$S = 16\text{ KiB}$$): wire serialization takes **75 nanoseconds**. Startup plus 14 ring hops take **20.9 microseconds**. **99.6% of the barrier is pure hop latency.**
- At `B = 8` ($$S = 128\text{ KiB}$$): wire serialization takes **0.60 microseconds** against **20.9 microseconds** of hop overhead. **97.2% of your NVLink bandwidth sits idle.**

NCCL tunes around payload sizes using three transport protocols and algorithmic switching:[^5]

| NCCL Protocol | Wire Framing & Sync Mechanism | NCCL Model Latency (Ring, NVLink) | Effective BW | Sweet Spot |
| --- | --- | --- | --- | --- |
| **LL (Low-Latency)** | 4B data + 4B inline flag per 8B atomic write; receiver spins on flag | 6.6 us base + 0.6 us/hop | ~50% peak | Tiny payloads (a few KiB) |
| **LL128** | 128B atomic NVLink write: 120B payload + 8B flag (relies on 128B ordering) | 14.0 us base + 1.9 us/hop | ~94% peak (120 of 128 bytes) | Small-to-medium NVLink payloads |
| **Simple** | Decoupled bulk copies + explicit fences (`__threadfence_system`) and tail flags | 8.4 us base + 3.4 us/hop | ~100% peak | Multi-MiB training tensors |

NCCL also offers a **Double Binary Tree**, but the logarithm only applies across nodes. Inside a node the tree is a chain. NCCL's cost model charges a tree all-reduce $$2\left((N_{\text{local}} - 1)\,\alpha_{\text{intra}} + \log_2(N_{\text{nodes}})\,\alpha_{\text{inter}}\right)$$ on top of its base latency, so one 8-GPU node still pays 14 intra-node hops.[^5] Across InfiniBand with one GPU per node, the hop count drops from $$2(N - 1)$$ to $$2\lceil \log_2 N \rceil$$ (6 instead of 14 at $$N = 8$$), and Tree saves tens of microseconds. This post's model charges Tree a bandwidth term of $$2.0 \cdot S / BW$$ for $$N \ge 4$$.

### vLLM `CustomAllReduce`: direct P2P loads over mapped IPC memory

Inference engines route small intra-node decode all-reduces around NCCL. At the series pin (vLLM `5df63a7`), the CUDA communicator tries FlashInfer's all-reduce first (on by default), then vLLM's own `CustomAllReduce`, then PyTorch symmetric memory, and only then pynccl.[^6] `CustomAllReduce` (`csrc/custom_all_reduce.cuh`) drops rings, trees, and proxies. Its default ceiling is 8 MiB, but with symmetric memory enabled (also the default) vLLM caps it per GPU generation and world size. On SM90 at `TP = 8` the cap is 256 KiB.

At startup, each rank allocates a symmetric communication buffer, exports a handle via `cudaIpcGetMemHandle` (wrapping the driver API `cuIpcGetMemHandle`), exchanges handles with peers, and maps every peer's HBM into its own virtual address space with `cudaIpcOpenMemHandle(..., cudaIpcMemLazyEnablePeerAccess)`.[^6] Remote GPU HBM becomes a raw device pointer. During CUDA graph capture (see [Inside the Serving Executor]({% post_url 2026-12-29-serving-execution-engine-cuda-graphs-and-kernels %}) for the capture machinery), `register_graph_buffers` opens each peer's IPC handle for every captured buffer and writes those peer pointers into the device-side rank data the captured kernels read. The addresses are then fixed for every replay, with no CPU work per launch.[^6]

Inside `custom_all_reduce.cuh`, vLLM selects between two direct P2P kernels:

- **One-stage (`cross_device_reduce_1stage`).** Every rank writes its partial output and passes a start barrier of volatile P2P flags (`barrier_at_start`). It then issues 128-bit (`uint4`) P2P loads directly from **all $$N - 1$$ peers** over the NVSwitch crossbar and reduces in registers in one sweep. An end barrier (`barrier_at_end`) keeps any rank from reusing its buffer while a peer is still reading it:

$$T_{\text{p2p-1s}}(N, S) = \alpha_{\text{1s}} + \frac{(N - 1)S}{BW_{\text{eff}}}$$

With this post's assumed $$\alpha_{\text{1s}} = 3.2\ \mu\text{s}$$ and 360 GB/s, one-stage P2P at `TP = 8, B = 1` takes **3.5 microseconds** (0.56 ms total), a **6.0x win over the Ring model**. Its flaw sits right in the numerator: every GPU reads $$(N - 1)S$$ bytes. At `B = 256` ($$S = 4\text{ MiB}$$), pulling 28 MiB per rank blows latency up to **84.8 microseconds** (13.56 ms per token), worse than Ring.

- **Two-stage (`cross_device_reduce_2stage`).** Past the small-payload crossover, vLLM switches to a two-stage P2P kernel. Stage 1 reduces a disjoint $$S / N$$ slice per rank directly from peers (P2P Reduce-Scatter). After a second flag barrier, Stage 2 gathers the $$N - 1$$ reduced slices (P2P All-Gather). Wire volume drops back to $$2\frac{N - 1}{N}S$$ with two barriers instead of $$2(N - 1)$$ hops:

$$T_{\text{p2p-2s}}(N, S) = \alpha_{\text{2s}} + 2\frac{N - 1}{N}\frac{S}{BW_{\text{eff}}}$$

With the assumed $$\alpha_{\text{1s}} = 3.2\ \mu\text{s}$$ and $$\alpha_{\text{2s}} = 5.6\ \mu\text{s}$$, the `TP = 8` analytical crossover falls at **158 KiB**. vLLM's own switch is empirical: one-stage below 512 KiB for up to 4 GPUs and below 256 KiB for up to 8.[^6] On SM90 at `TP = 8`, the 256 KiB cap means the two-stage kernel never runs at the pin. Larger payloads go to PyTorch symmetric memory, which uses `multimem_all_reduce_` at `TP = 8` on SM90 and accepts up to 64 MiB, and only then to NCCL.

### NVLink SHARP (`NVLS`) and in-switch `multimem` reduction

Hopper (NVSwitch Gen3), Blackwell (NVSwitch Gen4), and Rubin (NVSwitch Gen5) move the reduction ALUs off the GPU SMs and straight into the switch silicon.[^2]

CUDA 12.1 and NCCL 2.17/2.18 introduced **multicast memory objects** via `cuMulticastCreate` and `cuMulticastBindAddr`.[^7] Every GPU binds its local buffer to one shared multicast virtual address. Inside a kernel, SMs issue two Hopper-and-later PTX instructions:

- `multimem.ld_reduce.global.add.bf16x2`: a single load to the multicast address. The NVSwitch fetches all $$N$$ copies, sums them in-flight inside switch hardware, and returns the reduced vector to the thread's registers.
- `multimem.st.global`: a single store that the NVSwitch fans out to every peer GPU simultaneously.

Each GPU sends $$S$$ bytes into the switch and receives $$S$$ bytes back, eliminating the $$2(N - 1)/N$$ ring traffic penalty:

$$T_{\text{nvls}}(S) = \alpha_{\text{nvls}} + \frac{S}{BW_{\text{SHARP}}}$$

NVIDIA's H100 whitepaper claims in-fabric multicast and reductions give "up to 2x throughput gain" for collectives over NCCL on A100.[^2] This post's model assumes 400 GB/s of effective NVLS bandwidth per GPU against the 450 GB/s NVLink 4 line rate, plus a 5.2 µs fixed cost. That fixed cost is an assumption for an in-kernel `multimem` path. NCCL's own tuner charges its NVLS algorithm 25 µs of latency on NVLink, so NCCL favors NVLS only once the bandwidth term outweighs that latency.[^5] vLLM at the pin splits the range by size. On SM90 at `TP = 8`, FlashInfer's all-reduce takes payloads up to 512 KiB by default when it is available, and custom all-reduce takes those under 256 KiB otherwise, so `B = 1` and `B = 8` stay on those paths. `B = 64` and `B = 256` (1 to 4 MiB) fall through to PyTorch symmetric memory's `multimem_all_reduce_`.[^6]

## Fusing `AllReduce` + Residual Add + RMSNorm removes an HBM round-trip

Cutting collective latency to 3.5 microseconds immediately uncovers the next tax right behind it: **redundant HBM round-trips and kernel boundaries**.

Count HBM bytes moved after `W_O` or `W_down` finishes on a tensor of size $$S = 2Bd$$:

1. **Unfused (3 kernels: `AllReduce` -> `ResidualAdd` -> `RMSNorm`):** `AllReduce` reads `x_partial` ($$S$$) and writes `x_red` ($$S$$). `ResidualAdd` reads `x_red` ($$S$$) and `residual` ($$S$$), writing `residual_out` ($$S$$). `RMSNorm` reads `residual_out` ($$S$$) and writes `norm_out` ($$S$$). Total: **$$7S$$ bytes**, **3 kernel launches**.
2. **Semi-fused (2 kernels: `AllReduce` -> `fused_add_rms_norm`):** `AllReduce` still writes `x_red` ($$S$$) to HBM and drains the grid. The next kernel immediately reads `x_red` ($$S$$) right back out alongside `residual` ($$S$$) and writes `residual_out` ($$S$$) and `norm_out` ($$S$$). Total: **$$6S$$ bytes**, **2 kernel launches**.
3. **Fully fused (1 kernel: `fused_allreduce_add_rmsnorm`):** The thread block sums peers directly into registers, loads `residual` ($$S$$), forms `res_new = residual + x_red` in FP32, writes `res_new` ($$S$$) once, reduces `res_new * res_new` across warps and shared memory without re-reading HBM, and stores `norm_out` ($$S$$) (optionally quantizing to FP8/NVFP4 on the way out). Total: **$$4S$$ bytes**, **1 kernel launch**.

Fusion deletes an entire **$$2S$$ HBM round-trip** (`x_red` never touches HBM) and removes **160 grid-drain boundaries** per token. At `B = 256` ($$S = 4\text{ MiB}$$), eliminating $$2S \times 160$$ saves **1,280 MiB (1.25 GiB) of HBM traffic per token** (0.48 ms on H100). At `B = 1` or `B = 8` the byte savings are small, and the win is 160 fewer dependent kernel boundaries per token. That is why vLLM enables `allreduce_rms_fusion.py` (`PassConfig.fuse_allreduce_rms = True`) under `torch.compile`, and FlashInfer/TensorRT-LLM ship `trtllm_mnnvl_fused_allreduce_add_rmsnorm`.[^8]

Below is a realistic 1-stage P2P CUDA kernel fusing the cross-GPU barrier, peer reduction, residual update, and RMSNorm into a single pass, followed by the Megatron Python block calling it. Step 1 of the CUDA kernel is a push-based barrier: each rank *pushes* its arrival epoch to remote peers' local signal arrays and spins on its *own* local memory, so spin-waiting stays inside local L2 cache instead of flooding NVLink with remote polling reads. Step 7 repeats the handshake on the way out.

```cpp
// Fused 1-stage P2P CustomAllReduce + Residual Add + RMSNorm (BF16, D = 8192).
// Symmetric IPC buffers opened via cudaIpcOpenMemHandle; gridDim.x = B (1 CTA/token).
// D and BLOCK_SIZE are compile-time so both pack loops fully unroll. Every reg_res index
// is then a constant, which lets each thread keep its FP32 res_new slice in registers.
// A runtime-indexed array would be placed in local memory instead (check with -Xptxas -v).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

template <int N_GPUS, int D, int BLOCK_SIZE>
__global__ void fused_p2p_ar_add_rmsnorm_bf16(
    __nv_bfloat16* __restrict__ norm_out,           // [B, D] normalized input for next ColumnParallel
    __nv_bfloat16* __restrict__ residual,           // [B, D] updated in-place: residual += sum_r(partial_r)
    const __nv_bfloat16* __restrict__ gamma,        // [D] RMSNorm weights
    const __nv_bfloat16* const* __restrict__ peers, // [N_GPUS] IPC pointers to Row-Parallel partials
    volatile uint32_t* const* __restrict__ peer_sig,// [N_GPUS] signal arrays, 2 * B * N_GPUS slots each
    volatile uint32_t* __restrict__ local_sig,      // this rank's signal array (same layout) in local HBM/L2
    uint32_t seq_id,                                // monotonic barrier epoch (avoids resetting flags)
    int rank,
    float eps
) {
    constexpr int VEC = 8;                          // 8 x BF16 = one 128-bit uint4
    constexpr int VEC_COLS = D / VEC;               // 1024 uint4 columns per row at D = 8192
    constexpr int PACKS = VEC_COLS / BLOCK_SIZE;    // 4 packs per thread at BLOCK_SIZE = 256
    static_assert(VEC_COLS % BLOCK_SIZE == 0, "D / 8 must be a multiple of BLOCK_SIZE");

    // 1. Push-based start barrier: flush local GEMM writes, push seq_id to each peer's slot
    //    [token * N_GPUS + rank], then spin on local_sig so polling hits local L2, not NVLink.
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
    //    PACKS = 4 uint4 packs per thread -> 32 FP32 values in reg_res, all constant-indexed.
    float reg_res[PACKS][VEC];
    float local_sq_sum = 0.0f;
    const int row_vec_offset = token_idx * VEC_COLS;

    #pragma unroll
    for (int p = 0; p < PACKS; ++p) {
        const int col = tid + p * BLOCK_SIZE;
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
            reg_res[p][2 * k]     = s0;
            reg_res[p][2 * k + 1] = s1;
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
        inv_rms = rsqrtf(total / static_cast<float>(D) + eps);
    }
    __syncthreads();

    // 6. Scale register-resident res_new by inv_rms * gamma and emit norm_out in one pass.
    #pragma unroll
    for (int p = 0; p < PACKS; ++p) {
        const int col = tid + p * BLOCK_SIZE;
        const uint4 g_raw = reinterpret_cast<const uint4*>(gamma)[col];
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
        uint4 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(g2[k]);
            o2[k] = __floats2bfloat162_rn(
                reg_res[p][2 * k]     * inv_rms * gf.x,
                reg_res[p][2 * k + 1] * inv_rms * gf.y
            );
        }
        reinterpret_cast<uint4*>(norm_out)[row_vec_offset + col] = out_raw;
    }

    // 7. End barrier on slots [(B + token) * N_GPUS + rank]: peers may still be reading this
    //    rank's partial buffer. Nobody exits until every peer is done, so the next GEMM cannot
    //    overwrite a buffer a slower rank still reads. vLLM's 1-stage kernel ends with
    //    barrier_at_end for the same reason.
    __syncthreads();
    if (tid == 0) {
        const int end_base = (gridDim.x + token_idx) * N_GPUS;
        #pragma unroll
        for (int r = 0; r < N_GPUS; ++r) {
            if (r == rank) continue;
            peer_sig[r][end_base + rank] = seq_id;
        }
        #pragma unroll
        for (int r = 0; r < N_GPUS; ++r) {
            if (r == rank) continue;
            while (local_sig[end_base + r] < seq_id) {}
        }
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

Step 6 of the Python block folds the *next* layer's pre-attention RMSNorm right into layer $$\ell$$'s second barrier, leaving exactly two communication-norm kernels per layer and zero standalone residual kernels. In the CUDA kernel, `reg_res` holds 32 FP32 values per thread. It can stay in registers only because `D` and `BLOCK_SIZE` are template parameters and both pack loops fully unroll, so every index is a compile-time constant. Index it with a runtime counter and the compiler places the array in local memory, which goes through the same L1/L2/HBM path the fusion was meant to avoid. Check for spills with `-Xptxas -v`. If $$d$$ grows to $$16{,}384$$, double `BLOCK_SIZE` to 512 to keep `PACKS` at 4. Step 7 matters as much as step 1. Without the end barrier, a fast rank's next GEMM can overwrite its partial buffer while a slower peer is still reading it, which is why vLLM's one-stage kernel ends with `barrier_at_end`.[^6]

## Wire topology reality: NVLink domains vs. dual-socket PCIe Gen5 vs. InfiniBand

All of that kernel engineering assumes a flat, non-blocking switch between GPUs. Step off NVSwitch and the fabric physics drops off a cliff. Line rates below come from vendor specifications. Effective rates and per-hop latencies marked "assumed" are this post's modeling inputs, not measurements.

| Interconnect Domain | Per-GPU Rate (Uni / Bi) | Scale-Up Scope | Latency Profile | TP Suitability |
| --- | --- | --- | --- | --- |
| **NVLink 4 + NVSwitch Gen3** (H100 SXM5)[^2][^9] | 450 / 900 GB/s (18 links) | 8 GPUs / HGX (7.2 TB/s aggregate) | 3.2 to 5.5 us modeled (P2P / NVLS) | Clean `TP = 8` decode |
| **NVLink 5 + NVSwitch Gen4** (B200 / GB200 NVL72)[^9] | 900 / 1,800 GB/s (18 links) | 72 GPUs / rack (130 TB/s agg.) | Single copper domain | `TP = 8` plus wide `EP = 72` |
| **NVLink 6 + NVLink 6 Switch** (Vera Rubin NVL72)[^10] | 1,500 / 3,000 GB/s (36 links, preliminary) | 72 GPUs / rack (216 TB/s agg.) | Single copper domain | 3.3x H100 per-GPU rate |
| **PCIe Gen5 x16** (Single Socket / Switch) | 63.0 GB/s raw (~50 GB/s eff P2P, assumed) | 2 to 4 GPUs on one CPU | ~3 us/hop assumed (ACS off) | Usable for `TP = 2..4` |
| **PCIe Gen5 x16** (Dual-Socket NUMA `SYS`) | ~28 GB/s across UPI/xGMI, assumed | 8 GPUs split 4+4 | ~12 us per `SYS` hop, assumed | Destroys `TP = 8` decode |
| **InfiniBand NDR (400 Gb/s)** / RoCEv2 | 50 GB/s raw (~45 GB/s eff RDMA, assumed) | Multi-node fabric | ~6.5 us/hop assumed | Fatal for `TP`; built for `PP` / `EP` |

Dual-socket PCIe Gen5 boxes are the single worst procurement trap in inference deployments. On paper, PCIe Gen5 x16 quotes 64 GB/s unidirectional (32 GT/s times 16 lanes with 128b/130b encoding equals 63.015 GB/s payload). This model assumes ~50 GB/s of effective DMA after TLP headers. Teams assume small decode tensors do not care about 7x slower links.

Run `nvidia-smi topo -m` on that server and the illusion dies. Four GPUs sit under CPU Socket 0; four sit under Socket 1. Default enterprise BIOS settings leave **PCIe Access Control Services (ACS)** enabled, forcing peer traffic up through the CPU root complex instead of across a local PCIe switch (`PIX`). Even with ACS disabled, an 8-GPU ring **must cross the inter-socket CPU link** (Intel UPI or AMD xGMI, labeled `SYS`) twice per collective. A ring runs at the speed of its slowest edge, so the model assumes those two `SYS` crossings (often bounced through host DRAM `SHM` when IOMMU or chipset constraints block cross-socket P2P) choke the ring down to ~28 GB/s and add ~12 microseconds of NUMA hop delay each.

Moving across nodes onto 400 Gb/s InfiniBand NDR (or 400GbE RoCEv2) moves data by GPUDirect RDMA per ConnectX-7 port without touching host DRAM, and the model assumes ~45 GB/s of the 50 GB/s line rate. Every hop still crosses the GPU's PCIe Gen5 link to the NIC, rings an RDMA doorbell, traverses an IB switch, posts a completion entry, and synchronizes NCCL's proxy or GPU-initiated engine. At the ~6.5 microseconds per hop the model assumes, that cost is invisible once per stage and fatal 160 times per token. NCCL's own tuner charges 5.0 µs per network hop for Tree with LL.[^5]

```mermaid
flowchart TB
    subgraph INTRA["Single HGX Node: 8-GPU NVSwitch Domain (TP = 8)"]
        direction LR
        G0["GPU 0 (Heads 0-7, KV 0)"] <--> SW["NVSwitch Gen3/4/5 Crossbar (900-3,000 GB/s bi/GPU, NVLS SHARP)"]
        G1["GPU 1 (Heads 8-15, KV 1)"] <--> SW
        G2["GPU 2..6"] <--> SW
        G7["GPU 7 (Heads 56-63, KV 7)"] <--> SW
        NOTE1["160 AllReduces/token stay on copper NVSwitch (0.56-2.51 ms modeled)"]
    end

    subgraph INTER["Multi-Node Fabric: 400 Gb/s InfiniBand NDR / RoCEv2"]
        direction LR
        N0["Node 0: Layers 0-39 (Intra-Node TP = 8)"] -- "PP = 2: 1 P2P Activation Send/token (8.4-101 us)" --> N1["Node 1: Layers 40-79 (Intra-Node TP = 8)"]
        N0 -. "Cross-Node TP = 16: 160 IB Reductions/token (~3.1-18 ms modeled)" .-> N1
        N0 == "MoE Wide-EP: Async FP8 AllToAllv (DeepEP) + DP Attention" ==> N1
    end
```

## Proving it quantitatively: an analytical model for Llama-3-70B decode

Below is a reproducible Python analytical model computing exact per-barrier (us) and 160-barrier per-token (ms) communication overhead for Llama-3-70B (BF16, 80 layers, $$d = 8{,}192$$) across `TP = 2, 4, 8` and `B = 1, 8, 64, 256`. Link rates use standard SI units (1 GB/s = $$10^3$$ bytes/us) against binary tensor payloads ($$S = 2Bd$$). For 400 Gb/s InfiniBand NDR, the script evaluates **both** Ring and Double Binary Tree, treating each rank as its own node, so cross-node `TP` gets the tree's logarithmic hop count. Every α and effective-bandwidth value in the script is this post's assumption, not a measurement. NCCL's own tuner constants differ (for example 15.0 µs of latency for an 8-rank Ring LL all-reduce inside one node), so read the absolute numbers as a model and the ratios as the argument.[^5]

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

Running the model prints the full communication matrix (per-barrier microseconds, followed by 160-barrier milliseconds per decoded token):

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

Four results stand out in the model:

1. **Inside NVSwitch, leaving Ring enabled is self-sabotage.** At `TP = 8, B = 1`, NVLink 4 Ring burns 3.36 ms against a 6.11 ms weight floor (35.5% of the step). Direct 1-stage P2P cuts that to **0.56 ms (8.4%)**. At `B = 64` to 256, NVLS SHARP drops Ring's 4.12 to 6.43 ms down to **1.25 to 2.51 ms** by removing both 14 hop stalls and the $$1.75\times$$ ring traffic factor.
2. **Doubling `TP` from 4 to 8 on a dual-socket PCIe Gen5 box makes decode slower.** Sum the weight floor and communication time. At `B = 1`, single-socket `TP = 4` takes $$12.22 + 3.60 = 15.82\text{ ms}$$. Cross the UPI/xGMI socket bridge for `TP = 8` and total time rises to $$6.11 + 10.40 = 16.51\text{ ms}$$. At `B = 64`, `TP = 4` takes 20.77 ms while `TP = 8` degrades to 26.84 ms. At `B = 256`, PCIe `TP = 8` burns **52.18 ms** just moving activations. You bought four extra GPUs and got worse latency at every batch size. On 8-GPU PCIe servers, pin two independent `TP = 4` replicas to Socket 0 and Socket 1 instead.
3. **Cross-node `TP` loses even with 400 Gb/s IB NDR Double Binary Tree.** Logarithmic tree steps still burn **7.32 ms** at `B = 1` (54.5% of step time) and **37.03 ms** at `B = 256`. Remember that 6.11 ms is the zero-context floor: at `B = 256` with 4K context, each GPU also streams ~42.9 GB of GQA-8 KV cache (~15.3 ms at the assumed 2.80 TB/s) and executes about 4.8 ms of GEMM and attention FLOPs even at the 989 TFLOPS dense BF16 peak.[^2] Under that full 4K-context step, the modeled NVLS 2.51 ms is about 9% of the total, while IB NDR's 37.03 ms and dual-socket PCIe's 52.18 ms still dominate wall-clock time.
4. **Two-node `PP = 2` beats two-node `TP = 16` by two orders of magnitude on wire time.** A hierarchical `TP = 16` collective (NVLink intra-node, IB inter-node) crosses InfiniBand 160 times per token. The script does not model `TP = 16`, so take its 2-rank IB rows as a stand-in for the inter-node step: **3.10 ms at `B = 1`** and **17.95 ms at `B = 256`** of IB wait. Switching those same two HGX nodes to `PP = 2` (two `TP = 8` stages) crosses InfiniBand **once per token** between layers 39 and 40. Assuming an 8 µs fixed cost plus $$S / (45\text{ GB/s})$$ per send, that is **8.4 microseconds at `B = 1`** and **101.2 microseconds at `B = 256`**, cutting IB wall-time by **177x to 370x**.

## Can you hide TP barriers with `AsyncTP`, or do you switch parallelism?

When engineers spot a multi-millisecond collective bar in Nsight Systems, the reflex is stream overlap: launch NCCL on a side CUDA stream while the GEMM runs on the main stream.

Naive stream overlap fails on Megatron `AllReduce` because of strict data dependencies. Row-Parallel `W_O` must finish an output tile before it enters the reduction, and the next Column-Parallel GEMM cannot start until `AllReduce` and RMSNorm complete. Two streams simply serialize through CUDA events while fighting over SMs.

Real overlap requires two structural shifts:

1. **Sequence Parallelism (SP) decomposition.** Korthikanti et al. factored each `AllReduce` into a `ReduceScatter` right after Row-Parallel GEMMs (sharding tokens across ranks so RMSNorm runs on $$1/N$$ of the batch per GPU) followed by an `AllGather` before Column-Parallel GEMMs.[^11] Wire bytes stay identical, but the graph splits into pipelineable chunks.
2. **Tile-level fused overlap (`FLUX` and PyTorch `AsyncTP`).** ByteDance's **FLUX** (`arXiv:2406.06858`)[^12] and PyTorch **AsyncTP** on `torch.distributed._symmetric_memory` (`fused_all_gather_matmul`, `fused_matmul_reduce_scatter`)[^13] over-decompose both the GEMM and collective along token tiles inside one fused kernel. In `AllGather + GEMM`, Tensor Cores multiply peer chunk $$k$$ the instant it lands in symmetric memory while chunk $$k + 1$$ streams over NVLink. In `GEMM + ReduceScatter`, each finished GEMM tile pushes its partial reduction directly into peer memory while remaining tiles compute. The FLUX authors report that it can overlap up to 96% of communication.

Here is the hard limit: **`AsyncTP` only hides communication when GEMM compute lasts longer than the wire.**

During long-prompt prefill ($$M = 4{,}096$$ tokens) at `TP = 8`, each all-reduce moves 64 MiB. This post's Ring model puts that at about 330 microseconds, the same order as the GEMMs it has to hide behind: `W_down` needs about 243 microseconds and `W_O` about 69 microseconds even at the 989 TFLOPS peak. Slicing into 8 micro-tiles of 512 tokens keeps Hopper `wgmma` and Blackwell `tcgen05` pipelines fed while earlier chunks' reductions are on the wire, so overlap can hide much of the collective, though not all of it at these sizes.

Try `AsyncTP` on interactive decode at `B = 8` or `B = 16` and it backfires. The entire Row-Parallel GEMM is a skinny $$(8 \times 1{,}024) \times (1{,}024 \times 8{,}192)$$ product that needs about 6 microseconds to stream its 16 MiB of weights at the assumed 2.80 TB/s, and it already starves a 64-row Tensor Core tile. Splitting 8 tokens into 1-token chunks destroys weight reuse and occupancy, and there is no compute slack to hide behind anyway. Do not count on `AsyncTP` for low-batch decode. Shrink the barrier itself with 1-stage P2P, NVLS SHARP, and RMSNorm fusion.

## Crossing the node boundary: Pipeline Parallelism vs. `DP-Attention + Wide-EP`

Once a model exceeds one NVLink domain (8 GPUs on HGX H100, or 72 GPUs on GB200/Rubin NVL72), `TP` stops at the chassis edge. Crossing InfiniBand or RoCEv2 gives you two viable exits depending on whether the model is dense or sparse MoE.

### Exit 1: Pipeline Parallelism (`PP`) for dense models

With `PP = P`, you partition layers vertically across nodes. On two HGX H100 nodes, Node 0 executes layers 0 to 39 (`TP = 8`) and fires a single GPUDirect RDMA point-to-point send of shape $$(B, d)$$ to Node 1 for layers 40 to 79 (`TP = 8`).

The trade-off is blunt:

- **Cross-node wire cost vanishes.** You trade 160 collectives for $$P - 1$$ unidirectional sends per token (8.4 to 101 us at `PP = 2` under the 8 µs-per-send assumption).
- **Single-stream latency degrades.** For one isolated request ($$M = 1$$ micro-batch), one node always sits idle while the other runs. You get zero latency speedup over a single node, pay $$(P - 1)/P$$ bubble waste, and add stage-handoff serialization.
- **High-concurrency throughput scales cleanly.** Feed vLLM's continuous batching engine $$M \ge P$$ concurrent micro-batches, and Stage 0 decodes micro-batch B while Stage 1 decodes micro-batch A. Aggregate throughput scales nearly linearly across nodes, hiding the 10 to 100 us RDMA hop behind milliseconds of stage compute. Watch micro-batch variance: a long prefill chunk on micro-batch A stalls downstream decode unless you enforce tight chunked-prefill token budgets or disaggregate prefill and decode pools.

### Exit 2: `DP-Attention + Wide-EP` for sparse MoE and MLA

Frontier sparse MoE architectures paired with Multi-head Latent Attention (DeepSeek-V3/R1, Kimi K2) break the dense `TP + PP` playbook entirely.

As detailed in [Dense Attention Was Blocking the Batch Size MoE Needed]({% post_url 2026-12-23-dense-attention-was-blocking-the-batch-size-moe-needed %}), MLA compresses all 128 query heads' KV cache into **one shared 576-element latent vector** per token. Sharding MLA with `TP = 8` replicates that latent vector 8 times across GPUs, wasting 8x of your HBM KV capacity. Running **Data Parallelism (`DP`)** on attention assigns distinct requests to distinct GPUs: every card stores 100% unique KV cache with **zero attention communication**.

Leaving attention, the cluster shifts to **Wide Expert Parallelism (`EP`)** for the MoE FFNs. DeepSeek's V3/R1 inference overview describes routed experts at `EP32` with MLA and the shared expert at `DP32` across 4-node prefill units (9 routed experts and 1 shared expert per GPU), and `EP144` with `DP144` across 18-node decode units (2 routed plus 1 shared per GPU).[^14] The V3 technical report's §3.4 describes an earlier minimum deployment: `TP4` with sequence parallelism plus `DP8` attention and `EP32` across 4 nodes for prefill, and `TP4` plus `DP80` attention with `EP320` across 40 nodes for decode, one expert per GPU.[^15] Instead of dense `AllReduce` barriers, MoE runs two irregular **`AllToAllv`** steps per layer: `dispatch` routes each token's FP8 activation to the GPUs owning its top-8 experts, and `combine` returns weighted expert outputs to the originating `DP` rank.

Standard NCCL collectives stall on small, dynamic token counts. DeepSeek's **`DeepEP`** solves this the same way vLLM solved intra-node `TP`: bypassing generic rings with one-sided NVLink P2P intra-node and NVSHMEM / GPUDirect RDMA inter-node, dispatching in FP8 to halve wire volume, and overlapping micro-batch B's `AllToAllv` against micro-batch A's attention and expert GEMMs.[^14][^15]

That also explains why NVIDIA built **GB200 NVL72** (1,800 GB/s NVLink 5) and **Vera Rubin NVL72** (3,000 GB/s NVLink 6, preliminary) as 72-GPU copper domains.[^9][^10] Nobody runs `TP = 72` on a 70B dense model where 8 KV heads cap sensible `TP` at 8. Seventy-two-GPU NVSwitch racks exist so `DP72 + EP72` MoE `AllToAllv` traffic stays inside multi-terabyte copper instead of slamming into 400 Gb/s NICs.

## The topology contract to enforce before deploying

Five physical rules follow from the numbers above:

- **Check `nvidia-smi topo -m` first.** `NV#` links support clean `TP = 8`. `PIX` PCIe switches require disabling ACS and capping `TP` inside one CPU socket (`TP = 2` or `4`). If a `TP` group touches a single `SYS` link across UPI or xGMI, split it into socket-local replicas immediately.
- **Cap `TP` at `min(NVLink domain, n_kv_heads)` for GQA models.** Crossing `n_kv_heads` duplicates KV cache across GPUs and inflates barrier latency for diminishing weight-read gains.
- **Ban bare NCCL Ring for low-batch NVSwitch decode.** Confirm FlashInfer all-reduce, 1-stage P2P `CustomAllReduce`, or `symm_mem` multimem is active inside CUDA graphs, with `fuse_allreduce_rms` eliminating the `x_red` HBM round-trip.
- **Use `AsyncTP` for prefill and big batches, not small decode.** Fused tile overlap (`FLUX`, PyTorch `AsyncTP`) hides collectives when $$M$$ reaches hundreds of tokens; at `B = 1` to 16 there is no compute slack to hide behind.
- **Change parallelism at the NIC.** Over InfiniBand or RoCEv2, use `PP` for dense multi-node throughput and `DP-Attention + Wide-EP` (`AllToAllv`) for sparse MoE with MLA.

Keep 160 synchronous barriers inside copper NVSwitch fabrics, where this post's model charges a decode collective 3.2 to 5.5 microseconds. Save the network fabric for work that crosses the wire once per stage or overlaps asynchronously across batches. Fight the wire topology and the wire always wins.

---

## References

[^1]: **Meta AI, *"The Llama 3 Herd of Models,"* arXiv:2407.21783 (July 2024).** Table 3 specifies the Llama-3-70B transformer geometry: 80 layers, $$d_{\text{model}} = 8{,}192$$, 64 query heads, 8 GQA key-value heads (so $$d_h = 128$$), SwiGLU FFN dimension 28,672, and a 128,000-token vocabulary. ([arXiv](https://arxiv.org/abs/2407.21783))

[^2]: **NVIDIA, *"NVIDIA H100 Tensor Core GPU Architecture"* whitepaper (v1.02, 2022), and the H100 product specifications.** The whitepaper covers fourth-generation NVLink (18 links, 900 GB/s total per GPU), third-generation NVSwitch with multicast and SHARP in-network reductions that give "up to 2x throughput gain" over using NCCL on A100, and a 50 MB L2. It lists launch figures of over 3 TB/s for HBM3 and 1,000 BF16 Tensor TFLOPS. The current product page lists 3.35 TB/s and 1,979 BF16 Tensor TFLOPS with sparsity, about 989 without it. ([NVIDIA whitepaper](https://resources.nvidia.com/en-us-tensor-core/gtc22-whitepaper-hopper), [H100 specifications](https://www.nvidia.com/en-us/data-center/h100/))

[^3]: **Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro, *"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism,"* arXiv:1909.08053 (September 2019).** Introduces intra-layer Column-Parallel and Row-Parallel tensor sharding for multi-head attention and MLP blocks, with two all-reduces in the forward pass of each transformer layer. ([arXiv](https://arxiv.org/abs/1909.08053))

[^4]: **Rajeev Thakur, Rolf Rabenseifner, and William Gropp, *"Optimization of Collective Communication Operations in MPICH,"* The International Journal of High Performance Computing Applications, Vol. 19, No. 1, pp. 49-66 (2005).** Models a point-to-point message as $$\alpha + n\beta$$, following Hockney and others, and selects collective algorithms by message size and process count, contrasting latency-optimal logarithmic algorithms with bandwidth-optimal Reduce-Scatter plus All-Gather. ([DOI](https://doi.org/10.1177/1094342005051521))

[^5]: **NVIDIA Collective Communications Library (NCCL) and `nccl-tests`.** Ring, Tree, NVLS and other collective algorithms with the LL, LL128 and Simple protocols. The tuner's default constants at `351f33f` ([`cost_model.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/cost_model.cc#L148-L190)) set Ring base latencies of 6.6, 14.0 and 8.4 µs for LL, LL128 and Simple, NVLink hop latencies of 0.6, 1.9 and 3.4 µs, 25 µs for NVLS on NVLink, and 5.0 µs per network hop for Tree with LL. The Ring model charges $$2(N - 1)$$ hops for an all-reduce ([`ring.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/ring.cc#L45-L87)). The Tree model charges intra-node hops linearly and inter-node hops logarithmically ([`tree.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/tree.cc#L56-L58)). NVLS inside one node costs its hop latency alone ([`nvls.cc`](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/tuning/nvls.cc#L111-L113)). ([NCCL GitHub](https://github.com/NVIDIA/nccl), [nccl-tests GitHub](https://github.com/NVIDIA/nccl-tests))

[^6]: **vLLM project at `5df63a7`, all-reduce paths.** The dispatch order in [`cuda_communicator.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/device_communicators/cuda_communicator.py#L362-L440): FlashInfer all-reduce, custom all-reduce, PyTorch symmetric memory, then pynccl. `cross_device_reduce_1stage` with `barrier_at_start` and `barrier_at_end` in [`custom_all_reduce.cuh`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/csrc/custom_all_reduce.cuh#L7-L23), `register_graph_buffers` at [L200-L222](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/csrc/custom_all_reduce.cuh#L200-L222), and the one-stage versus two-stage switch at [L294-L305](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/csrc/custom_all_reduce.cuh#L294-L305). The 8 MiB default `max_size` in [`custom_all_reduce.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/device_communicators/custom_all_reduce.py#L141), the per-GPU caps in [`all_reduce_utils.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/device_communicators/all_reduce_utils.py#L31-L70) (256 KiB for custom all-reduce and 64 MiB for symmetric memory on SM90 at 8 GPUs), the default FlashInfer all-reduce caps in [`allreduce_rms_fusion.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/compilation/passes/fusion/allreduce_rms_fusion.py#L104-L109), and the world sizes that use `multimem_all_reduce_` in [`symm_mem.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/device_communicators/symm_mem.py#L25-L30).

[^7]: **NVIDIA CUDA Parallel Thread Execution (PTX) ISA and CUDA Driver API.** Documents hardware multicast memory objects (`cuMulticastCreate`, introduced in CUDA 12.1) and Hopper/Blackwell `multimem.ld_reduce` and `multimem.st` instructions powering NVLS in-switch collectives. ([NVIDIA PTX Docs](https://docs.nvidia.com/cuda/parallel-thread-execution/))

[^8]: **vLLM `AllReduce + RMSNorm` fusion pass and FlashInfer fused collectives.** The graph-level pass [`allreduce_rms_fusion.py`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/compilation/passes/fusion/allreduce_rms_fusion.py) behind [`PassConfig.fuse_allreduce_rms`](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/compilation.py#L136) at `5df63a7`, and FlashInfer's [`trtllm_mnnvl_fused_allreduce_add_rmsnorm`](https://github.com/flashinfer-ai/flashinfer/blob/efe5f580f024bc2fcd5c65d16ccc6d37881a81e0/flashinfer/comm/trtllm_mnnvl_ar.py#L563), which fuse the all-reduce with residual add and RMSNorm.

[^9]: **NVIDIA, "NVLink and NVLink Switch" specifications, and the Blackwell architecture page.** NVLink bandwidth per GPU of 900, 1,800 and 3,000 GB/s for the fourth, fifth and sixth generations (18, 18 and 36 links), 7.2 TB/s total aggregate bandwidth for an 8-GPU Hopper domain, 130 TB/s for GB200 NVL72, and 216 TB/s for Vera Rubin NVL72. The sixth-generation figures are marked preliminary. ([NVIDIA NVLink](https://www.nvidia.com/en-us/data-center/nvlink/), [NVIDIA Blackwell](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/))

[^10]: **NVIDIA Vera Rubin NVL72 product page.** 3 TB/s of NVLink 6 bandwidth per GPU and 216 TB/s across the 72-GPU rack. NVIDIA's January 2026 Rubin launch announcement gave 3.6 TB/s per GPU and 260 TB/s per rack; the product pages now list the lower figures used here. ([NVIDIA](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/), [NVIDIA Newsroom, January 5, 2026](https://nvidianews.nvidia.com/news/rubin-platform-ai-supercomputer))

[^11]: **Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro, *"Reducing Activation Recomputation in Large Transformer Models,"* arXiv:2205.05198 (May 2022).** Introduces Sequence Parallelism alongside Tensor Parallelism, factoring each `AllReduce` into `ReduceScatter` and `AllGather` across LayerNorm/RMSNorm boundaries. ([arXiv](https://arxiv.org/abs/2205.05198))

[^12]: **Li-Wen Chang, Wenlei Bao, Qi Hou, Chengquan Jiang, Ningxin Zheng, Yinmin Zhong, Xuanrun Zhang, Zuquan Song, Ziheng Jiang, Chengji Yao, Haibin Lin, Xin Jin, and Xin Liu, *"FLUX: Fast Software-based Communication Overlap on GPUs through Kernel Fusion,"* arXiv:2406.06858 (June 2024).** Over-decomposes GEMM and TP collectives into fused CUTLASS kernels (`AllGather+GEMM`, `GEMM+ReduceScatter`) to overlap NVLink transfers with Tensor Core execution, and reports that it can overlap up to 96% of communication. ([arXiv](https://arxiv.org/abs/2406.06858))

[^13]: **PyTorch symmetric memory (`torch.distributed._symmetric_memory`).** Registers the `fused_all_gather_matmul` and `fused_matmul_reduce_scatter` ops that implement Async Tensor Parallelism. ([Source at `10fa2f9`](https://github.com/pytorch/pytorch/blob/10fa2f955e114d6949a0ad1e48a6175888512192/torch/distributed/_symmetric_memory/__init__.py#L534-L549), [PyTorch Docs](https://docs.pytorch.org/docs/stable/symmetric_memory.html))

[^14]: **DeepSeek-AI, *"Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview,"* open-infra-index (February 2025).** Prefill deployment units of 4 nodes with routed experts at EP32 and MLA plus the shared expert at DP32 (9 routed experts and 1 shared expert per GPU), decode units of 18 nodes at EP144 and DP144 (2 routed and 1 shared per GPU), FP8 dispatch, and a dual-batch overlap strategy to hide communication. ([GitHub](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md))

[^15]: **DeepSeek-AI, *"DeepSeek-V3 Technical Report,"* arXiv:2412.19437 (December 2024), and the `DeepEP` communication library (2025).** §3.4 describes a prefill minimum deployment unit of 4 nodes and 32 GPUs (TP4 with sequence parallelism and DP8 for attention, EP32 for MoE) and a decode unit of 40 nodes and 320 GPUs (TP4 with sequence parallelism and DP80 for attention, EP320 for MoE, one expert per GPU). `DeepEP` provides the expert-parallel dispatch and combine kernels over NVLink and RDMA. ([arXiv](https://arxiv.org/abs/2412.19437), [DeepEP GitHub](https://github.com/deepseek-ai/DeepEP))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon, Claude Opus 5.5). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
