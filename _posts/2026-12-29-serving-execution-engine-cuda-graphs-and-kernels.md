---
title: "Inside the Serving Executor: Workers, Piecewise CUDA Graphs, and Kernel Dispatch"
date: 2026-12-29 12:00:00 -0800
categories: [Systems, Inference]
tags: [inference, llm-serving, vllm, sglang, cuda-graphs, torch-compile, kernels]
mermaid: true
math: true
---

{% include katex.html %}

*Part 5 of a ten-part series on serving engines from the inside. Pinned to vLLM 0.32.0 ([`5df63a7`](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be)) and SGLang 0.5.22 ([`baa9bef`](https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d)). [Part 4]({% post_url 2026-12-29-kv-cache-ledger-and-cache-kinds-as-types %}) examined Layer 3's KV ledger. This part drops into Layer 4: how the model executor turns a `SchedulerOutput` into GPU kernels with minimal CPU launch overhead.*

Upgrade a four-GPU tensor-parallel Llama-3.1-70B FP8 deployment from H100 SXM5 to B200 SXM and check the roofline math. Peak HBM bandwidth jumps from 3.35 TB/s to 8.0 TB/s, cutting single-token GPU decode time from 7.86 ms down to 3.60 ms.[^1][^2] Now accidentally leave `--enforce-eager` on from a debugging run, or hit an uncaptured shape in production, and watch the profiler. Decode latency does not drop to 3.60 ms. It stalls near 6.8 ms per token. Your four Blackwell GPUs sit idle for nearly half of every step.

Nothing broke on the silicon. NVLink is not saturated, Tensor Cores are barely warm, and the scheduler built a clean batch. The bottleneck is one Python thread on the host CPU walking an 80-layer transformer and issuing 968 individual `cudaLaunchKernel` calls per token. At 7 microseconds of CPython frame evaluation, PyTorch dispatch, and CUDA driver overhead per op, the host burns 6.78 ms just *describing* 3.60 ms of GPU work. Faster silicon makes that wall worse. GPU bandwidth keeps doubling while single-threaded CPython dispatch barely moves.

Layer 4 removes the CPU from the GPU's critical path without giving up dynamic continuous batching. That boils down to four engineering problems: crossing into worker processes cheaply, mutating persistent input buffers via diffs, capturing CUDA graphs around dynamic attention metadata, and dispatching compiled C++/CUDA kernels without hiding GPU-CPU sync stalls in the forward pass.

## Executor topologies and the cost of crossing into Layer 4

Before a kernel launches, Layer 2's batch decision has to reach the process holding the CUDA context. [Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %}) mapped how vLLM and SGLang split processes across ranks. Inside Layer 4, vLLM changes its own execution path the moment you move past one GPU.

vLLM routes step execution through `Executor` subclasses under `vllm/v1/executor/`, chosen at startup by `ParallelConfig` via `distributed_executor_backend`:[^3]

- **`UniProcExecutor` (`uni`).** Active only when `world_size_across_dp == 1` (`-tp 1 -dp 1`). `EngineCore` builds the `Worker` and `GPUModelRunner` inside its own process. `execute_model(scheduler_output)` is a direct Python call: zero IPC, zero serialization, one shared GIL.
- **`MultiprocExecutor` (`mp`).** Default for single-node multi-GPU runs (`-tp 2`, `-dp 2`, or both). It spawns one `WorkerProc` (`VllmWorker`) subprocess per GPU and drives them through `collective_rpc`. Every step, `EngineCore` broadcasts `SchedulerOutput` over a lock-free, single-writer, multi-reader shared-memory ring buffer (`MessageQueue` in `vllm/distributed/device_communicators/shm_broadcast.py`).[^4] Every worker reads the same bytes directly, runs its shard, and joins NCCL or custom all-reduces. Only the output rank (TP rank 0 of the last pipeline stage) returns `ModelRunnerOutput`.
- **`RayDistributedExecutor` (`ray`).** Used for multi-node parallelism where POSIX shared memory ends at the host NIC. Workers run as Ray actors driven by remote RPC (and compiled-DAG paths for tight control loops), accepting higher dispatch jitter to span machines.

SGLang skips per-step scheduler-to-worker IPC on a node. Each TP rank runs a `Scheduler` process that owns `TpModelWorker` (`python/sglang/srt/managers/tp_worker.py`) and `ModelRunner` (`python/sglang/srt/model_executor/model_runner.py`) in-process.[^5] Rank 0 broadcasts incoming requests to peers over Gloo once at arrival. Every rank then computes the identical schedule locally and passes its `ScheduleBatch` straight into `TpModelWorker` as a live Python reference.

```mermaid
flowchart LR
    subgraph V1["vLLM MultiprocExecutor (TP=2)"]
        EC["EngineCore: Scheduler + KVCacheManager"]
        SHM["MessageQueue shared-memory ring buffer"]
        W0["VllmWorker-0: GPUModelRunner + InputBatch"]
        W1["VllmWorker-1: GPUModelRunner + InputBatch"]
        EC -->|"SchedulerOutput diff every step"| SHM
        SHM --> W0
        SHM --> W1
        W0 -->|"ModelRunnerOutput from output rank"| EC
    end

    subgraph SG["SGLang Co-located Workers (TP=2)"]
        S0["Rank-0 Process: Scheduler + TpModelWorker + ModelRunner"]
        S1["Rank-1 Process: Scheduler + TpModelWorker + ModelRunner"]
        S0 -->|"broadcast_pyobj on new requests only"| S1
    end
```

This is a classic benchmarking trap. Profiling vLLM at `-tp 1` exercises `UniProcExecutor` and hides `MessageQueue` serialization, worker wake-up latency, and the cross-process async pipeline. Adding `-tp 2` flips the executor to `MultiprocExecutor` on the same model. Never trust a single-GPU CPU profile to predict multi-GPU dispatch cost.

## Persistent input buffers: applying diffs instead of rebuilding the world

Once `SchedulerOutput` lands in `GPUModelRunner`, vLLM V0 used to burn milliseconds every step rebuilding `input_ids`, `positions`, `block_tables`, `slot_mapping`, and sampling tensors from scratch in Python loops. Think about 256 active decodes running at 10 ms per token. Ninety-nine percent of their metadata never changed between step $$t - 1$$ and step $$t$$. Paying $$O(B \times \text{max\_blocks})$$ Python and PCIe work every token just to re-tell the GPU where 250 unchanged sequences live is pure waste.

vLLM V1 kills that rebuild with **Persistent Batching**.[^6] The wire struct `SchedulerOutput` (`vllm/v1/core/sched/output.py`) carries only deltas:[^7]

- `scheduled_new_reqs` (`list[NewRequestData]`): fresh requests with full prompt IDs, initial blocks, and sampling parameters. Sent once.
- `scheduled_cached_reqs` (`CachedRequestData`): running requests already tracked on the worker. Sends only newly allocated `new_block_ids` (only when a sequence crosses a block boundary), resumed tokens after preemption, and updated counts.
- `finished_req_ids`: IDs to drop from worker memory.

Each worker holds two persistent structures from `vllm/v1/worker/gpu_input_batch.py`: a `requests: dict[str, CachedRequestState]` table and a preallocated `InputBatch` backed by fixed-capacity pinned NumPy buffers paired with static GPU mirrors (`input_ids`, `positions`, `seq_lens`, and `BlockTable` arrays in `vllm/v1/worker/gpu/block_table.py`).[^8]

At the top of `execute_model(scheduler_output)`, `_update_states()` patches `InputBatch` in place:

1. **Evict finished and preempted rows.** Drop finished IDs from `self.requests` and mark their row indices vacant in `req_id_to_index`.
2. **Condense holes lazily.** Mid-batch removals leave gaps inside `[0, num_reqs)`. Rather than shifting every row on every deletion, `input_batch.condense()` swaps active tail rows into empty low indices so active sequences stay packed. Only swapped rows copy block-table and sampling metadata.
3. **Apply new rows and cached diffs.** New requests write one row in `token_ids_cpu` and `block_table`. Ongoing decodes append at most one block ID at a block boundary and bump a vectorized NumPy length counter.
4. **DMA-copy only active slices.** `_prepare_inputs()` gathers the flat `input_ids`, `positions`, and `slot_mapping` slices for the step's `num_scheduled_tokens` via NumPy indexing over pinned host memory, then issues `non_blocking=True` H2D copies into fixed-address GPU buffers.
5. **Patch async placeholders on device.** Under `AsyncScheduler` ([Part 3]({% post_url 2026-12-28-vllm-v1-scheduler-token-budgets-and-chunked-prefill %})), batch $$t + 1$$ arrives while step $$t$$ is still executing on GPU, so decoding requests carry `-1` placeholder IDs. Rather than stalling the host for step $$t$$'s D2H transfer, `GPUModelRunner` launches a tiny GPU kernel that overwrites those `-1` slots directly from step $$t$$'s on-device `sampled_token_ids` tensor.[^8]

SGLang hits the same $$O(1)$$ steady-state update inside one process. `ScheduleBatch` holds device-side `req_pool_indices` pointing straight into the GPU-resident `ReqToTokenPool`, so extending active decodes writes one new KV slot per sequence in place on the GPU instead of shipping block tables across PCIe every step.[^5]

## The CPU launch-overhead wall, quantified

Persistent batching shrinks input prep to microseconds. It does not touch the forward pass.

Every eager PyTorch op crosses the Python/C++ ABI detailed in [Crossing the Boundary: Custom Kernels and the C++/Python ABI in vLLM]({% post_url 2026-06-22-vllm-custom-kernels-and-abi %}): CPython evaluates a frame under the GIL, unboxes `PyObject*` arguments into `at::Tensor`, walks the PyTorch C++ dispatcher, validates preconditions, and invokes `cudaLaunchKernel`. Each crossing costs roughly 5 to 10 microseconds of CPU time before a single warp executes.[^9][^10]

Count the eager kernel launches in one Llama decoder layer:

1. Pre-attention `fused_add_rms_norm` (plain `rms_norm` on layer 0)
2. Merged `qkv_proj` GEMM
3. `rotary_embedding`
4. `reshape_and_cache` (writing new K/V vectors into paged blocks)
5. Paged attention (`unified_attention` / FlashAttention / FlashInfer)
6. Output projection `o_proj` GEMM
7. Post-attention `fused_add_rms_norm`
8. Merged `gate_up_proj` SwiGLU GEMM
9. `silu_and_mul` activation
10. `down_proj` GEMM

That is 10 kernels per layer at `TP = 1`, and 12 per layer at `TP > 1` (two AllReduces). Add ~8 fixed non-layer ops (embedding, final norm, `lm_head`, five sampler ops). Llama-3.2-1B (16 layers) fires 168 kernels per token. Llama-3.1-8B (32 layers) fires 328. Llama-3.1-70B (80 layers) fires 808 kernels at `TP = 1` and 968 at `TP = 2` or `TP = 4`, before counting unfused dynamic FP8 quantization kernels.

To see where the host starves the GPU, here is a first-principles analytical model against published NVIDIA H100 SXM5 and B200 SXM datasheet specs (75% sustained HBM bandwidth, 60% Tensor Core MFU, matching [Part 3]({% post_url 2026-12-28-vllm-v1-scheduler-token-budgets-and-chunked-prefill %})).[^1][^2] These are analytical roofline calculations, not live hardware runs. We model realistic host submission latencies: 7.0 microseconds per eager op, 12.0 microseconds per piecewise `cudaGraphLaunch` plus 18.0 microseconds per eager attention call, and 35.0 microseconds for one full-model `cudaGraphLaunch` (plus 5 eager sampler ops).[^9]

```python
"""First-principles roofline + host launch-tax model for Layer 4."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    d_model: int
    d_ff: int
    n_q: int
    n_kv: int
    vocab: int = 128_256
    weight_bytes: float = 2.0  # BF16 = 2.0, FP8 = 1.0
    kv_bytes: float = 2.0

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_q

    @property
    def non_emb_params(self) -> int:
        attn = self.d_model * (self.d_model + 2 * self.n_kv * self.d_head + self.d_model)
        mlp = 3 * self.d_model * self.d_ff
        return self.layers * (attn + mlp)

    @property
    def active_weight_bytes(self) -> float:
        # 1. Body weights in target precision; lm_head kept in BF16 for logit accuracy.
        return self.non_emb_params * self.weight_bytes + self.vocab * self.d_model * 2.0

    @property
    def kv_bytes_per_token(self) -> float:
        return 2.0 * self.layers * self.n_kv * self.d_head * self.kv_bytes


@dataclass(frozen=True)
class GpuSpec:
    name: str
    hbm_bw_tb_s: float
    bf16_tflops: float
    fp8_tflops: float
    bw_eff: float = 0.75
    mfu: float = 0.60
    nvlink_bw_gb_s: float = 450.0
    allreduce_lat_us: float = 5.0


def decode_gpu_ms(model: ModelSpec, gpu: GpuSpec, tp: int, batch: int, ctx_len: int = 2048) -> float:
    eff_bw = gpu.hbm_bw_tb_s * 1e12 * gpu.bw_eff
    peak_tf = gpu.fp8_tflops if model.weight_bytes == 1.0 else gpu.bf16_tflops
    eff_flops = peak_tf * 1e12 * gpu.mfu

    # 2. Linear layers: HBM weight-read floor vs. Tensor Core FLOPs per TP shard.
    w_bytes = model.active_weight_bytes / tp
    lin_flops = 2.0 * (model.non_emb_params + model.vocab * model.d_model) / tp * batch
    t_linear = max(w_bytes / eff_bw, lin_flops / eff_flops)

    # 3. Decode attention: streaming ctx_len KV tokens per active request.
    kv_read = (model.kv_bytes_per_token / tp) * batch * ctx_len
    attn_flops = 4.0 * model.layers * (model.n_q / tp) * model.d_head * batch * ctx_len
    t_attn = max(kv_read / eff_bw, attn_flops / eff_flops)

    # 4. Two TP AllReduces per layer over NVLink (latency + ring payload).
    t_comm = 0.0
    if tp > 1:
        ring_bytes = 2.0 * (tp - 1) / tp * (batch * model.d_model * 2.0)
        t_comm = 2.0 * model.layers * (
            gpu.allreduce_lat_us * 1e-6 + ring_bytes / (gpu.nvlink_bw_gb_s * 1e9)
        )
    return (t_linear + t_attn + t_comm) * 1e3


def host_launch_ms(layers: int, tp: int, mode: str) -> float:
    # 5. 10 eager ops/layer at TP=1 (+2 AllReduce at TP>1) + 8 non-layer ops.
    ops_per_layer = 10 + (2 if tp > 1 else 0)
    if mode == "eager":
        return (layers * ops_per_layer + 8) * 7.0 / 1e3
    if mode == "piecewise":
        # (L + 1) piecewise graph replays + L eager attention calls + 5 sampler ops.
        return ((layers + 1) * 12.0 + layers * 18.0 + 5 * 7.0) / 1e3
    if mode == "full":
        # 1 full-model cudaGraphLaunch + 5 sampler ops outside the graph.
        return (35.0 + 5 * 7.0) / 1e3
    raise ValueError(mode)
```

With clean async overlap, step time is floored at $$\max(T_{\text{gpu}}, T_{\text{launch}})$$. The share $$T_{\text{launch}} / \max(T_{\text{gpu}}, T_{\text{launch}})$$ shows how much of the step the CPU spends solely on kernel submission. At 100%, the GPU has drained its queue and waits on Python.

Single-sequence decode ($$B = 1$$, context length 2,048 tokens):

| Model and GPU config | Eager kernels | $$T_{\text{gpu}}$$ (ms) | Eager (ms) | Eager share | Piecewise (ms) | Piecewise share | Full (ms) | Full share | Eager / GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B BF16, H100 TP=1 | 168 | 1.01 | 1.18 | 100.0% | 0.53 | 52.2% | 0.070 | 6.93% | 1.16x |
| Llama-3.2-1B BF16, B200 TP=1 | 168 | 0.42 | 1.18 | 100.0% | 0.53 | 100.0% | 0.070 | 16.54% | 2.78x |
| Llama-3.1-8B BF16, H100 TP=1 | 328 | 6.08 | 2.30 | 37.8% | 1.01 | 16.6% | 0.070 | 1.15% | 0.38x |
| Llama-3.1-8B BF16, B200 TP=1 | 328 | 2.55 | 2.30 | 90.2% | 1.01 | 39.5% | 0.070 | 2.75% | 0.90x |
| Llama-3.1-70B FP8, H100 TP=2 | 968 | 14.91 | 6.78 | 45.4% | 2.45 | 16.4% | 0.070 | 0.47% | 0.45x |
| Llama-3.1-70B FP8, H100 TP=4 | 968 | 7.86 | 6.78 | 86.2% | 2.45 | 31.1% | 0.070 | 0.89% | 0.86x |
| Llama-3.1-70B FP8, B200 TP=1 | 808 | 11.81 | 5.66 | 47.9% | 2.45 | 20.7% | 0.070 | 0.59% | 0.48x |
| Llama-3.1-70B FP8, B200 TP=4 | 968 | 3.60 | 6.78 | 100.0% | 2.45 | 68.0% | 0.070 | 1.95% | 1.88x |

At batch size $$B = 32$$ (context length 2,048), KV reads stretch $$T_{\text{gpu}}$$, yet B200 remains pinned against the host wall:

| Model and GPU config ($$B = 32$$) | $$T_{\text{gpu}}$$ (ms) | Eager (ms) | Eager share | Piecewise (ms) | Piecewise share | Full (ms) | Full share | Eager / GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B BF16, H100 TP=1 | 1.84 | 1.18 | 64.0% | 0.53 | 28.7% | 0.070 | 3.81% | 0.64x |
| Llama-3.2-1B BF16, B200 TP=1 | 0.77 | 1.18 | 100.0% | 0.53 | 68.5% | 0.070 | 9.09% | 1.53x |
| Llama-3.1-8B BF16, H100 TP=1 | 9.39 | 2.30 | 24.4% | 1.01 | 10.7% | 0.070 | 0.75% | 0.24x |
| Llama-3.1-8B BF16, B200 TP=1 | 3.93 | 2.30 | 58.4% | 1.01 | 25.6% | 0.070 | 1.78% | 0.58x |
| Llama-3.1-70B FP8, H100 TP=2 | 17.16 | 6.78 | 39.5% | 2.45 | 14.3% | 0.070 | 0.41% | 0.39x |
| Llama-3.1-70B FP8, H100 TP=4 | 9.17 | 6.78 | 73.9% | 2.45 | 26.7% | 0.070 | 0.76% | 0.74x |
| Llama-3.1-70B FP8, B200 TP=1 | 13.55 | 5.66 | 41.7% | 2.45 | 18.1% | 0.070 | 0.52% | 0.42x |
| Llama-3.1-70B FP8, B200 TP=4 | 4.17 | 6.78 | 100.0% | 2.45 | 58.7% | 0.070 | 1.68% | 1.63x |

Three rows tell the whole story. On Llama-3.2-1B on B200 at $$B = 1$$, eager dispatch runs 2.78x slower than the GPU, and even *piecewise* graphs (0.53 ms across 17 pieces and 16 eager attention ops) overrun the 0.42 ms hardware floor. Only a full CUDA graph unlocks HBM3e speed for a 1B draft model. On Llama-3.1-8B on B200 at $$B = 1$$, eager launch consumes 90.2% of the step budget, leaving almost nothing for scheduling or IPC. And on Llama-3.1-70B FP8 at TP=4 on B200, eager mode still stalls the GPUs at $$B = 32$$ (6.78 ms vs. 4.17 ms, a 1.63x penalty), whereas piecewise cuts launch time to 2.45 ms and full graphs drop it to 0.070 ms (1.68%).

Real timelines are worse than $$\max(T_{\text{gpu}}, T_{\text{launch}})$$. Back-to-back elementwise kernels (RMSNorm, RoPE, `reshape_and_cache`, dynamic quant) finish in 2 to 4 microseconds on Hopper or Blackwell while Python needs 7 microseconds to submit each one. Whenever the command queue runs dry right before a short kernel, the GPU takes a micro-bubble even if total $$T_{\text{gpu}} > T_{\text{launch}}$$. On an Nsight Systems trace, eager decode looks like a comb: tall GEMM spikes separated by blank gaps while the CPU catches up.

### Why monolithic CUDA graphs break on mixed chunked-prefill batches

If one `cudaGraphLaunch` shrinks host dispatch to ~35 microseconds, why not capture the entire model once and stop?[^9][^10]

Because `cudaStreamBeginCapture` freezes kernel pointers, grid dimensions, block dimensions, and raw GPU virtual addresses inside `cudaGraphExec_t`. Unified chunked prefill breaks every piece of that static contract:

- **Mixed token packing.** One vLLM V1 batch packs 1-token decodes alongside 1-to-2,048-token prefill chunks into `[num_tokens, hidden_size]`. Token-wise ops (`qkv_proj`, `o_proj`, MLPs, RMSNorm, RoPE, SiLU) ignore request boundaries; their shape depends solely on `num_tokens`.
- **Ragged attention metadata.** Attention needs per-step `cu_seqlens_q`, `seq_lens`, `block_tables`, and `slot_mapping`. Every single one shifts from step to step.
- **CPU-side tile planning.** Inference attention backends like FlashInfer run a host-side `plan()` pass to partition variable KV lengths across SMs and select prefill vs. decode tiles.[^11] Capturing a monolithic graph for every `(num_prefill_reqs, num_prefill_tokens, num_decode_reqs, max_seq_len)` combination is impossible.

You cannot capture one static graph for arbitrary mixed batches. You also cannot eat 800 eager kernel launches per step. That deadlock is why vLLM V1 splits the graph.

## Piecewise CUDA graphs, `torch.compile`, and `FULL_AND_PIECEWISE`

Only attention sees the ragged batch geometry. Everything between attention layers is a pure function of one integer: `num_tokens`.

vLLM V1 turns that seam into a compiler architecture combining `torch.compile` with piecewise CUDA graphs (`CompilationMode.VLLM_COMPILE`, originally `CompilationLevel.PIECEWISE`, paired with `CUDAGraphMode` under `vllm/compilation/`).[^12][^13] [What torch.compile Sees, and What It's Blind To]({% post_url 2026-07-22-how-torch-compile-works %}) showed how TorchDynamo intercepts Python bytecode via PEP 523 to emit FX graphs and how accidental graph breaks kill performance. vLLM uses intentional split boundaries instead.

Inside `vllm/compilation/backends.py` (`VllmBackend`), `piecewise_backend.py`, `cuda_graph.py` (`CUDAGraphWrapper`), and `vllm/v1/cudagraph_dispatcher.py`, startup runs four steps:[^13]

1. **Single symbolic FX capture.** Attention enters the model through opaque `torch.library` ops registered in `CompilationConfig.splitting_ops` (`vllm::unified_attention`, `vllm::unified_attention_with_output`, and MLA equivalents). Because each op carries a fake/meta kernel and never decomposes in AOTAutograd, Dynamo traces all $$L$$ layers into one unbroken FX graph with symbolic token count `s0 = num_tokens`.
2. **Custom FX fusion passes.** `VllmBackend` applies vLLM's dialect rewrites (fusing residual-add + RMSNorm + FP8 quant or SiLU-and-Mul + quant, covered in [vLLM's op IR]({% post_url 2026-06-17-vllm-op-ir-where-inference-meets-compiler %})).
3. **Graph partitioning at `splitting_ops`.** `PiecewiseCompileInterpreter` slices the FX graph at every attention node. An $$L$$-layer model becomes $$L + 1$$ pure token-wise subgraphs (Piece 0 through Piece $$L$$) separated by $$L$$ standalone attention calls.
4. **Inductor lowering and per-bucket capture.** TorchInductor compiles each non-attention piece for symbolic `s0`. During `compile_or_warm_up_model()`, vLLM sweeps `cudagraph_capture_sizes` from largest down to smallest, capturing each piece $$0 \dots L$$ per bucket $$M$$ inside `CUDAGraphWrapper` over one shared memory pool.

At runtime, `CudagraphDispatcher` reads the step's `BatchDescriptor` (`num_tokens`, `uniform_decode`) and routes according to `CUDAGraphMode`:[^12][^13]

| `CUDAGraphMode` | Uniform decode steps | Prefill and mixed steps | Trade-off |
|---|---|---|---|
| `NONE` | Eager (or Inductor without graphs) | Eager | Zero graph VRAM; full CPU launch wall |
| `PIECEWISE` | $$L+1$$ graph pieces + $$L$$ eager attention calls | $$L+1$$ graph pieces + $$L$$ eager attention calls | Broadest compatibility; still pays $$L$$ eager attention dispatches on decode |
| `FULL` | 1 monolithic CUDA graph | 1 monolithic CUDA graph (if supported) | Lowest host tax; needs capture-safe attention on every batch shape |
| `FULL_DECODE_ONLY` | 1 monolithic CUDA graph | Eager (`NONE`) | Fast decode; eager tax returns on every chunked prefill step |
| `FULL_AND_PIECEWISE` (V1 default) | 1 monolithic CUDA graph | $$L+1$$ graph pieces + $$L$$ eager attention calls | Fastest across both workloads; largest capture count |

```mermaid
flowchart TB
    SO["SchedulerOutput diff arrives at GPUModelRunner"]
    IB["InputBatch._update_states and pinned H2D slice copy"]
    DISP["CudagraphDispatcher checks BatchDescriptor"]

    SO --> IB --> DISP

    DISP -->|"uniform decode and backend supports FULL"| FBUF["Copy metadata to static decode buffers and pad to bucket M"]
    FBUF --> FG["Single cudaGraphLaunch covering all L layers including attention"]
    FG --> SAMP["Slice active logits and run Sampler"]

    DISP -->|"mixed chunked prefill or decode fallback: PIECEWISE"| PBUF["Pad flat token tensor to bucket M in static buffer"]
    PBUF --> P0["Piece 0 CUDAGraph replay: Embed + Layer 0 Norm, QKV, RoPE"]
    P0 --> A0["Eager vllm::unified_attention_with_output on unpadded metadata"]
    A0 --> P1["Piece 1 CUDAGraph replay: Layer 0 O-proj, MLP + Layer 1 Norm, QKV, RoPE"]
    P1 --> AN["Repeat across Layers 1 to L-1"]
    AN --> PL["Piece L CUDAGraph replay: Final O-proj, MLP, Final Norm"]
    PL --> SAMP
```

Why can `FULL_AND_PIECEWISE` capture attention inside a monolithic graph for uniform decode when it fails on mixed batches? Two tricks make FlashAttention-3, FlashInfer, TritonAttention, and FlashMLA capture-safe on uniform decode:

1. **Indirect device-resident metadata.** Every sequence has query length 1 (or uniform $$1 + k$$ under speculative verify), so the kernel launch grid depends only on padded batch size $$M$$ and head count. Dynamic `seq_lens`, `block_tables`, and `slot_mapping` copy into *fixed-address static GPU buffers* before `graph.replay()`, and kernels dereference them from device memory rather than baking sequence lengths into host launch args.
2. **Pre-replay planning into fixed workspaces.** FlashInfer runs `plan()` on the CPU right before `graph.replay()`, writing updated split-KV schedules into static device buffers whose addresses were captured at startup.[^11] Addresses and grid dimensions never change, while context lengths vary freely.

FX-level splitting creates one nasty compiler conflict. Chopping the graph around `vllm::unified_attention_with_output` *before* Inductor runs blocks cross-boundary fusions like folding FP8 output quantization into attention's epilogue. Clearing `splitting_ops` restores fusion but breaks piecewise capture. vLLM's cleaner path pushes partitioning inside Inductor (`CompilationConfig.use_inductor_graph_partition=True`), letting fusion finish on the full graph before slicing the lowered schedule around attention.[^13]

### Walking the hot path: `InputBatch` diffs into piecewise dispatch

Here is how persistent diffs, on-device async patching, `CudagraphDispatcher`, and piecewise replay fit together inside `GPUModelRunner`:

```python
# Condensed architectural sketch modeled on vllm/v1/worker/gpu_model_runner.py,
# gpu_input_batch.py, and compilation/cuda_graph.py @ 5df63a7.
class GPUModelRunnerSketch:
    def execute_model(self, scheduler_output):
        # 1. Mutate persistent CPU/NumPy buffers with incremental diffs rather
        #    than rebuilding per-request metadata arrays every step.
        self._update_states(scheduler_output)
        num_tokens = scheduler_output.total_num_scheduled_tokens
        if num_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT

        # 2. Vectorized NumPy gather in pinned memory + async H2D DMA into
        #    fixed-address static GPU buffers.
        attn_metadata = self._prepare_inputs(scheduler_output)

        # 3. Under AsyncScheduler, batch t+1 carries -1 placeholders while step t
        #    is still on GPU. Patch on-device from prev_sampled_token_ids so the
        #    host never stalls on a D2H sync.
        if self.use_async_scheduling:
            self._patch_async_input_ids_on_gpu(self.prev_sampled_token_ids)

        # 4. Dispatch chooses FULL (uniform decode) vs. PIECEWISE (mixed chunk)
        #    and returns the smallest captured bucket M >= num_tokens.
        cg_mode, num_tokens_padded = self.cudagraph_dispatcher.dispatch(
            num_tokens=num_tokens,
            is_uniform_decode=attn_metadata.is_uniform_decode,
        )

        # 5. Slice static buffers to M. Tail rows [num_tokens:M] carry seq_lens=0
        #    and slot_mapping=-1 so attention skips them and protects live KV.
        input_ids = self.static_input_ids[:num_tokens_padded]
        positions = self.static_positions[:num_tokens_padded]

        # 6. Publish per-step attention metadata in ForwardContext so compiled
        #    pieces stay pure functions of tensor shape [M, d] while eager
        #    attention pulls exact unpadded metadata from thread-local state.
        with set_forward_context(attn_metadata, cg_mode=cg_mode, num_tokens_padded=num_tokens_padded):
            if cg_mode == CUDAGraphMode.FULL:
                hidden_states = self.full_cudagraphs[num_tokens_padded].replay(
                    input_ids, positions
                )
            else:
                # Alternates Piece_k (CUDAGraphWrapper replay at bucket M) and
                # eager torch.ops.vllm.unified_attention_with_output (unpadded).
                hidden_states = self.compiled_model(input_ids, positions)

        # 7. Strip padded tail before computing logits and sampling.
        active_hidden = hidden_states[:num_tokens]
        logits = self.model.compute_logits(active_hidden[attn_metadata.logit_indices])
        return self.sampler(logits, self.input_batch.sampling_metadata)
```

Step 6's `set_forward_context(...)` is the hinge. Compiled pieces never accept `block_tables` or `seq_lens` as inputs; they only see padded `[M, d]` tensors. When execution hits `vllm::unified_attention_with_output`, the custom op reads the active `attn_metadata` from context and runs attention over the exact unpadded batch.

## Bucket padding waste, SGLang's `CudaGraphRunner`, and the roofline surprise

Every live step of $$n$$ tokens pads up to the smallest captured bucket $$M \ge n$$. Too few buckets waste GPU time; too many bloat startup latency and VRAM.

In vLLM, `_set_cudagraph_sizes` (`vllm/config/vllm.py`) builds a multi-stride grid by default: `[1, 2, 4]`, step 8 from `8` to `248`, then step 16 from `256` to `max_graph_size` (default `512`, higher on Blackwell), clamped to $$\min(\text{max\_num\_seqs} \times \text{decode\_query\_len} \times 2, \text{default\_max\_graph\_size})$$.[^14] That yields 51 graphs over `[1, 512]`.

SGLang drives decode capture in `CudaGraphRunner` (`python/sglang/srt/model_executor/cuda_graph_runner.py`). Its `get_batch_sizes_to_capture()` starts from `cuda_graph_config`, filters every bucket by attention-TP and context-parallelism divisibility constraints, and clamps to `req_to_token_pool.size`.[^15] Default decode ladders follow a similar multi-stride pattern (e.g., `1, 2, 4, 8, 12, 16, 24, ...` up to `--cuda-graph-max-bs`, often `160` or `256`). Because SGLang separates extend and decode steps by default, `CudaGraphRunner` originally covered pure decode; for prefill and mixed chunked batches, SGLang added `PiecewiseCudaGraphRunner` (`piecewise_cuda_graph_runner.py`, enabled via `--enable-piecewise-cuda-graph`).[^15]

Running our analytical model across uniform token counts shows how sharply the ladder shapes padding waste:

| Bucket schedule | Range | Graphs | Mean token padding | Worst-case token padding |
|---|---|---:|---:|---:|
| vLLM default (step 8 to 256, step 16 to 512) | `[1, 64]` | 11 | 14.10% | 77.78% (`9 -> 16`) |
| Power-of-2 | `[1, 64]` | 7 | 33.70% | 93.94% (`33 -> 64`) |
| vLLM default (step 8 to 256, step 16 to 512) | `[1, 256]` | 35 | 5.43% | 77.78% (`9 -> 16`) |
| Power-of-2 | `[1, 256]` | 9 | 37.01% | 98.45% (`129 -> 256`) |
| vLLM default (step 8 to 256, step 16 to 512) | `[1, 512]` | 51 | 3.74% | 77.78% (`9 -> 16`) |
| vLLM step-8 everywhere | `[1, 512]` | 67 | 3.19% | 77.78% (`9 -> 16`) |
| vLLM default + single bucket `12` | `[1, 512]` | 52 | 3.44% | 60.00% (`5 -> 8`) |
| Power-of-2 | `[1, 512]` | 10 | 37.72% | 99.22% (`257 -> 512`) |

Stop before you panic over 77.8% padding at `9 -> 16`. **Token padding is not latency penalty.**

Check Llama-3.1-8B BF16 against our roofline model on H100 SXM5 (5.97 ms weight floor, 236.2-token linear ridge) and B200 SXM (2.50 ms weight floor, 225.0-token linear ridge):

| Live tokens $$n \to M$$ | Schedule | Token pad | H100 linear time | H100 penalty | B200 linear time | B200 penalty |
|---|---|---:|---:|---:|---:|---:|
| `9 -> 16` | vLLM default or Power-of-2 | 77.8% | 5.97 to 5.97 ms | +0.0% | 2.50 to 2.50 ms | +0.0% |
| `33 -> 40` | vLLM default | 21.2% | 5.97 to 5.97 ms | +0.0% | 2.50 to 2.50 ms | +0.0% |
| `33 -> 64` | Power-of-2 | 93.9% | 5.97 to 5.97 ms | +0.0% | 2.50 to 2.50 ms | +0.0% |
| `129 -> 136` | vLLM default | 5.4% | 5.97 to 5.97 ms | +0.0% | 2.50 to 2.50 ms | +0.0% |
| `129 -> 256` | Power-of-2 | 98.4% | 5.97 to 6.48 ms | +8.4% | 2.50 to 2.85 ms | +13.8% |
| `257 -> 272` | vLLM default | 5.8% | 6.50 to 6.88 ms | +5.8% | 2.86 to 3.02 ms | +5.8% |
| `257 -> 512` | Power-of-2 | 99.2% | 6.50 to 12.95 ms | +99.2% | 2.86 to 5.69 ms | +99.2% |

Below the compute ridge, dense linear layers are completely weight-bandwidth bound. Multiplying 9 tokens or 16 tokens against 14 GB of BF16 weights reads the exact same 14 GB from HBM; the extra FLOPs disappear inside the memory transfer. That is why vLLM skips buckets `9..15`. Above the 236-token ridge, every padded token hits Tensor Core wall time directly. A power-of-2 ladder hitting `257 -> 512` doubles linear latency (+99.2%) for one extra token. Stepping by 16 above 256 caps that worst-case compute tax at 5.8%.

But dense GEMM immunity does not make padding free everywhere. Below the ridge, padding still hurts in three places:

1. **Full-graph decode attention.** Dummy rows `[n:M]` must carry `seq_lens = 0` and a sentinel `slot_mapping` (`-1` or a dedicated scratch page), or attention reads garbage KV pages and corrupts live cache blocks.
2. **Mixture-of-Experts routing.** In a 256-expert MoE model, a small live batch might touch 16 experts. Unmasked padding tokens routed to cold experts force extra HBM weight loads unless the router masks or steers padded slots.
3. **AllReduce traffic.** At `TP > 1`, padded activations ride over NVLink on every layer's AllReduce unless sliced first.

### The VRAM tax of CUDA graph memory pools

Capturing 51 buckets across 81 pieces on an 80-layer model produces 4,131 `cudaGraphExec_t` executables (plus full-decode graphs under `FULL_AND_PIECEWISE`). Giving each graph its own private activation workspace would eat tens of gigabytes and gut Layer 3's KV cache.

PyTorch prevents that blowup through **shared graph memory pools** (`torch.cuda.graph_pool_handle()`).[^16] Passing one pool handle to every `torch.cuda.graph(..., pool=graph_pool)` lets bucket 256 reuse the exact intermediate addresses allocated when capturing bucket 512, since only one graph replays on the compute stream at a time. Both vLLM (`get_global_graph_pool()`) and SGLang share one global pool and capture **largest bucket first**.[^12][^15] Largest-first is critical: the biggest capture sets the pool's physical high-water mark in contiguous segments so smaller captures nest inside without fragmenting the pool.

Even with pool sharing, CUDA graphs take real VRAM straight out of the KV pool:

- **Pinned high-water mark.** Peak intermediate activations for `max_cudagraph_capture_size` stay locked inside the graph pool forever; PyTorch's caching allocator cannot reclaim them for KV blocks.
- **CUDA driver metadata.** Each `cudaGraphExec_t` holds kernel parameter tables and device launch descriptors in driver memory. Thousands of piecewise graphs plus full-decode and speculative graphs cost hundreds of megabytes to multiple gigabytes of VRAM.
- **Startup profiling headroom.** In `EngineCore._initialize_kv_caches` ([Part 1]({% post_url 2026-10-28-anatomy-of-an-llm-serving-engine %})), workers report `determine_available_memory()` *before* KV allocation and real capture. vLLM runs a dummy profile against a throwaway graph pool so real capture will not OOM after KV blocks claim the remaining HBM. Over-estimating silently shrinks KV capacity; under-estimating crashes `compile_or_warm_up_model()`. Lowering `--max-cudagraph-capture-size` (or tightening `cudagraph_capture_sizes`) trades high-batch graph coverage directly for extra KV blocks.

## Kernel dispatch, the FFI boundary, and hidden sync traps

At the bottom of Layer 4 sits the contract between `torch.compile` and hand-tuned C++/CUDA/Triton kernels.

### `torch.library` as the compiler-kernel contract

Don't call a raw `pybind11` extension inside a compiled model's `forward()`. TorchDynamo cannot trace an unregistered C binding; it inserts a graph break, splits your FX graph in the wrong spot, and breaks piecewise capture.

vLLM registers custom ops through PyTorch's `torch.library` API (`TORCH_LIBRARY` / `torch.library.custom_op`).[^17] As [Crossing the Boundary]({% post_url 2026-06-22-vllm-custom-kernels-and-abi %}) covered, three pieces hold compilation together:

1. **Mutation annotations (`mutates_args` / `Tensor!`).** Attention kernels write outputs and KV pages in place to avoid allocations inside CUDA graphs. Honest mutation schemas prevent AOTAutograd from reordering reads ahead of writes.
2. **Fake (meta) kernels.** Dynamo traces with shape-only fake tensors, so every custom op needs a meta kernel propagating output shape, stride, and dtype symbolically.
3. **Opaque non-decomposition.** Registering under `CompositeExplicitAutograd` or as an opaque `torch.library` op keeps the node whole in FX, giving `VllmBackend` the exact `vllm::unified_attention_with_output` boundary listed in `splitting_ops`.

### Startup backend selection: zero branches on the hot path

Branching on GPU architecture or dtype inside `forward()` wastes host cycles and fragments Dynamo guards. Both engines resolve kernel backends **once at startup**.

For **attention**, vLLM's V1 registry (`vllm/v1/attention/backends/registry.py`) walks candidates in priority order using `AttentionBackend.validate_configuration()` against SM version, head dim, KV dtype, block size, sliding window, and MLA/multimodal masks:[^18]

- **FlashAttention (`FLASH_ATTN`, FA2/FA3/FA4).** Default dense causal path on NVIDIA GPUs. FlashAttention-3 uses Hopper (SM90) warp specialization, async TMA loads, WGMMA pipelining, and FP8 block quantization to overlap softmax with matmuls.[^19]
- **FlashInfer (`FLASHINFER`).** Inference-first library supporting block-sparse paged KV, ragged batches, shared-prefix cascade attention, JIT templates, CUDA-graph planning, and SM90/SM100 decode paths (XQA / `trtllm-gen`).[^11]
- **TritonAttention (`TRITON_ATTN_VLLM_V1`).** Portable Triton kernels across NVIDIA and AMD, also paired inside composite backends (e.g., bidirectional image prefixes in Triton plus causal text in FA3/FlashInfer).[^18]
- **FlashMLA.** DeepSeek's compressed-KV and sparse attention kernels for Multi-head Latent Attention models.[^20]

For **quantized GEMMs**, linear layers bind at weight-loading time and repack weights offline into each kernel's tiled layout:

- **Marlin.** W4A16 and W8A16 weight-only GEMMs with async global loads, register-level dequantization, and L2 activation reuse for near-4x bandwidth speedups at small-to-medium batch sizes.[^21]
- **CUTLASS FP8 and NVFP4.** NVIDIA's SM90/SM100 templates powering Hopper TMA FP8 GEMMs and Blackwell TMEM block-scaled NVFP4/MXFP4 GEMMs.[^22]
- **DeepGEMM.** Lightweight JIT-compiled FP8/BF16 dense and MoE grouped GEMMs with fine-grained scaling.[^23]

I prefer startup-bound dispatch with explicit CLI overrides (`--attention-backend`) over opaque runtime heuristics. When tail latency regresses after an image bump, you want one startup log line naming the exact kernel, not a dynamic switch flipping at batch size 64.

### The silent killer: hidden GPU-CPU synchronization points

Wire up `MultiprocExecutor`, persistent `InputBatch` diffs, `FULL_AND_PIECEWISE` CUDA graphs, FlashAttention-3, and CUTLASS FP8. Then merge one three-line PR in a custom logits processor or multimodal hook, and throughput drops 30%.

Almost always, the bug is a hidden GPU-CPU synchronization inside `execute_model`. One stray sync does two ugly things at once: it fails `cudaStreamBeginCapture` outright with `cudaErrorStreamCaptureUnsupported`, and it collapses async overlap from $$\max(T_{\text{gpu}}, T_{\text{cpu}})$$ toward $$T_{\text{gpu}} + T_{\text{cpu}}$$, stalling `AsyncScheduler` right behind it.

Three patterns cause nearly every sync regression:

- **Device scalar reads.** `.item()`, `.tolist()`, or `if tensor.any():` on a CUDA tensor stalls the host until the entire stream drains.
- **Data-dependent shapes.** `torch.nonzero(mask)` or boolean indexing `x[mask]` forces a stream sync so the host learns how big an output tensor to allocate. Use fixed-capacity masked writes or `-1` sentinels instead.
- **Pageable `non_blocking=True` copies.** Passing `non_blocking=True` to `.to("cuda")` or `.copy_()` is *only* asynchronous from page-locked (`pin_memory=True`) host buffers. On pageable CPU memory, the CUDA driver silently stages through an internal pinned buffer and blocks the host thread. No exception, no warning, just a stall on every step.

Don't catch these by code review. Police them mechanically. PyTorch exposes `torch.cuda.set_sync_debug_mode("warn" | "error")`, and vLLM wraps it into a hot-path guard in `vllm/utils/gpu_sync_debug.py` via `VLLM_GPU_SYNC_CHECK`:[^24]

```python
# Policing hidden syncs on the Layer 4 hot path (vllm/utils/gpu_sync_debug.py @ 5df63a7).
# Run with: VLLM_GPU_SYNC_CHECK=error vllm serve ...
import torch
from vllm.utils.gpu_sync_debug import gpu_sync_allowed


def safe_step_prepare(cpu_pinned_ids: torch.Tensor, gpu_static_ids: torch.Tensor, n: int):
    # 1. Safe: pinned host memory lets non_blocking=True issue true async DMA.
    assert cpu_pinned_ids.is_pinned(), "Pageable tensor triggers hidden staging sync!"
    gpu_static_ids[:n].copy_(cpu_pinned_ids[:n], non_blocking=True)

    # 2. Traps (caught immediately by VLLM_GPU_SYNC_CHECK=error):
    #    if (gpu_static_ids[:n] < 0).any(): ...  # implicit cudaStreamSynchronize!
    #    active_idx = torch.nonzero(mask)        # shape depends on GPU data -> sync!


def audited_boundary_read(sampled_gpu_ids: torch.Tensor) -> list[int]:
    # 3. Exempt only the explicit async-output boundary after the D2H event clears.
    with gpu_sync_allowed():
        return sampled_gpu_ids.cpu().tolist()
```

vLLM's guard improves on PyTorch's raw global switch: it scopes enforcement via `ContextVars` for multi-task safety, suppresses benign Inductor compile-time syncs, and monkey-patches `Tensor.to`, `Tensor.cuda`, and `Tensor.copy_` to catch non-pinned `non_blocking=True` transfers that CUDA's own hook misses.[^24] Turn `VLLM_GPU_SYNC_CHECK=error` on in CI for every new model or logits processor.

Layer 4 is where software abstractions pay rent to silicon. Profile at your real TP topology, mutate pinned persistent buffers by diff, run `FULL_AND_PIECEWISE` so both uniform decode and chunked prefill stay off the eager launch wall, size capture buckets against the compute ridge and your KV budget, and break the build on any unapproved sync inside `execute_model`. Once a node's GPUs stop waiting on their own host CPU, the remaining latency moves up to [Cluster Routing and KV-Aware Scheduling]({% post_url 2026-12-29-cluster-routing-and-kv-aware-scheduling-llm-d %}) and out across interconnects in [Distributed Inference: Tensor Parallelism and NCCL]({% post_url 2026-12-30-distributed-inference-tensor-parallelism-nccl-topology %}).

## References

[^1]: **NVIDIA, "NVIDIA H100 Tensor Core GPU Datasheet."** Peak dense BF16 (989 TFLOPS), FP8 (1,979 TFLOPS), 3.35 TB/s HBM3 bandwidth, and NVLink 4.0 specs. ([NVIDIA Datasheet](https://resources.nvidia.com/en-us-tensor-core/nvidia-tensor-core-gpu-datasheet))

[^2]: **NVIDIA, "NVIDIA Blackwell Architecture Technical Brief."** B200 dual-die specs, 180 GB HBM3e up to 8.0 TB/s, 2,250 TFLOPS dense BF16, 4,500 TFLOPS dense FP8, NVFP4 Tensor Cores, and NVLink 5. ([NVIDIA Blackwell](https://resources.nvidia.com/en-us-blackwell-architecture))

[^3]: **vLLM V1 executor selection and backends.** `ParallelConfig` backend selection (`uni` vs. `mp` vs. `ray`), `UniProcExecutor`, `MultiprocExecutor`, and `RayDistributedExecutor` @ `5df63a7`. ([parallel.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/parallel.py), [uniproc_executor.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/executor/uniproc_executor.py), [multiproc_executor.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/executor/multiproc_executor.py), [ray_distributed_executor.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/executor/ray_distributed_executor.py))

[^4]: **vLLM shared-memory broadcast queue.** Single-writer, multi-reader `MessageQueue` ring buffer used by `MultiprocExecutor` to broadcast `SchedulerOutput` @ `5df63a7`. ([shm_broadcast.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/device_communicators/shm_broadcast.py))

[^5]: **SGLang co-located execution stack.** `TpModelWorker` and `ModelRunner` instantiated inside each rank's `Scheduler` process @ `baa9bef`. ([tp_worker.py](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/managers/tp_worker.py), [model_runner.py](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/model_executor/model_runner.py))

[^6]: **vLLM blog, "vLLM V1: A Major Upgrade to vLLM's Core Architecture," 2025-01-27.** Details V1's persistent batching with incremental NumPy diffs, `torch.compile` integration, and piecewise CUDA graphs. ([blog.vllm.ai](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html))

[^7]: **vLLM V1 `SchedulerOutput` delta transport.** `NewRequestData` and `CachedRequestData` carrying incremental block and token updates @ `5df63a7`. ([output.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/output.py))

[^8]: **vLLM V1 persistent batch and GPU model runner.** `CachedRequestState`, `InputBatch`, `GPUModelRunner._update_states`, async placeholder patching, and `BlockTable` @ `5df63a7`. ([gpu_input_batch.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_input_batch.py), [gpu_model_runner.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_model_runner.py), [block_table.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/block_table.py))

[^9]: **NVIDIA Developer Blog, "Getting Started with CUDA Graphs."** Stream capture (`cudaStreamBeginCapture`), instantiation, microsecond kernel launch overhead analysis, and `cudaGraphLaunch` replay semantics. ([NVIDIA Blog](https://developer.nvidia.com/blog/cuda-graphs/))

[^10]: **PyTorch Blog, "Accelerating PyTorch with CUDA Graphs."** Static shape and memory address constraints, `torch.cuda.graph`, and eliminating Python/dispatcher launch overhead on GPU hot paths. ([PyTorch Blog](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/))

[^11]: **Ye et al., "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving," MLSys 2025.** Block-sparse paged KV formats, JIT-compiled attention templates, and CUDA-graph-compatible load-balanced scheduling. ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005))

[^12]: **vLLM Documentation, "CUDA Graphs Design."** Architecture of `CUDAGraphMode` (`NONE`, `PIECEWISE`, `FULL`, `FULL_DECODE_ONLY`, `FULL_AND_PIECEWISE`), `CudagraphDispatcher`, `CUDAGraphWrapper`, and memory pool handling. ([docs.vllm.ai](https://docs.vllm.ai/en/latest/design/cuda_graphs/))

[^13]: **vLLM compilation and piecewise graph implementation.** `VllmBackend`, `PiecewiseBackend`, `CUDAGraphWrapper`, `splitting_ops`, and `CudagraphDispatcher` @ `5df63a7`. ([backends.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/compilation/backends.py), [piecewise_backend.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/compilation/piecewise_backend.py), [cuda_graph.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/compilation/cuda_graph.py), [cudagraph_dispatcher.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/cudagraph_dispatcher.py))

[^14]: **vLLM CUDA graph capture size generation.** `_set_cudagraph_sizes` stepped grid (`[1, 2, 4]`, step 8 to 256, step 16 to `max_graph_size`) and `CompilationConfig` @ `5df63a7`. ([vllm.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/vllm.py), [compilation.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/compilation.py))

[^15]: **SGLang CUDA graph runners.** `CudaGraphRunner`, `get_batch_sizes_to_capture` alignment filtering, padding logic, and `PiecewiseCudaGraphRunner` @ `baa9bef`. ([cuda_graph_runner.py](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/model_executor/cuda_graph_runner.py), [piecewise_cuda_graph_runner.py](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py))

[^16]: **PyTorch Documentation, "CUDA Semantics."** Asynchronous execution, pinned host memory requirements for `non_blocking=True`, CUDA graph memory pools (`torch.cuda.graph_pool_handle`), and `set_sync_debug_mode`. ([pytorch.org](https://pytorch.org/docs/stable/notes/cuda.html))

[^17]: **PyTorch Documentation, "`torch.library`."** Custom operator schema definition, mutation annotations, dispatch key registration, and fake/meta kernels for `torch.compile`. ([pytorch.org](https://pytorch.org/docs/stable/library.html))

[^18]: **vLLM V1 attention backend registry.** Startup capability validation and selection across `FLASH_ATTN`, `FLASHINFER`, `TRITON_ATTN_VLLM_V1`, and composite backends @ `5df63a7`. ([registry.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/attention/backends/registry.py))

[^19]: **Shah et al., "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision," NeurIPS 2024.** Hopper warp-specialization, asynchronous TMA/WGMMA pipelining, and FP8 block quantization. ([arXiv:2407.08608](https://arxiv.org/abs/2407.08608))

[^20]: **DeepSeek `FlashMLA`.** Optimized Multi-head Latent Attention and sparse attention kernels for compressed KV caches. ([GitHub](https://github.com/deepseek-ai/FlashMLA))

[^21]: **Frantar et al., "MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models."** Asynchronous global weight loading and L2 activation reuse for batched 4-bit weight-only GEMMs. ([arXiv:2408.11743](https://arxiv.org/abs/2408.11743))

[^22]: **NVIDIA `CUTLASS`.** High-performance CUDA C++ templates and CuTe DSL for Hopper FP8 and Blackwell SM100 block-scaled NVFP4/MXFP4 GEMMs. ([GitHub](https://github.com/NVIDIA/cutlass))

[^23]: **DeepSeek `DeepGEMM`.** Lightweight JIT-compiled FP8/BF16 dense and MoE grouped GEMM kernels with fine-grained scaling. ([GitHub](https://github.com/deepseek-ai/DeepGEMM))

[^24]: **vLLM GPU synchronization diagnostics.** `VLLM_GPU_SYNC_CHECK`, `ContextVar`-scoped `set_sync_debug_mode`, non-pinned copy checks, and `gpu_sync_allowed()` @ `5df63a7`. ([gpu_sync_debug.py](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/utils/gpu_sync_debug.py))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
