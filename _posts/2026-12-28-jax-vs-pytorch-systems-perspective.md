---
title: "JAX vs. PyTorch: A Systems-Level Comparative Analysis"
date: 2026-12-28 12:00:00 -0800
categories: [Systems, Compilers]
tags: [pytorch, jax, xla, torch-compile, compilers, autodiff, sharding, systems]
mermaid: true
math: true
---

{% include katex.html %}

Drop a ten-line gradient-clipping and momentum update into a compiled training loop, add a single guard to skip non-finite steps, and watch two runtimes expose their entire design in under a second.

Under `torch.compile`, that Python `if not torch.isfinite(norm):` runs without complaint. The loss curve looks healthy. Two weeks later, someone opens an Nsight Systems trace and spots a `cudaStreamSynchronize` wedged into every optimizer step, draining the GPU command queue while the host waits on one scalar boolean and slicing the update into two unfused kernels.

Under `jax.jit`, the same Python refuses to run. Before a single multiply executes, JAX aborts with `TracerBoolConversionError`. You rewrite the branch with `jax.lax.cond`, watch the compiler accept it, and then OOM your 64-device cluster on step one because pure functional updates doubled optimizer-state memory when you forgot `donate_argnums`.

Both ecosystems now target nearly identical middle-end machinery: functionalized SSA graphs, operator fusion, static memory planning, and compiler-scheduled collectives. They just made opposite bets on where the contract with Python ends. PyTorch assumes arbitrary imperative Python is legal and pays deep compiler complexity to recover purity after the fact. JAX assumes the IR is pure and pushes that discipline onto the programmer, buying whole-program guarantees downstream.

I have already traced the individual internals of [torch.compile]({% post_url 2026-07-22-how-torch-compile-works %}), [JAX tracing and jaxpr]({% post_url 2026-07-23-jax-tracing-and-jaxpr %}), [XLA's optimizer pipeline]({% post_url 2026-07-23-xla-review-and-critique %}), [JAX mesh sharding]({% post_url 2026-07-24-how-jax-shards-a-computation %}), and [Pallas, Mosaic, and Triton]({% post_url 2026-07-24-pallas-mosaic-triton %}) in standalone posts. Putting both stacks side by side across six systems axes shows where they actually diverge, where they are converging, and where both still hit the same ceiling.

## Two Pipelines, Same Silicon

Both stacks start in Python and end in tiled GEMMs, fused reductions, and NVLink or ICI collectives. The split sits in the top half of the pipeline.

```mermaid
flowchart TB
    subgraph PT["PyTorch 2.x Compilation Path"]
        direction TB
        P0["Imperative Python (in-place mutation, branches)"]
        P1["TorchDynamo (PEP 523 bytecode capture + C guards)"]
        P2["Eager CPython Fallback (on graph break)"]
        P3["FX Graph + AOTAutograd (functionalize, ATen decompositions, min-cut)"]
        P4["TorchInductor (loop-level IR, opt-in collective bucketing)"]
        P5["Triton GPU / cuBLAS / C++ OpenMP / torch.library ops"]
        P0 --> P1
        P1 -->|"graph break"| P2
        P1 -->|"captured subgraph"| P3
        P2 -.->|"resume frame"| P1
        P3 --> P4
        P4 --> P5
    end

    subgraph JX["JAX / OpenXLA Compilation Path"]
        direction TB
        J0["Pure Functional Python (lax.cond, lax.scan, donate_argnums)"]
        J1["Abstract Tracing (Tracer / aval, hard fail on value branch)"]
        J2["jaxpr (~285 primitives, JVP/VJP/vmap IR rewrites)"]
        J3["StableHLO + Shardy (sdy dialect SPMD propagation)"]
        J4["XLA HLO (algsimp, layout assignment, priority fusion, static buffer packing)"]
        J5["LLVM PTX / Triton / cuBLAS / Mosaic / libtpu / XLA FFI"]
        J0 --> J1
        J1 --> J2
        J2 --> J3
        J3 --> J4
        J4 --> J5
    end
```

Take that stateful, non-finite-guarded momentum update and put the PyTorch and JAX implementations side by side.

```python
# === PyTorch 2.x: Stateful clipped momentum step ===
import torch

# 1. Naive imperative version: legal Python, silent performance cliff.
@torch.compile
def pt_step_naive(w, m, g, skips, lr, beta, max_norm):
    norm = torch.linalg.vector_norm(g)
    # 2. Data-dependent Python branch forces a Dynamo graph break and a host-device
    #    sync to materialize bool(is_finite) on CPU. Subgraph 0 ends here.
    if not torch.isfinite(norm):
        skips.add_(1)                  # 3. Dynamo compiles this branch as its own resume function
        return
    # 4. Subgraph 1 starts after the break; Inductor cannot fuse across the seam.
    scale = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
    m.mul_(beta).add_(g * scale, alpha=1.0 - beta)
    w.add_(m, alpha=-lr)

# 5. Compiler-friendly PyTorch: branchless + fullgraph=True forces Dynamo to fail
#    loudly on any break, while keeping in-place mutation semantics intact.
@torch.compile(fullgraph=True)
def pt_step_compiled(w, m, g, skips, lr, beta, max_norm):
    norm = torch.linalg.vector_norm(g)
    ok = torch.isfinite(norm)
    scale = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
    m_cand = m * beta + (g * scale) * (1.0 - beta)
    w_cand = w - lr * m_cand
    # 6. AOTAutograd functionalizes these copy_() calls into pure SSA ops for
    #    Inductor, then emits in-place buffer writes in the graph epilogue.
    m.copy_(torch.where(ok, m_cand, m))
    w.copy_(torch.where(ok, w_cand, w))
    skips.add_((~ok).to(skips.dtype))
```

Now write the identical step in JAX.

```python
# === JAX: Pure functional clipped momentum step with explicit donation ===
import functools
import jax
import jax.numpy as jnp

# 1. Writing `if not jnp.isfinite(norm):` fails immediately with
#    TracerBoolConversionError because `norm` is an abstract tracer (float32[]).
# 2. Lift the branch into the IR with jax.lax.cond and donate state buffers so
#    XLA mutates w, m, and skips in place rather than allocating fresh copies.
@functools.partial(jax.jit, donate_argnums=(0, 1, 3))
def jax_step(w, m, g, skips, lr, beta, max_norm):
    norm = jnp.linalg.norm(g)
    is_finite = jnp.isfinite(norm)

    def apply_update(state):
        w_s, m_s, sk = state
        scale = jnp.minimum(1.0, max_norm / (norm + 1e-6))
        m_new = beta * m_s + (1.0 - beta) * (g * scale)
        w_new = w_s - lr * m_new
        return w_new, m_new, sk

    def skip_update(state):
        w_s, m_s, sk = state
        return w_s, m_s, sk + 1

    # 3. Both branches trace into one StableHLO module (stablehlo.case); no host
    #    sync occurs, and XLA schedules the entire step statically on device.
    return jax.lax.cond(is_finite, apply_update, skip_update, (w, m, skips))
```

Lower `jax_step` on JAX 0.12.2 (CPU, `float32[64,64]` state, `int32` skip counter) via `jax_step.lower(w, m, g, skips, 1e-3, 0.9, 1.0).as_text()`, and the contract sits right in the function signature (line breaks added to the signature):

```text
func.func public @main(
    %arg0: tensor<64x64xf32> {tf.aliasing_output = 0 : i32},
    %arg1: tensor<64x64xf32> {tf.aliasing_output = 1 : i32},
    %arg2: tensor<64x64xf32>,
    %arg3: tensor<i32> {tf.aliasing_output = 2 : i32},
    %arg4: tensor<f32>, %arg5: tensor<f32>, %arg6: tensor<f32>)
    -> (tensor<64x64xf32> {jax.result_info = "result[0]"},
        tensor<64x64xf32> {jax.result_info = "result[1]"},
        tensor<i32> {jax.result_info = "result[2]"}) {
  %0 = call @norm(%arg2) : (tensor<64x64xf32>) -> tensor<f32>
  %1 = stablehlo.is_finite %0 : (tensor<f32>) -> tensor<i1>
  %2 = stablehlo.convert %1 : (tensor<i1>) -> tensor<i32>
  %3:3 = "stablehlo.case"(%2) ({
    ...
```

Two annotations do all the work: `tf.aliasing_output` and `stablehlo.case`. After `w2, m2, sk2 = jax_step(w, m, g, skips, ...)` returns, reading the old Python reference `w` immediately throws `RuntimeError: Array has been deleted with shape=float32[64,64].` Ownership moved into the compiled executable and back out through the return tuple. PyTorch kept `w` and `m` alive in place and forced AOTAutograd to prove the writes were safe to reorder.

Every architectural difference downstream radiates from that single split.

## Control-Flow Capture: Bytecode Surgery vs. Hard Refusal

PyTorch's `TorchDynamo` hooks CPython's PEP 523 frame evaluation API (`_PyInterpreterState_SetEvalFrameFunc`) to intercept Python bytecode before execution, interpret it symbolically into FX graphs, and emit fast C guards on tensor shapes, dtypes, devices, and Python object identities.[^1][^2] JAX never reads bytecode. It calls your Python function once with abstract `Tracer` objects carrying shape and dtype metadata (`aval`), records primitives into a typed `jaxpr`, and throws Python away.[^3]

Judge capture engines by how they fail at 3 a.m.

I hate silent graph breaks, and they are PyTorch's default failure mode. Because `fullgraph=False` is the default, Dynamo accepts almost anything: tokenizers, print statements, runtime-keyed dicts, data-dependent branches. When symbolic execution stalls, Dynamo closes the current FX graph, drops back to eager CPython for the unsupported bytecode, and resumes tracing afterward in a separately compiled resume function.[^4] Nothing throws. Without `fullgraph=True` in CI or someone auditing `TORCH_LOGS="graph_breaks,recompiles"`, one innocent `if loss.item() > 100:` merged in a PR quietly bisects a fused transformer block and inserts a stream sync on every microbatch.

The second PyTorch failure mode is a **recompilation storm**. Dynamo compiles the first call with static shapes. With `automatic_dynamic_shapes` on (the default), the first shape change recompiles once with that dimension as a symbolic `SymInt` (backed by `sympy`), and `torch._dynamo.mark_dynamic` does the same up front. So an oscillating batch size or sequence length alone costs one extra compile, not a storm. Storms come from guards that automatic dynamic cannot relax, such as changing dtypes or devices, or new identities for the Python objects the graph closed over. Each miss recompiles until `torch._dynamo.config.recompile_limit` (default 8) trips. After that, Dynamo logs a single warning and stops compiling that frame. Calls that match no cached graph run eager ATen with guard-check overhead still attached, and under `fullgraph=True` the limit is a hard error instead.[^4]

JAX fails in the opposite direction: loud trace rejections, accidental unrolling, and static-argument traps.

- **Tracer leaks.** Tracing runs real Python, so nothing stops you from stashing a `DynamicJaxprTracer` in a global cache or `self.last_hidden`. When a later call touches that escaped tracer, JAX blows up with `UnexpectedTracerError`. Worse, a Python side effect like appending metrics to a list runs *once* during tracing and silently never executes again.
- **The `static_argnums` trap.** Don't slap `static_argnums` on any integer that causes a trace error. Mark a changing step counter, sequence length, or scalar schedule as static and JAX compiles a fresh XLA executable per value, growing the compilation cache and stalling training on every recompile.
- **Unrolled Python loops.** Write `for i in range(1000): x = step(x)` inside `jax.jit` and JAX dutifully unrolls 1,000 copies of `step` into one giant flat `jaxpr`, and XLA compiles every copy. In [the jaxpr post]({% post_url 2026-07-23-jax-tracing-and-jaxpr %}), a 5,000-step unrolled recurrence over a 32×32 matrix took 36.92 s to compile on CPU, against 0.02 s as a `lax.scan`. You have to rewrite it with `jax.lax.scan` so it stays a single rolled `while` region in HLO.

For dense pre-training loops that run unchanged for weeks, JAX's fail-loudly trace boundary wins. You fix capture bugs on step zero instead of discovering them in a quarterly GPU-utilization audit. For messy production serving engines and multimodal research stacks full of C extensions and irregular Python state, Dynamo's partial-capture fallback is why PyTorch dominates. You can compile most of the hot path today and leave the rest in eager Python, instead of rewriting it into functional continuation-passing style.

## Autodiff, Memory Mutation, and Aliasing

The textbook contrast ("PyTorch records a dynamic tape, JAX traces to a jaxpr and transforms that IR," which I broke down in [Three Ways to Take a Gradient]({% post_url 2026-06-24-autodiff-representations %})) is now half-obsolete. Eager PyTorch still builds a heap-allocated reverse-mode tape on every forward pass and relies on per-tensor `VersionCounter` checks to catch illegal in-place overwrites of saved activations. Compiled PyTorch does not.

Under `torch.compile`, `AOTAutograd` intercepts execution via `__torch_dispatch__`, traces forward and backward jointly, and runs decomposition, **functionalization**, and min-cut rematerialization partitioning (automatic activation checkpointing).[^1][^5]

Functionalization is where PyTorch pays the tax for its imperative surface. Real models mutate buffers everywhere (`x.add_(1)`, KV-cache slice writes, overlapping `.as_strided()` views). Compilers cannot safely reorder writes through aliased pointers. So `AOTAutograd` wraps tensors in `FunctionalTensorWrapper`, tracks per-storage mutation counters, rewrites every in-place op into a pure out-of-place SSA op, and regenerates views on read.[^5] At graph exit, it appends epilogue `copy_` ops to write mutations back into the caller's buffers.

This machinery is impressive until you cross into a custom C++ or CUDA kernel. Functionalization cannot inspect opaque C pointers; it trusts your operator schema. Forget to mark a mutated tensor argument as `Tensor(a!)` (or list it in `mutates_args`), and functionalization assumes the op is pure. Inductor then hoists reads ahead of your write or reuses the input buffer. No crash. Just silent numerical corruption. I wrote up the ABI and schema discipline required to avoid that bug in [the vLLM custom-ops post]({% post_url 2026-06-22-vllm-custom-kernels-and-abi %}); never trust a compiled custom op without passing `torch.library.opcheck`.[^6]

JAX sidesteps aliasing reconstruction completely by keeping `jaxpr` pure. Forward-mode `jvp` and reverse-mode `vjp` (linearization plus linear transpose) are pure IR rewrites over A-normal form. Higher-order derivatives (`grad(grad(f))`), Hessian-vector products, and per-example gradients (`vmap(grad(f))`) compose cleanly by construction. PyTorch's `torch.func` exposes the same transforms, and they work well on pure functions, yet they remain a functional subsystem layered on top of an imperative runtime.

Pure immutability carries a steep HBM bill, though. Take a 70B-parameter LLM trained with BF16 weights (2 bytes/param), FP32 master weights (4 bytes/param), and FP32 AdamW first and second moments (8 bytes/param). Persistent state totals $$14$$ bytes per parameter:

$$M_{\text{state}} = 70 \times 10^9 \times 14\ \text{bytes} \approx 912.7\ \text{GiB}$$

Sharded 64-way across eight 8-GPU nodes, each rank holds $$14.26\ \text{GiB}$$ of persistent state. In an imperative PyTorch optimizer step, `param.add_()` overwrites buffers in place, holding steady at $$14.26\ \text{GiB/rank}$$. In a naive pure-functional JAX update returning `(new_params, new_opt_state)`, old and new state buffers stay live simultaneously across the step, doubling peak persistent state to $$2 \times M_{\text{state}} \approx 1{,}825.4\ \text{GiB}$$ ($$28.52\ \text{GiB/rank}$$). That extra $$14.26\ \text{GiB}$$ comes straight out of your activation budget, and on tighter sharding factors it OOMs immediately.

JAX pays that bill down with **buffer donation** (`donate_argnums` / `donate_argnames`). On a single device, JAX pairs each donated input with a matching output and emits `tf.aliasing_output` in StableHLO, which XLA compiles into `input_output_alias` in HLO. On a multi-device mesh with unspecified `out_shardings`, JAX instead marks donated inputs `jax.buffer_donor = true` and leaves the pairing to XLA after sharding propagation.[^7] Either way, XLA recycles the donated device buffer in place, and JAX deletes the old Python handle so use-after-donate throws loudly. Modern JAX also adds typed mutable references via `jax.ref` and `jax.new_ref`, letting you write `ref[...] += delta` inside `jax.jit` with optional memory-space metadata. Autodiff works through functions that use refs internally, with documented restrictions, and `jax.ref.freeze(ref)` hands back an immutable array.[^8]

Both stacks converge on the same hardware reality from opposite ends. PyTorch starts mutable, strips mutation out via functionalization for the middle end, and stitches writes back at the epilogue. JAX starts immutable, transforms pure IR, and opts into controlled in-place aliasing at the boundary via `donate_argnums` and `jax.ref`.

## Compiler IR, Fusion, and Code Generation

Neither compiler wants to lower two thousand neural-network ops.

PyTorch's ATen exposes over 2,000 operators. The PyTorch 2.0 release described **PrimTorch** as canonicalizing them into a closed set of ~250 low-level primitives, next to a ~750-op canonical ATen set.[^9] `TorchInductor` does not wait for that closed set. AOTAutograd first applies a table of decompositions, and Inductor lowers the remaining ATen ops directly. At the time of the ASPLOS paper, Inductor used 191 decompositions (387 counting overloads) and had lowerings for 433 operators.[^1] The target is a loop-level IR over symbolic N-dimensional index expressions, not a coarse tensor-op graph. On GPU, Inductor emits **OpenAI Triton** kernels for pointwise chains and reductions. By default, GEMMs and convolutions go to cuBLAS and cuDNN through ATen. Under `mode="max-autotune"`, Inductor also benchmarks Triton GEMM templates against those library calls and keeps the fastest.[^9] On CPU, it emits C++ with OpenMP. Across the ASPLOS 2024 suite of 180+ real models on an NVIDIA A100, `torch.compile` posted a geometric mean speedup of $$2.27\times$$ for inference and $$1.41\times$$ for training over eager PyTorch.[^1]

JAX lowers its `jaxpr` primitives (285 by the count in [the jaxpr post]({% post_url 2026-07-23-jax-tracing-and-jaxpr %})) into **StableHLO**, a versioned MLIR dialect of about 100 standardized tensor operations (the spec lists 108). Serialized StableHLO carries 5 years of backward and 2 years of forward compatibility.[^10] XLA converts StableHLO into its internal C++ **HLO** (~150 opcodes) and runs a whole-program pipeline before the first execution: algebraic simplification, global layout assignment, cost-model-driven fusion (`priority_fusion` on GPU, over HLO's `kLoop`, `kInput`, `kOutput`, and `kCustom` fusion kinds), static `buffer_assignment`, instruction scheduling, and target lowering to LLVM PTX/Triton/cuBLAS on GPU or the closed `libtpu` backend on TPU.[^10] The [XLA critique]({% post_url 2026-07-23-xla-review-and-critique %}) walks through each of these passes with HLO dumps and source links.

Three practical differences decide which backend wins a given workload:

1. **Global layout assignment vs. stride preservation.** PyTorch tensors carry explicit strides everywhere, and Inductor mostly preserves them. XLA treats physical layout (`{1,0}` row-major, `{0,1}` column-major, or TPU 8x128 hardware tiling) as a global constraint problem solved by `layout_assignment`. On TPUs that pass is essential. On GPUs it can ambush you by inserting silent transposing copies when a library routine (such as a column-major LAPACK call) forces a layout flip, as shown in the [XLA critique]({% post_url 2026-07-23-xla-review-and-critique %}).
2. **Whole-program static buffer packing vs. caching allocator.** XLA sees the full static training step, so `buffer_assignment` packs every intermediate into deterministic static offsets with zero runtime allocator fragmentation inside the step. Inductor plans buffer reuse inside each captured graph, too, yet still sits over PyTorch's dynamic `CUDACachingAllocator` across graph breaks and Python lifetimes. At 95% HBM utilization, XLA's whole-program static memory plan is more predictable.
3. **Regional compilation and compile times.** Wrap one `TransformerBlock` in `torch.compile` and call it 80 times across a Llama model: Inductor compiles the block once and reuses it. Classic whole-program XLA compiles the whole unrolled step unless you wrap identical layers inside `jax.lax.scan` (stacking layer weights along a leading axis so XLA compiles one loop body). And if Inductor hits an unsupported lowering, PyTorch falls back to eager ATen for that op. XLA fails compilation outright.

On Google TPUs, XLA is the compiler path, with Pallas kernels compiled by Mosaic inside `libtpu`, and JAX owns that hardware. On NVIDIA GPUs, I haven't found a public head-to-head benchmark of TorchInductor and XLA:GPU on current LLM workloads, so this is judgment rather than measurement. TorchInductor plus cuBLAS and Triton is the stronger default when dynamic shapes, `FlexAttention`, or fast iteration matter. XLA:GPU's whole-program scheduling and static buffer packing pay off on long, static, communication-heavy training steps.

## Distributed Sharding and Collectives

Distributed parallelism is where the two stacks are converging fastest, from opposite starting points.

JAX started with compiler-driven SPMD. You lay out devices as a named `Mesh`, annotate inputs and weights with `PartitionSpec` and `NamedSharding`, and let the compiler propagate shardings and insert collectives (`all-reduce`, `all-gather`, `reduce-scatter`, `all-to-all`) automatically. Historically that pass was **GSPMD** inside XLA HLO.[^11] Today, **Shardy** (`openxla/shardy`), an MLIR-based partitioner built jointly by Google's GSPMD and PartIR teams, has replaced GSPMD as JAX's default.[^12] Shardy lowers meshes and shardings directly to the MLIR `sdy` dialect (`sdy.mesh`, `sdy.sharding`), preserving readable axis names and enforcing cleaner, stricter propagation rules than GSPMD's opaque HLO sharding strings.

Modern JAX pairs Shardy with mesh axis types (`Auto`, `Explicit`, `Manual`) and `jax.shard_map`, which lowers to `sdy.manual_computation`.[^12] As I traced in [How JAX Shards a Computation]({% post_url 2026-07-24-how-jax-shards-a-computation %}), `jax.make_mesh` now defaults to `Explicit` axes, putting sharding directly into the traced array type (`jax.typeof(x)`). When automatic propagation picks a bad reshard on a tricky MoE dispatch or ring-attention block, you drop into `shard_map`, write per-shard collectives by hand, and let Shardy propagate everywhere else.

PyTorch climbed from the opposite floor. For years, distributed PyTorch lived purely in imperative Python wrappers: DDP hooks, FSDP1 flat-parameter views, DeepSpeed ZeRO, and Megatron-LM's manual tensor-parallel collectives. The compiler saw nothing. NCCL collectives acted as opaque scheduling barriers inside FX graphs, and compute-communication overlap depended on fragile manual CUDA stream juggling.

PyTorch 2.x rebuilt that layer around `DeviceMesh` and **`DTensor`** (wrapping local tensors with global shape, mesh, and placements like `Shard(dim)` and `Replicate()`), with **FSDP2** (`fully_shard`) replacing FSDP1's monolithic flat parameters with per-parameter `DTensor`s. **TorchTitan** turned that composable stack (FSDP2, TP, PP, CP, Float8, and `SymmetricMemory`) into a production reference for Llama 3.1 from 8B to 405B parameters, delivering a 65.08% speedup at 128-GPU 1D scale, an extra 12.59% with 2D parallelism at 256 GPUs, and 30% more with 3D parallelism at 512 GPUs.[^13]

The real compiler breakthrough on PyTorch's side is **SimpleFSDP**.[^14] Instead of firing `all_gather` and `reduce_scatter` from eager Python hooks that split Dynamo graphs, SimpleFSDP expresses collectives as `DTensor` redistributions traced directly into `torch.compile`. With Inductor's collective bucketing and reordering passes switched on, TorchInductor groups collectives and reorders IR nodes to overlap communication with compute. Those passes are opt-in in Inductor's config, as the [torch.compile post]({% post_url 2026-07-22-how-torch-compile-works %}) noted.[^9] Across Llama 3 models in TorchTitan, SimpleFSDP cut peak memory by up to **28.54%** and raised throughput by up to **68.67%** over eager FSDP2. The 68.67% came from Llama 3.1 405B with 2D parallelism, where peak memory fell 16.26%.[^14]

The structural contrast still holds:

- **JAX starts global and drops local.** Declare data placement on a `Mesh`; Shardy propagates globally and XLA schedules overlap across the entire HLO step. Drop into `shard_map` only when you want to override the compiler.
- **PyTorch starts explicit and climbs global.** Declare per-module parallelism plans via `DTensor` and FSDP2/SimpleFSDP; `torch.compile` traces those explicit collectives and, with the overlap passes enabled, Inductor buckets and reorders them inside compiled regions.

For uniform dense and MoE pre-training across large homogeneous clusters, JAX plus Shardy still separates model math from parallelism cleanly: switching 2D sharding to 3D mostly means changing the mesh and the `PartitionSpec` annotations, not the layer definitions. PyTorch's `DTensor` plus SimpleFSDP brings compiler-scheduled overlap to PyTorch while keeping single-rank eager debugging intact, which matters when your topology involves asymmetric pipeline stages, disaggregated serving, or custom NVSHMEM kernels that fight strict SPMD.

## Escape Hatches and Custom Kernels

Every graph compiler eventually hits a wall: block-sparse FlashAttention, fused FP8 MoE routing, paged KV-cache decoding, warp-specialized TMA pipelines. What matters is how cleanly you drop below the compiler without breaking autodiff, sharding, or surrounding fusion.

PyTorch provides three rungs:

1. **`torch.library.custom_op`.** Wrap C++, CUDA, or CUTLASS kernels with explicit `mutates_args`, attach a metadata-only fake kernel via `@op.register_fake` so Dynamo traces with `FakeTensor`, bind backward logic with `register_autograd`, and validate every contract via `torch.library.opcheck`.[^6] The op compiles inside `fullgraph=True` with zero graph breaks, though Inductor still treats it as a fusion barrier.
2. **Triton and `FlexAttention`.** Hand-written `@triton.jit` kernels interoperate directly with PyTorch tensors, and `FlexAttention` folds plain Python `score_mod` or `mask_mod` functions straight into a compiled FlashAttention Triton template.
3. **Helion (`pytorch/helion`).** Meta's Python-embedded tile DSL ("PyTorch with tiles", built around `hl.tile` loops) sits one level above Triton to eliminate manual pointer arithmetic and block-size boilerplate.[^15] Helion targets Triton by default. Its README lists CuTe DSL (Blackwell-focused) and Pallas (TPU) backends as beta, TileIR as stable, and Gluon and Metal as experimental. It ships a built-in autotuner over block sizes, warp counts, and pipeline stages.[^15]

JAX provides two tightly engineered rungs:

1. **Pallas (`jax.pallas`, still importable as `jax.experimental.pallas`).** Inside Pallas, JAX drops purity on purpose and hands you imperative, memory-space-typed references (`Ref<memory_space>`) with a `GridMapping` and `BlockSpec`.[^16] On TPU, Pallas lowers to **Mosaic TPU** (the `tpu` MLIR dialect, compiled by `libtpu`). On Hopper and Blackwell GPUs, it lowers to either **Triton** or **Mosaic GPU**, exposing explicit `GMEM`, `SMEM`, and `TMEM` spaces, async TMA copies, TensorCore MMA, and warp specialization.[^16] As dumped in [Pallas, Mosaic, and Triton]({% post_url 2026-07-24-pallas-mosaic-triton %}), the lowered module leaves Pallas as serialized MLIR bytecode embedded in a `stablehlo.custom_call`, guaranteeing total kernel control while acting as a hard XLA fusion barrier.
2. **XLA FFI (`jax.ffi`).** For precompiled C++, CUDA, or vendor assembly kernels, `jax.ffi.ffi_call` paired with XLA's header-only C++ API (`xla/ffi/api/ffi.h`) replaces older fragile custom-call plumbing.[^17] It gives you typed buffers, static compile-time attributes, explicit `input_layouts`/`output_layouts`, and `input_output_aliases` for in-place updates; you still provide `jax.custom_vjp` or `jax.custom_jvp` for gradients.[^17]

At the FFI boundary, both contracts have converged. Both demand abstract output metadata without executing the kernel (`register_fake` vs. `ShapeDtypeStruct`), explicit in-place aliasing (`mutates_args` vs. `input_output_aliases`), and manual backward hooks (`register_autograd` vs. `custom_vjp`). The difference is ecosystem gravity: `torch.library` plugs straight into the vast CUTLASS, FlashInfer, vLLM, and SGLang kernel ecosystem, while Pallas Mosaic gives JAX direct low-level programmability on TPUs and an MLIR-native route to Hopper and Blackwell warp specialization without leaving Python.

### Architectural Comparison Matrix

| Systems Dimension | PyTorch 2.x (`torch.compile` + DTensor) | JAX (Shardy + XLA + Pallas) |
| :--- | :--- | :--- |
| **Front-End Contract** | Imperative Python; arbitrary mutation and control flow allowed by default | Pure functional Python; side effects forbidden outside `jax.ref` / callbacks |
| **Graph Capture Mechanism** | CPython PEP 523 bytecode interpreter (`TorchDynamo`) + C guards | Abstract interpretation (`Tracer` / `aval`) with zero bytecode inspection |
| **Data-Dependent Branching** | Graph break + eager fallback (silent perf cliff unless `fullgraph=True`) | Immediate trace-time `TracerBoolConversionError`; requires `lax.cond` / `where` |
| **Dynamic Shapes** | Symbolic `SymInt` (`sympy`) + `mark_dynamic`; guard-miss recompile risk | Static shapes per executable; padded buckets or bounded StableHLO |
| **Autodiff Representation** | Dynamic eager tape; `AOTAutograd` joint fwd+bwd trace + min-cut partitioner | Trace to `jaxpr`, then JVP/VJP transforms on that IR; arbitrary higher-order composition |
| **In-Place Memory Reuse** | Native in-place ops functionalized by `AOTAutograd`, written back in epilogue | Explicit `donate_argnums` (`tf.aliasing_output` or `jax.buffer_donor`) or typed `jax.ref` |
| **Middle-End / Compiler IR** | FX Graph -> AOTAutograd decompositions (ATen) -> Inductor loop-level IR | `jaxpr` (~285 ops) -> StableHLO (~100 ops) -> XLA HLO (~150 ops) |
| **Codegen & Fusion** | Triton (GPU), C++/OpenMP (CPU), cuBLAS/cuDNN; opt-in autotuning (`max-autotune`) | XLA `priority_fusion` + global `layout_assignment` -> LLVM PTX/Triton/libtpu |
| **Memory Allocation** | Intra-graph Inductor planning over dynamic `CUDACachingAllocator` | Whole-program static `buffer_assignment` with deterministic offset packing |
| **Distributed Parallelism** | Explicit `DeviceMesh` + `DTensor` + FSDP2 / compiler-native `SimpleFSDP` | Declarative `Mesh` + `PartitionSpec` -> Shardy (`sdy`) SPMD + `shard_map` |
| **Custom Kernel Escape Hatch** | `torch.library.custom_op` (`register_fake`), Triton, `FlexAttention`, Helion | Pallas (Triton, Mosaic GPU/TPU) and `jax.ffi` (XLA FFI) |
| **AOT / Non-Python Export** | `torch.export` + `AOTInductor` (`.pt2` bundle, links LibTorch C++ by default) | `jax.export` (versioned StableHLO bytecode, runs on XLA/PJRT C++ runtime) |
| **Primary Hardware Sweet Spot** | NVIDIA GPUs (CUDA), growing AMD ROCm support, heterogeneous serving | Google TPUs (unmatched), large homogeneous GPU clusters for pre-training |

## The Shared Blind Spots, and Who Is Attacking Them

Both PyTorch and JAX are modern compilers bolted onto a 1991 dynamically typed host language designed to drive discrete accelerators over PCIe. Four ceilings follow directly from that heritage.

### 1. Python's Host-Dispatch Tax and the Deployment Chasm

Take a single batch-1 decode step of a 32-layer Transformer running $$25$$ small unfused ops per layer ($$N = 800$$ ops total). Assume $$t_{\text{disp}} \approx 10\ \mu\text{s}$$ of Python eager dispatch per op and $$t_{\text{kern}} \approx 3\ \mu\text{s}$$ per small decode kernel. Both are illustrative round numbers for this model, not measurements:

$$T_{\text{host}} = N \cdot t_{\text{disp}} = 800 \times 10\ \mu\text{s} = 8.00\ \text{ms}, \qquad T_{\text{gpu}} = N \cdot t_{\text{kern}} = 800 \times 3\ \mu\text{s} = 2.40\ \text{ms}$$

The step takes $$3.33\times$$ as long as the GPU's own compute, so the GPU sits idle for 5.60 ms of every 8.00 ms step, before counting HBM traffic between unfused kernels. Graph capture (`torch.compile` + CUDA Graphs, or `jax.jit`) hides dispatch inside one static step. The instant an inference loop needs dynamic token routing, grammar-constrained sampling, speculative tree verification, or local tool calls between steps, control drops back to Python and the host tax returns.

Shipping without Python is still heavy on both sides. PyTorch's `torch.export` plus **AOTInductor** emits `.pt2` packages loaded in C++ via `AOTIModelPackageLoader`, removing the Python interpreter at inference time. By default the compiled model still links LibTorch (Inductor's config also has a `link_libtorch=False` standalone mode), and export trips whenever dynamic control flow resists it.[^18] JAX's **`jax.export`** serializes versioned StableHLO modules with shape polymorphism, a solid interchange contract that still requires embedding an XLA/PJRT C++ runtime to execute.[^19] Neither gives you one binary uniting your scheduler, KV-cache allocator, and GPU kernels.

### 2. Dynamic Shapes vs. Static Compiler Physics

Peak silicon throughput wants static shapes: fixed TensorCore/MXU tiles, static offset-packed buffers, and CUDA Graphs with frozen pointer tables. Production workloads (continuous batching, paged KV caches, sparse MoE routing, variable-length video) are ragged and dynamic. PyTorch softens the front end with `SymInt` symbolic shapes and eager fallback, yet serving engines like vLLM still bucket batch sizes into pre-captured CUDA Graphs. JAX faces a steeper cliff: XLA prefers static shapes, so JAX workloads routinely pad sequences and MoE expert capacities to fixed bucket sizes, burning FLOPs and HBM bandwidth on masked tokens to dodge recompiles.

### 3. Untyped Placement and Memory Hierarchies

I laid out this gap in [Types Without Places, Places Without Types]({% post_url 2026-11-04-types-without-places %}). Neither framework puts physical memory spaces or device identity into a host-verified static type system. A PyTorch `torch.Tensor` never tells a static checker whether it lives on `cuda:0`, `cuda:1`, or host DRAM; an accidental `.cpu()` inside a hot loop runs cleanly and destroys throughput. JAX moves closer by encoding logical sharding in `Explicit` mesh types and `Ref<SMEM>` vs. `Ref<GMEM>` inside Pallas, yet those checks only fire inside Python tracing passes rather than across one unified host-device language.

### 4. The Multi-Vendor Portability Illusion

Both stacks advertise pluggable hardware backends (`PrivateUse1` and Inductor backends in PyTorch; PJRT plugins and StableHLO in JAX). Yet CUDA's 32-lane warps, async tensor memory accelerators, FP8/FP4 block-scaling layouts, and vendor BLAS fallbacks leak right through the abstraction. Porting a frontier model from NVIDIA Hopper/Blackwell to AMD Instinct, Apple Silicon, or a custom NPU almost never hits roofline by flipping a device flag.

### How Four Real Challengers Attack Those Seams

**Modular (Mojo and MAX)** attacks the two-language split directly. Mojo compiles a Python-syntax systems language straight to MLIR with ownership, value semantics, and compile-time metaprogramming, paired with MAX as an MLIR graph compiler and serving engine (covered in [the companion Mojo post]({% post_url 2026-12-28-mojo-mlir-native-python-superset-value-semantics %})).[^20] One language writes graph orchestration and hardware-portable GPU kernels across NVIDIA, AMD, and Apple silicon without CUDA or C++, and `max.experimental.torch` lets teams inject Mojo custom ops straight into PyTorch without a full rewrite.[^20] The trade-off is ecosystem size: pre-training infrastructure still lives on PyTorch and JAX.

**Apple MLX (`ml-explore/mlx`)** discards the discrete-GPU PCIe-copy model for Apple Silicon's Unified Memory Architecture.[^21] CPU and GPU share one physical memory pool with zero host-to-device copies. More cleverly, MLX combines unified memory with **lazy evaluation and dynamic graphs**: ops build a lightweight runtime DAG materialized on `mx.eval`, so changing input shapes in eager code costs no compile step. `mx.compile` fuses kernels on top of that and recompiles when an input shape changes, unless you pass `shapeless=True` and keep shape-dependent logic out of the function. MLX ships native Python, C++, C, and Swift APIs.[^21] Its ceiling is scope. `mx.distributed` spans multiple machines and a CUDA backend runs on Linux, yet on Apple hardware MLX still targets only the CPU and the Metal GPU. As I argued in [Apple Has the Silicon for AI Agents]({% post_url 2026-11-08-apple-has-the-silicon-not-the-language %}), it stops at Metal instead of unifying CPU, GPU, and the Apple Neural Engine in one typed language.

**IREE (`iree-org/iree`)** attacks the deployment chasm and cross-vendor portability through pure MLIR AOT compilation.[^22] Hosted under the LF AI & Data Foundation, `iree-compile` lowers StableHLO or Torch-MLIR through `Flow` (fusion/dispatches), `Stream` (async scheduling/lifetimes), and `HAL` (Hardware Abstraction Layer) into a compact `.vmfb` FlatBuffer executed by a tiny bytecode VM (`iree-vm`).[^22] One pipeline targets AMD ROCm/HIP (HSACO binaries), Vulkan GPUs, and multithreaded CPUs. It is an AOT deployment engine rather than an interactive training framework, complementing PyTorch and JAX rather than displacing their research loops.

**AMD ROCm, Composable Kernel, and AITER** attack CUDA lock-in from below instead of replacing the frontend. Early ROCm relied on mechanical CUDA-to-HIP translation, which left performance behind whenever kernels assumed 32-lane warps instead of AMD CDNA 3's 64-lane wavefronts (such as the Instinct MI300X with 304 compute units and 192 GB of HBM3). Today's stack pairs first-class **Triton** lowering inside TorchInductor and XLA with **Composable Kernel (`ROCm/composable_kernel`, `ck_tile`)** HIP C++ templates and **AITER (`ROCm/aiter`)**, a unified operator engine dispatching hot LLM kernels (fused MoE, Multi-head Latent Attention, block-scaled FP8 GEMMs) across Triton, CK, HIP, and hand-tuned CDNA assembly inside vLLM and SGLang.[^23] That design proves the hard truth of hardware portability: even with Triton, hitting peak roofline on alternative silicon still demands a deep vendor-tuned operator library underneath.

## Where to Place Your Bet

PyTorch versus JAX is no longer "eager research" versus "compiled production." Both compile. Both shard declaratively. Both expose tile-level kernel DSLs and C++/CUDA FFIs.

Pick based on where you want compiler complexity to live and which silicon pays your bills:

- **Choose PyTorch 2.x** when your fleet is NVIDIA or AMD GPUs, your workloads mix irregular Python control flow with dense math (agentic loops, multimodal pipelines, vLLM/SGLang serving), or you rely on the CUTLASS/FlashInfer/Hugging Face ecosystem. Gate CI with `torch.compile(fullgraph=True)` and `TORCH_LOGS="graph_breaks,recompiles"`, move new distributed jobs to FSDP2/`DTensor` (tracking `SimpleFSDP` in TorchTitan), and run `torch.library.opcheck` on every custom kernel.
- **Choose JAX** when you run on Google TPUs, when your workload is shape-regular pre-training or RL where whole-program static buffer packing and Shardy's global SPMD propagation delete thousands of lines of distributed boilerplate, or when composable transforms (`grad`, `vmap`, `scan`) sit at the center of your math. Audit `donate_argnums` on every stateful step, default to `jax.make_mesh` with `Explicit` axes so sharding errors fail at trace time, and drop into Pallas Mosaic or `jax.ffi` only after an HLO dump proves XLA left roofline on the table.

Shardy, `jax.ref`, `SimpleFSDP`, and Helion are erasing the old gap *between* PyTorch and JAX. The real systems fight over the next few years sits *above* both of them: killing Python's dispatch tax, compiling ragged dynamic shapes without padding waste, and moving memory spaces and device topology out of compiler passes and into the language itself.

## References

[^1]: **PyTorch 2 (ASPLOS 2024):** Ansel, J., et al. "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation." ACM ASPLOS 2024. ([Link](https://doi.org/10.1145/3620665.3640366))

[^2]: **PEP 523:** "Adding a frame evaluation API to CPython." The CPython extension point intercepted by TorchDynamo for bytecode capture. ([Link](https://peps.python.org/pep-0523/))

[^3]: **Compiling Machine Learning Programs via High-Level Tracing:** Frostig, R., Johnson, M., and Leary, C. SysML 2018. Foundational paper describing JAX's abstract tracing and `jaxpr` transformation model. ([Link](https://www.sysml.cc/doc/2018/146.pdf))

[^4]: **TorchDynamo graph breaks and recompiles (PyTorch v2.16.0):** On a data-dependent branch, `jump_graph_break` compiles the graph so far and emits a resume function for each side of the branch. Dynamo's config sets `recompile_limit = 8` and turns `automatic_dynamic_shapes` on by default. `convert_frame.py` logs a warning when the limit is hit, and raises `FailOnRecompileLimitHit` under `fullgraph=True`. ([symbolic_convert.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_dynamo/symbolic_convert.py#L831-L895), [recompile_limit](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_dynamo/config.py#L115-L121), [automatic_dynamic_shapes](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_dynamo/config.py#L185-L189), [convert_frame.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_dynamo/convert_frame.py#L2095-L2145))

[^5]: **Functionalization in PyTorch:** Hirsh, B. "Functionalization in PyTorch: Everything You Wanted To Know." PyTorch dev-discuss, January 2023. Walkthrough of alias tracking, view regeneration after mutation, and in-place mutation removal in AOTAutograd. The wrapper class and its per-storage "generation" counters are in `aten/src/ATen/FunctionalTensorWrapper.h` and `FunctionalStorageImpl.h` (PyTorch v2.16.0). ([Post](https://dev-discuss.pytorch.org/t/functionalization-in-pytorch-everything-you-wanted-to-know/965), [FunctionalTensorWrapper.h](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/FunctionalTensorWrapper.h#L137-L140), [FunctionalStorageImpl.h](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/FunctionalStorageImpl.h#L261-L264))

[^6]: **PyTorch Custom Operators (`torch.library`):** Official PyTorch documentation covering `torch.library.custom_op`, `register_fake`, `register_autograd`, and `opcheck`. ([Link](https://pytorch.org/docs/stable/library.html))

[^7]: **JAX Buffer Donation:** Official JAX documentation on `donate_argnums`, `donate_argnames`, and use-after-donate errors. The lowering choice between `tf.aliasing_output` and `jax.buffer_donor` is in `jax/_src/interpreters/mlir.py` (JAX v0.12.2). ([Docs](https://docs.jax.dev/en/latest/201/jit.html#jax-201-buffer-donation), [mlir.py donation logic](https://github.com/jax-ml/jax/blob/jax-v0.12.2/jax/_src/interpreters/mlir.py#L1409-L1432), [argument attributes](https://github.com/jax-ml/jax/blob/jax-v0.12.2/jax/_src/interpreters/mlir.py#L1937-L1954))

[^8]: **JAX Mutable Arrays (`jax.ref`):** Official JAX API reference for `jax.ref`, `jax.new_ref`, `Ref`, and `freeze`, and the `Ref` guide covering autodiff and its restrictions. ([API](https://docs.jax.dev/en/latest/jax.ref.html), [Ref guide](https://docs.jax.dev/en/latest/array_refs.html))

[^9]: **PrimTorch and TorchInductor:** The PyTorch 2.0 overview gives the ~2,000-operator ATen surface, the ~250-op Prims and ~750-op canonical ATen sets, and Inductor's loop-level IR with Triton codegen on GPU and C++/OpenMP on CPU. The `torch.compile` docstring and Inductor's config (PyTorch v2.16.0) define `mode="max-autotune"`, its off-by-default `max_autotune` flags, the ATen, Triton, and C++ GEMM backends it benchmarks, and the opt-in compute-communication reordering and collective bucketing flags. ([PyTorch 2.0 overview](https://pytorch.org/get-started/pytorch-2.0/), [torch.compile modes](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/__init__.py#L3182-L3198), [max_autotune](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_inductor/config.py#L591-L609), [GEMM backends](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_inductor/config.py#L747-L749), [comm overlap flags](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_inductor/config.py#L467-L514))

[^10]: **OpenXLA Architecture and StableHLO:** OpenXLA's overview of the XLA compilation pipeline, the StableHLO specification (108 ops), and StableHLO's compatibility guarantees (5 years backward, 2 years forward). ([XLA architecture](https://openxla.org/xla/architecture), [StableHLO spec](https://openxla.org/stablehlo/spec), [StableHLO compatibility](https://openxla.org/stablehlo/compatibility))

[^11]: **GSPMD:** Xu, Y., et al. "GSPMD: General and Scalable Parallelization for ML Computation Graphs." arXiv:2105.04663. ([Link](https://arxiv.org/abs/2105.04663))

[^12]: **OpenXLA Shardy:** MLIR-based tensor partitioning system (`sdy` dialect, axis-based propagation, and `sdy.manual_computation`) replacing GSPMD as JAX's default partitioner. ([Link](https://github.com/openxla/shardy))

[^13]: **TorchTitan:** Liang, W., Liu, T., Wright, L., et al. "TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training." arXiv:2410.06511. ([Link](https://arxiv.org/abs/2410.06511))

[^14]: **SimpleFSDP:** Zhang, R., et al. "SimpleFSDP: Simpler Fully Sharded Data Parallel with torch.compile." arXiv:2411.00284. Compiler-native FSDP via `DTensor` redistributions and TorchInductor IR collective bucketing and reordering. Reports up to 28.54% lower peak memory and 68.67% higher throughput than eager FSDP2 across Llama 3 models, with 68.67% throughput and 16.26% memory gains on Llama 3.1 405B 2D training. ([Link](https://arxiv.org/abs/2411.00284))

[^15]: **PyTorch Helion:** Open-source Python-embedded tile kernel DSL (`hl.tile`) with a built-in autotuner. The README's backend table marks Triton as the default, CuTe DSL and Pallas as beta, TileIR as stable, and Gluon and Metal as experimental. ([Link](https://github.com/pytorch/helion))

[^16]: **JAX Pallas and Mosaic:** Official JAX Pallas documentation covering `Ref` memory spaces, `BlockSpec`, Triton GPU, Mosaic GPU (Hopper/Blackwell), and Mosaic TPU backends. The JAX 0.12.1 changelog makes `jax.pallas` the public import path, keeps `jax.experimental.pallas` imports valid, and leaves the `triton` and `ops` modules under `jax.experimental.pallas`. ([Docs](https://docs.jax.dev/en/latest/pallas/index.html), [Changelog](https://github.com/jax-ml/jax/blob/jax-v0.12.2/CHANGELOG.md?plain=1#L127-L135))

[^17]: **JAX Foreign Function Interface (`jax.ffi`):** Official documentation for calling C++ and CUDA libraries from JAX via XLA FFI (`jax.ffi.ffi_call` and `xla/ffi/api/ffi.h`). ([Link](https://docs.jax.dev/en/latest/ffi.html))

[^18]: **AOTInductor:** Official PyTorch documentation for ahead-of-time compilation of `torch.export` models into `.pt2` packages loaded from C++ with `AOTIModelPackageLoader`. The `link_libtorch` option (default `True`) is in Inductor's config (PyTorch v2.16.0). ([Docs](https://pytorch.org/docs/stable/torch.compiler_aot_inductor.html), [link_libtorch](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_inductor/config.py#L3012-L3013))

[^19]: **JAX Export (`jax.export`):** Official JAX guide to staging out and serializing computations into versioned StableHLO modules with shape polymorphism. ([Link](https://docs.jax.dev/en/latest/export/index.html))

[^20]: **Modular Mojo and MAX:** Official Modular documentation for the Mojo systems programming language, MAX Graph compiler, and PyTorch custom-op integration. ([Link](https://docs.modular.com/))

[^21]: **Apple MLX:** Hannun, A., Digani, J., Katharopoulos, A., and Collobert, R. "MLX: Efficient and Flexible Machine Learning on Apple Silicon." Unified-memory array framework with lazy dynamic graphs, Python, C++, C, and Swift APIs, and a CUDA backend on Linux. Its compilation guide documents recompilation on shape changes and `shapeless=True`, and its distributed guide covers MPI, ring, JACCL, and NCCL backends across machines. ([GitHub](https://github.com/ml-explore/mlx), [Compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html), [Distributed](https://ml-explore.github.io/mlx/build/html/usage/distributed.html))

[^22]: **IREE (Intermediate Representation Execution Environment):** Open-source MLIR-based AOT compiler and HAL runtime (`Flow`, `Stream`, `HAL`, `iree-vm`) targeting CPUs, Vulkan, and AMD ROCm. ([Link](https://github.com/iree-org/iree))

[^23]: **AMD AITER and Composable Kernel:** AMD's open-source AI Tensor Engine for ROCm (`ROCm/aiter`) orchestrating Triton, Composable Kernel (`ROCm/composable_kernel`), HIP, and hand-tuned CDNA assembly kernels for Instinct GPUs. MI300X figures (304 compute units, 192 GB of HBM3) are from AMD's data sheet. ([AITER](https://github.com/ROCm/aiter), [MI300X data sheet](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon, Claude Opus 5.5). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
