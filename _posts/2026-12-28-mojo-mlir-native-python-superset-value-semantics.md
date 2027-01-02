---
title: 'Mojo: What "MLIR-Native Python Superset with Value Semantics" Really Means'
date: 2026-12-28 08:00:00 -0800
categories: [Systems, Compilers]
tags: [mojo, mlir, compilers, gpu, value-semantics, python, systems]
mermaid: true
math: true
---

{% include katex.html %}

Compress the pitch Modular made for Mojo in 2023 into one line and you get this post's title: an MLIR-native Python superset with value semantics. For three years, compiler engineers had to evaluate that pitch from outside a closed compiler. We watched fast kernels come out the bottom while debating whether any single language could survive the tension between those three promises.

That black box opened in August 2026. Mojo 1.0 shipped on August 11, 2026 alongside Modular 26.5. Most core language features are now stable, and the standard library has started marking a deliberately small set of APIs as stable.[^1] One week later, on August 18 at ModCon, Modular open-sourced the compiler and toolchain under Apache 2.0 with LLVM exceptions in `modular/modular`.[^2] [^3] You can now open `Mojo/lib/` and read the dialects, the elaborator, and the compile-time bytecode interpreter yourself. Every snippet below targets the current release, Mojo 1.3.0 with MAX 26.8 (December 17, 2026).

Reading the actual compiler splits the original slogan into three different verdicts:

1. **"MLIR-native"** is more radical than most engineers assumed. Mojo did not bolt an MLIR backend onto a C++ AST. Its canonical parametric IR, its compile-time interpreter, and even the definition of `SIMD` in `Mojo/stdlib/` (and therefore `Int`, now an alias for `Scalar[DType.int]`) are built directly out of MLIR operations, types, and attributes.
2. **"Value semantics"** grew into a genuinely distinct lifecycle model: static `struct`s with no `class` hierarchy, symbolic `Origin` tracking, linear types (`not Deinitable`), and As-Soon-As-Possible (ASAP) destruction that breaks C++ and Rust lexical-scope RAII habits on purpose.
3. **"Python superset"** lost its collision with CPython's `PyObject*` ABI, dynamic monkey-patching, and reference counting. Modular's roadmap now says Mojo may or may not become a full superset and parks dynamic classes in a not-started Phase 3. Modular also retired `fn` in favor of unified `def`, replaced `alias` with `comptime`, and moved CPython compatibility to explicit interop boundaries.

And once you put Mojo's GPU stack next to PyTorch (`torch.compile` plus Triton), JAX/XLA (Pallas and Mosaic), and CUDA, you hit the deeper question from [Types Without Places, Places Without Types]({% post_url 2026-11-04-types-without-places %}): does Mojo's `AddressSpace`-typed pointer solve heterogeneous placement, or does it stop at the same multi-GPU wall as SYCL and Kokkos?

## What "MLIR-Native" Actually Means Inside `Mojo/lib/`

Most ML stacks that advertise MLIR hide it behind a thick front-end wall. In PyTorch, [TorchDynamo]({% post_url 2026-07-22-how-torch-compile-works %}) intercepts CPython frames through PEP 523, walks bytecode symbolically to emit an FX graph, and passes subgraphs to TorchInductor, which writes [Triton]({% post_url 2026-07-21-triton-compiler-deep-dive %}) Python code that gets re-parsed into Triton's MLIR dialect. In JAX, Python traces abstract values into a jaxpr, lowers to StableHLO, and for custom kernels stuffs serialized [Pallas]({% post_url 2026-07-24-pallas-mosaic-triton %}) Triton or Mosaic MLIR bytecode inside `stablehlo.custom_call`. MLIR only enters after a Python runtime or a separate front-end IR has already decided what the program means.

Mojo removes that wall. As I covered in [A tour of MLIR: The Dialect Stack Everyone Depends On]({% post_url 2026-06-23-mlir-dialect-stack-for-ml %}), MLIR is an IR construction kit where dialects at multiple altitudes coexist inside one module. Modular took that literally and built the Mojo compiler itself (KGEN, for "Kernel Generator") directly as a dialect stack inside `Mojo/lib/`, documented in `MojoCompilerWalkthrough.md`:[^4]

- **`MojoParser` to `LITDialect` (`lit`):** Parsing and initial type checking emit `lit`, a source-level MLIR dialect (`lit.fn`, `lit.call`, `lit.ref.load`, and the `!lit.ref<T, origin>` reference type). Mojo has no traditional AST: the parser emits `lit` operations directly.
- **`LowerLIT` to `kgen`, `pop`, and `hlcf`:** `LowerLIT` converts `lit` into Mojo's canonical parametric IR. `KGENDialect` (`kgen`) encodes parametric generators, struct templates, and compile-time constants (`kgen.generator`, `kgen.struct.generator`, `kgen.param.constant`). `POPDialect` (`pop`, Parametric Operations) provides parametric scalar, SIMD, and memory instructions. `HLCFDialect` (`hlcf`, High-Level Control Flow) keeps structured loops and conditionals intact before CFG flattening.
- **`Elaborator` plus `Interpreter`:** Monomorphization happens directly on MLIR, not on a front-end AST. The Elaborator substitutes concrete compile-time arguments into `kgen.generator` ops, invokes an internal IR bytecode interpreter for compile-time expressions, checks static constraints, and emits concrete `kgen.func` and `kgen.struct.instance` ops.
- **`KGENToLLVM` and target lowering:** Once parameters are concrete, the `LowerKGENToLLVM`, `LowerPOPToLLVM`, and `LowerControlFlow` passes lower `kgen`, `pop`, and `hlcf` into the upstream `llvm` dialect. Upstream `index`, `nvvm` (NVIDIA PTX/cubin), and `rocdl` (AMD AMDGPU/HIP) operations can appear anywhere in that flow, and Apple GPUs are reached through MAX's Metal targets (described by `AppleMetalFamily`).

```mermaid
flowchart TB
    subgraph FE["Frontend and Graph Entry Points"]
        MOJO["Mojo Source (.mojo)"]
        MAXG["MAX Graph Python / Model IR"]
    end

    subgraph MOJOC["Mojo Compiler (Mojo/lib/ in modular/modular)"]
        LIT["LITDialect (lit.fn, lit.call, lit.ref.load)"]
        PAR["Parametric IR: kgen.generator + pop + hlcf"]
        ELAB["Elaborator: Monomorphization and Constraints"]
        INTERP["KGEN Bytecode Interpreter (Emulated Heap + MLIR Folds)"]
        CONC["Concrete IR: kgen.func + pop + concrete types"]
    end

    subgraph MAXC["MAX Graph Compiler (GraphCompiler/)"]
        RMO["rmo (Relaxed Modular Operations: any shapes)"]
        MO["mo (Modular Operations: strongly typed graph IR)"]
        MAP["map (Modular Access Primitives: fusion)"]
        MOGG["mogg + mgp (codegen and glue primitives)"]
    end

    subgraph TGT["Upstream MLIR and Hardware Backends"]
        LLVM["llvm dialect: x86_64 / Arm64 CPU"]
        NVVM["nvvm dialect: PTX / cubin (Hopper, Blackwell)"]
        ROCDL["rocdl dialect: AMDGPU / HIP (MI300X, MI355X)"]
        METAL["Metal targets: Apple M1 to M6"]
    end

    MOJO -->|"MojoParser"| LIT
    LIT -->|"LowerLIT"| PAR
    PAR --> ELAB
    ELAB <-->|"Evaluate comptime params"| INTERP
    ELAB --> CONC

    MAXG --> RMO
    RMO --> MO
    MO --> MAP
    MAP --> MOGG
    MOGG -->|"Calls @extensibility.register Mojo kernels"| ELAB

    CONC -->|"KGENToLLVM"| LLVM
    CONC -->|"KGENToLLVM"| NVVM
    CONC -->|"KGENToLLVM"| ROCDL
    CONC -->|"Metal lowering"| METAL
```

The bidirectional loop between `Elaborator` and `KGEN Bytecode Interpreter` is what separates Mojo from C++ templates and Rust `const fn`. Chris Lattner and Billy Zhu presented this design at the 2025 US LLVM Developers' Meeting, and Weiwei Chen detailed the interpreter internals at EuroLLVM 2026.[^5] [^6]

In C++, templates form an accidental functional language trapped on the front-end AST. Computing a swizzled tensor layout table at compile time means fighting `constexpr` allocation rules, unreadable SFINAE errors, and slow template instantiation caches. Mojo puts symbolic parameters, target descriptors, and parametric types straight into MLIR attributes on `kgen` operations. When the Elaborator needs a compile-time value, the KGEN interpreter compiles parametric Mojo code into bytecode and runs it inside an emulated virtual memory model (complete with an emulated stack and heap so cross-compilation stays safe and deterministic), combining execution with MLIR fold hooks before materializing the final constants directly into IR attributes.[^5] [^6]

The standard library proves how far this goes. In C or Rust, `int32_t` and `i32` are baked into compiler switches. In Mojo, `SIMD[dtype, width]` and `Pointer` are ordinary structs in `Mojo/stdlib/std/`, and since 1.0 `Int` is just `comptime Int = Scalar[DType.int]`. They are written with three low-level MLIR hooks: `__mlir_type`, `__mlir_op`, and `__mlir_attr`. Nothing in `MojoParser` has special knowledge of AVX-512 vectors or Blackwell tensor cores. User code and standard library code sit on the exact same MLIR substrate.

If you are reading older Mojo examples from 2024 beside late-2026 code, watch for one major syntax cleanup. Early Mojo spelled compile-time bindings `alias`, compile-time control flow `@parameter if` and `@parameter for`, and strict functions `fn`. The cleanup took most of a year. Mojo 0.25.7 (November 2025) added `comptime` as a synonym for `alias`, and 0.26.1 (January 2026) started warning on `alias`. Mojo 0.26.2 (March 2026) gave `def` the semantics of `fn`, deprecated `fn`, and replaced `@parameter if` and `@parameter for` with `comptime if` and `comptime for`. `fn` became an error in 1.0.0b2 (June 2026), and Mojo 1.1 (September 17, 2026) removed `fn` and `alias` outright.[^7] The elaborator underneath stayed the same. The syntax stopped disguising compile-time evaluation as type aliasing.

Here is how compile-time specialization and a raw MLIR operation look in Mojo 1.3:

```mojo
# 1. Square-bracket parameters live in MLIR attributes on a kgen.generator op.
#    Neither dtype, width, nor unroll_factor exists at runtime.
def affine_relu[
    dtype: DType,
    width: Int,
    unroll_factor: Int = 4,
](
    dst: MutPointer[Scalar[dtype], _],
    src: ImmPointer[Scalar[dtype], _],
    n: Int,
    scale: Scalar[dtype],
    bias: Scalar[dtype],
):
    # 2. Folded inside the KGEN bytecode interpreter during elaboration.
    comptime step = width * unroll_factor
    var i = 0

    while i + step <= n:
        # 3. `comptime for` unrolls at the MLIR level before KGENToLLVM runs,
        #    exposing independent vector FMA chains to the backend scheduler.
        comptime for u in range(unroll_factor):
            var offset = i + u * width
            var x = src.unsafe_load[width=width](offset)
            var y = x.fma(scale, bias)
            dst.unsafe_store(offset, max(y, SIMD[dtype, width](0)))
        i += step

    # 4. Scalar cleanup tail keeps the hot SIMD loop branch-free.
    while i < n:
        var y = src.unsafe_offset(i)[] * scale + bias
        dst.unsafe_offset(i)[] = max(y, Scalar[dtype](0))
        i += 1


# 5. Stdlib primitives wrap MLIR operations directly with zero parser magic.
#    This is `SIMD.__add__` from Mojo/stdlib/std/simd.mojo in 1.3 (docstring omitted).
@always_inline("builtin")
def __add__(self, rhs: Self) -> Self:
    comptime assert Self.dtype.is_numeric(), "the SIMD type must be numeric"
    return Self(
        mlir_value=__mlir_op.`pop.add`(self._mlir_value, rhs._mlir_value)
    )
```

Before and after the Elaborator processes a call like `affine_relu[DType.float32, 8, 2](...)`, the lowering boundary inside `Mojo/lib/Elaborator/` follows this conceptual `kgen`/`pop` shape. The IR below is my illustration, not compiler output. It follows the walkthrough's own `kgen.generator @add<rhs>` to `kgen.func @"add<42>"` example:[^4]

```mlir
// 1. Pre-elaboration: symbolic parameters sit in attributes on kgen.generator.
//    `pop.simd` width and element type are still parametric.
kgen.generator @affine_relu<dtype: !kgen.dtype, width: index, unroll: index>(
    %dst: !kgen.pointer<!pop.scalar<dtype>>,
    %src: !kgen.pointer<!pop.scalar<dtype>>,
    %n: index) {
  // Structured hlcf loop + parametric pop.simd loads, fma, and max live here.
}

// 2. Post-elaboration for [DType.float32, 8, 2]: the KGEN interpreter evaluates
//    `step = 16` and unrolls `comptime for u in range(2)` into concrete IR.
kgen.func @affine_relu_f32_w8_u2(
    %dst: !kgen.pointer<f32>, %src: !kgen.pointer<f32>, %n: index) {
  // Two unrolled vector<8xf32> FMA + max chains ready for KGENToLLVM.
}
```

Now look at the failure mode this design creates: **combinatorial monomorphization blowup**.

Suppose a GEMM kernel exposes $$p$$ compile-time tuning parameters (element type, tile sizes $$B_M, B_N, B_K$$, pipeline depth $$N_{\text{stages}}$$, and epilogue fusion), where parameter $$i$$ has $$k_i$$ valid choices. Every instantiated combination stamps out a distinct concrete `kgen.func` that has to survive `KGENToLLVM`, LLVM optimization, and NVPTX/`ptxas` codegen:

$$K_{\text{total}} = \prod_{i=1}^{p} k_i$$

Take 2 data types, 4 choices of $$B_M$$, 4 choices of $$B_N$$, 3 choices of $$B_K$$, 3 pipeline depths, and 4 epilogues. That is $$2 \times 4 \times 4 \times 3 \times 3 \times 4 = 1{,}152$$ specialized GPU binaries compiled ahead of time. Triton hides that cost behind lazy runtime JIT caching for whatever shapes a process actually invokes. In an ahead-of-time Mojo library or a Modular Executable Format (`MEF`) file,[^3] sloppy `comptime` parameterization turns incremental builds into multi-minute stalls and swells binary size. Keep hot inner-loop invariants (`dtype`, SIMD width, shared-memory tile geometry, target hardware) inside `[...]` and keep cold dispatch knobs as runtime arguments.

## Value Semantics, Origins, and Why ASAP Destruction Breaks Your C++ and Rust Instincts

Tell a C++ or Rust engineer that a language has "value semantics with ownership," and they will assume lexical-scope RAII: stack-allocated structs, move semantics, zero garbage collection, and destructors firing in reverse declaration order at the closing brace `}`.

Mojo violates that expectation intentionally. Bring C++ or Rust RAII habits into Mojo without reading the lifecycle rules, and you can ship race conditions and use-after-free bugs that no compiler error flags.

Start with types. Mojo provides `struct` and deliberately omits Python `class`es. Every `struct` has a static field layout fixed at compile time, no `__dict__`, no inheritance hierarchy, and no hidden heap box. Small self-contained structs conforming to `TrivialRegisterPassable` (which replaced `@register_passable("trivial")`) live directly in registers. Polymorphism uses `trait`s and compile-time parameterization rather than runtime vtables.

### Argument conventions and ownership transfer

Function parameters use six explicit argument conventions:[^8]

- **`imm`** (default): immutable reference; caller keeps ownership, zero copy. Older code spells it `borrowed` and later `read`. Mojo 1.0 renamed it `imm`, and `read` has been an error since 1.1.[^7]
- **`mut`** (formerly `inout`): exclusive mutable reference; callee mutates in place while caller keeps ownership.
- **`var`** (formerly `owned`): transfers ownership into the callee, which now destroys the value.
- **`ref`**: a reference whose mutability follows the caller's argument, parametric over its origin.
- **`out`**: binds an uninitialized slot for constructors (`def __init__(out self, ...)`).
- **`deinit`**: consumes and tears down an initialized value, used by `__deinit__(deinit self)` and named explicit destructors.

Call sites mark ownership moves explicitly with the postfix transfer sigil `^`. Heavy collections (`List`, `Dict`) conform to `Movable` and `Copyable`, not `ImplicitlyCopyable`. You cannot accidentally deep-copy a 512 MiB list on a function call: you either transfer ownership with `consume(buf^)` (ending `buf` in the caller) or call `buf.copy()` explicitly. The GPU `DeviceBuffer` does conform to `ImplicitlyCopyable`, but a copy shares one reference-counted device allocation (the buffer holds an `ArcPointer`) rather than duplicating device memory.

### Symbolic `Origin` tracking

Instead of Rust's explicit lifetime parameters (`<'a, 'b>`), Mojo tracks reference validity with **origins** (renamed from lifetimes in Mojo 24.6 to emphasize provenance).[^9] Every reference (`ref`), `Span`, and `Pointer` carries a compile-time `Origin[mut=mut]` parameter (`MutOrigin` or `ImmOrigin`; 1.1 removed the old `ImmutOrigin` spelling).[^9] [^10] Symbolically, an origin tells the compiler's lifetime checker two facts: which variable owns the backing storage, and whether mutation is allowed. `origin_of(x)` binds a view directly to an owner, origin unions merge conditional branches, and a cast to `MutUnsafeUntrackedOrigin` (named `MutUntrackedOrigin` before 1.3) cuts a pointer loose from its owner.

Look at the `Pointer` struct in Mojo 1.3. Mojo 1.0 unified `Pointer` and `UnsafePointer`, and 1.3 removed the deprecated `UnsafePointer` alias:[^7] [^10]

```mojo
struct Pointer[
    mut: Bool,
    //,
    T: AnyType,
    origin: Origin[mut=mut],
    *,
    address_space: AddressSpace = .generic,
]:
    ...
```

Mutability (`mut: Bool`), pointee type (`T`), provenance (`origin`), and hardware location (`address_space`) all sit inside one parametric `kgen` struct. Origin checking and destructor placement therefore operate directly on the compiler's dataflow IR rather than an external linter.

### ASAP destruction vs. lexical-scope RAII

This is the sharpest behavioral break from C++ and Rust.

In C++ and Rust, destructors wait for the closing `}` of the enclosing lexical block. In Mojo, the lifetime checker runs dataflow liveness analysis and enforces an **As-Soon-As-Possible (ASAP) destruction policy**: `__deinit__(deinit self)` fires immediately after a variable's exact last use, and struct fields follow the same rule inside `__deinit__()`.[^11]

On memory-heavy host pipelines, that policy buys a real win with zero boilerplate. Consider a function running a linear chain of $$k$$ tensor stages in one lexical scope, where stage $$i$$ reads a buffer of size $$M$$ bytes and writes the next buffer of size $$M$$ bytes. Under lexical-scope RAII without manual `drop()` calls or artificial nested blocks, all $$k$$ buffers remain live until return:

$$M_{\text{RAII}} = k \cdot M$$

Under ASAP destruction, buffer $$i - 1$$ reaches its last use inside stage $$i$$ and is freed immediately before stage $$i + 1$$ allocates its output. Only producer and consumer coexist:

$$M_{\text{ASAP}} = 2 \cdot M$$

For a 6-stage pipeline over 512 MiB host staging buffers, lexical-scope RAII peaks at 3.0 GiB while ASAP destruction peaks at 1.0 GiB, cutting peak resident memory by 3.0x automatically.

Now look at the dark side. **ASAP destruction destroys C++-style scope guards.**

In C++, `std::lock_guard<std::mutex> guard(mu);` only protects the critical section because `guard` stays alive until the closing `}`. Write `var guard = mu.lock()` in Mojo and never reference `guard` again. The liveness pass sees `guard`'s last use on the line that initialized it and emits `guard.__deinit__()` right there, **unlocking the mutex before the critical section executes**. Mojo's own `Mutex[T]` (in `std.experimental.sync`) owns the value it protects, so code that reaches the data through `guard[]` stays safe. The trap is the C++ habit of holding a lock to protect state that lives somewhere else. The same failure hits raw pointers with untracked origins:

```mojo
from std.experimental.sync import Mutex

# TRAP: C++-style scope guards and untracked raw pointers fail under ASAP.
def broken_asap_patterns(mut mu: Mutex[Int], n: Int):
    # 1. TRAP A (Lock Guard): `guard` has no later use. ASAP calls
    #    `guard.__deinit__()` here, releasing `mu` before the call below.
    #    `mu` only owns its Int; `update_shared_state()` touches other state.
    var guard = mu.lock()
    update_shared_state()

    # 2. TRAP B (Untracked Pointer): the cast drops `buf`'s origin, so ASAP
    #    sees `buf`'s last use on this line and frees the allocation before
    #    the loop writes through `raw_ptr`!
    var buf = List[Float32](length=n, fill=0.0)
    var raw_ptr = buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    # <-- buf.__deinit__() can legally execute right here!
    for i in range(n):
        raw_ptr.unsafe_offset(i)[] = 1.0
```

This is a genuine trap if you port C++ idioms blindly, and the compiler flags neither case. The manual's fix is explicit lifetime extension: write `_ = guard` or `_ = buf^` at the point where the value may die, which is also how MAX's GPU examples keep device buffers alive until queued kernels finish.[^11] Two language features remove the need for that line where it matters most:

1. **Context managers (`with` blocks):** `__enter__` and `__exit__` anchor cleanup to a lexical block instead of the last use. `with dev_buf.map_to_host() as host:` in MAX's GPU API gives the CPU a view of a device buffer and copies host-side writes back when the block exits. The stdlib `LockGuard` is not a context manager, so a lock still needs `guard[]` access or `_ = guard`.
2. **Linear (explicitly destroyed) types (`not Deinitable`):** Rust's ownership model is *affine*: a value can be used at most once, and silently dropping it (or calling `std::mem::forget`) is always valid. Mojo adds true **linear types**. Opting out of automatic destruction via `not Deinitable else "..."` disables ASAP destruction completely. Every control-flow path must then consume the value with a named `deinit self` method (called with `^`) or transfer it out of scope.[^12] Forget to submit a GPU command batch or commit a transaction on an error branch, and the compiler rejects the build:

```mojo
# FIX 1: Linear type. `not Deinitable` turns off ASAP destruction and forces
# explicit consumption on every control-flow path at compile time.
@fieldwise_init
struct CommandBatch(not Deinitable else "call 'submit()' or 'discard()'"):
    var stream_id: Int
    var op_count: Int

    def record_op(mut self):
        self.op_count += 1

    # 1. Named consuming deinitializers replace implicit `__deinit__`.
    def submit(deinit self) raises:
        dispatch_stream(self.stream_id, self.op_count)

    def discard(deinit self):
        release_stream(self.stream_id)


# FIX 2: `Span` carries `origin_of(data)`, forcing ASAP to keep the backing
# buffer alive until the last use of the view finishes.
def sum_slice(data: Span[Float32, _]) -> Float32:
    var acc: Float32 = 0.0
    for i in range(len(data)):
        acc += data[i]
    return acc


def safe_pipeline(should_commit: Bool) raises:
    var batch = CommandBatch(stream_id=0, op_count=0)
    batch.record_op()

    # 2. Drop the `else` branch and compilation fails with the custom message:
    #    "call 'submit()' or 'discard()'"
    if should_commit:
        batch^.submit()
    else:
        batch^.discard()
```

Lay the three systems models side by side. C++ gives you lexical RAII and no borrow checker. Rust gives you lexical RAII plus affine borrowing (and permits silent drops). Mojo gives you ASAP dataflow destruction by default (shrinking peak memory automatically), `Origin`-tracked views to extend owner liveness safely, `with` blocks and `_ = value` for scoped guards, and linear types (`not Deinitable`) when silent drops are unacceptable. Once you unlearn C++ brace habits, the model is coherent and stronger than Rust on resource-obligation safety.

## The "Python Superset" Reality Check

Open Modular's official roadmap today and you will find one blunt sentence in its Phase 3 section: *"Mojo may or may not evolve into a full superset of Python, and it's okay if it doesn't."*[^13]

That hedge was inevitable. Strict CPython parity fights ahead-of-time static compilation on four fronts where no clever parser can rescue you:

- **Dynamic attribute tables and monkey-patching:** Any CPython object can mutate `__dict__` or swap methods at runtime. If `obj.step()` cannot assume a fixed struct layout or static callee, a compiler must either emit hash lookups and boxed dispatch or build a speculative tracing JIT with runtime guards (the exact machinery behind [TorchDynamo's guard failures and graph breaks]({% post_url 2026-07-22-how-torch-compile-works %})).
- **The `PyObject*` C-API ABI:** Python's real moat is twenty years of C extensions (NumPy, SciPy, PyTorch, tokenizers) compiled directly against CPython's `ob_refcnt` and `ob_type` struct layouts. Keeping unboxed register scalars inside tight SIMD loops while preserving binary compatibility with arbitrary `PyObject*` extensions forces continuous boxing and refcount traffic across every seam.
- **Unbounded integers vs. machine words:** Python's `int` is an arbitrary-precision heap bignum that never overflows. Mojo's `Int` is a register-width signed machine integer. Bridging them transparently breaks either Python semantics on big integers or hardware vectorization on loop counters.
- **Whole-program type inference vs. separate compilation:** Inferring tight static types over unrestricted dynamic Python kills modular compilation and causes distant edits to trigger silent performance cliffs.

By Mojo 1.0 and 1.1, Modular stopped pretending one file should hold two languages. Early Mojo split functions into permissive `def` and strict `fn`. Mojo 0.26.2 (March 2026) gave `def` the semantics of `fn`, non-raising by default with explicit `raises`, and deprecated `fn`. Mojo 1.1 (September 2026) deleted it.[^7] Dynamic `class`es have not shipped. The roadmap lists them under Phase 3, which is marked not started.[^13]

### Explicit Python interop and the boundary math

Giving up the literal superset pitch actually produced a better systems story, built on two explicit bridges.[^14]

**Calling Python from Mojo** embeds CPython directly via `Python.import_module()` and exposes handles through `PythonObject` (wrapping `PyObject*`). You immediately reuse NumPy, PyTorch, or Hugging Face with 100% behavioral fidelity instead of waiting years for reimplementations.

**Calling Mojo from Python** uses `PythonModuleBuilder` and `@export` (`PyInit_<mod>` with C ABI) to emit standard CPython extension modules straight from Mojo, cutting out C++, `pybind11`, `nanobind`, and CMake glue entirely.[^14]

```mojo
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

# 1. Native Mojo kernel: unboxed machine scalars, no PythonObject inside.
def dot_product_native(a: Span[Float32, _], b: Span[Float32, _]) -> Float32:
    var acc: Float32 = 0.0
    for i in range(len(a)):
        acc += a[i] * b[i]
    return acc

# 2. Boundary adapter: unbox PythonObject once on entry, never inside loops.
#    Conversions from Python use the keyword-only `py=` initializer.
def py_sum_scaled(py_n: PythonObject, py_scale: PythonObject) raises -> PythonObject:
    var n = Int(py=py_n)
    var scale = Float64(py=py_scale)
    var total: Float64 = 0.0
    for i in range(n):
        total += Float64(i) * scale
    return PythonObject(total)

# 3. Emit a standard CPython extension initializer directly from Mojo.
#    An `abi(.c)` function can't raise, so errors go to `abort()`.
@export
def PyInit_fast_ops() abi(.c) -> PythonObject:
    try:
        var m = PythonModuleBuilder("fast_ops")
        m.def_function[py_sum_scaled]("sum_scaled")
        return m.finalize()
    except e:
        abort(t"error creating fast_ops: {e}")
```

Modular's own documentation warns you to keep `PythonObject` conversions strictly at the module boundary.[^14] A three-line analytical model shows why. Let $$t_{\text{marshal}}$$ be the fixed C-API crossing cost (argument unpacking, `PyObject*` type checks, reference counting, and boxing the return value), $$t_{\text{py}}$$ the per-operation cost in CPython, and $$t_{\text{native}}$$ the per-operation cost in native Mojo. For $$N$$ operations inside one call, the realized speedup over Python is:

$$S(N) = \frac{N \cdot t_{\text{py}}}{t_{\text{marshal}} + N \cdot t_{\text{native}}}$$

Breaking even ($$S(N^*) > 1$$) takes:

$$N^* = \left\lceil \frac{t_{\text{marshal}}}{t_{\text{py}} - t_{\text{native}}} \right\rceil$$

And capturing 90% of the asymptotic native speedup ($$S(N) \ge 0.9 \cdot t_{\text{py}} / t_{\text{native}}$$) requires:

$$N_{90\%} = \left\lceil \frac{9 \cdot t_{\text{marshal}}}{t_{\text{native}}} \right\rceil$$

Use representative analytical values for a scalar loop: $$t_{\text{marshal}} = 150\text{ ns}$$, $$t_{\text{py}} = 50\text{ ns}$$, and $$t_{\text{native}} = 1\text{ ns}$$ (asymptotic $$50\times$$ speedup). Crossing the boundary for a single element ($$N = 1$$) yields $$S(1) = 50 / 151 \approx 0.33\times$$, a 3x **slowdown**. Breaking even takes $$N^* = 4$$ operations ($$S(4) \approx 1.30\times$$), and reaching 90% of native speed ($$45.0\times$$) requires $$N_{90\%} = 1{,}350$$ elements per call. Put a `PythonObject` inside an inner loop and you pay $$t_{\text{marshal}}$$ on every step, erasing everything MLIR gave you.

Inside MAX model graphs, that boundary disappears. You register a Mojo struct with `@extensibility.register("op_name")` and give it a static `execute()` whose tensor arguments are generic over traits (`Some[Output & Tensor]`, `Some[Input & Tensor]`) plus a `DeviceContext`. MAX 26.5 removed the old `compiler` package that provided `@compiler.register`, and MAX 26.8 stopped accepting `ManagedTensorSlice` arguments (`InputTensor`, `OutputTensor`) in `execute()`.[^15] The MAX graph compiler (`rmo` -> `mo` -> `map` -> `mogg` -> `mgp`) compiles your kernel into the same `MEF` artifact as the rest of the model, with no Dynamo graph break.[^3] Fusion runs in the MAP stage. An op that defines a static `elementwise()` method can fuse with its neighbors, including as a matmul epilogue. An op with its own `execute()` still runs as a separate kernel.[^15]

## GPU Kernels, Hardware Roofline, and the "Types Without Places" Test

Nobody migrates a production codebase to Mojo to speed up scalar Python scripts. Teams evaluate Mojo in late 2026 for one reason: writing near-roofline GPU kernels across NVIDIA, AMD, and Apple silicon from a single source tree without giving up thread-level control.

Set Mojo next to the three GPU stacks we already unpacked on this blog:

- **Triton** ([deep dive]({% post_url 2026-07-21-triton-compiler-deep-dive %})) raises the abstraction to blocks (`tl.load`, `tl.dot`) and hides threads, shared memory, and barriers. That buys rapid prototyping until a layout pass picks a layout the downstream op does not want and the compiler inserts a `convert_layout` through shared memory. In Triton issue #6206, three layout-propagation commits slowed a memory-bound MMA kernel from about 28.5 µs to 43.5 µs.[^16] Because Triton gives you no explicit thread or shared-memory model, fixing it means reading TTGIR dumps and fighting compiler heuristics.
- **Pallas** ([deep dive]({% post_url 2026-07-24-pallas-mosaic-triton %})) gives you imperative `Ref` tiles tagged with memory spaces (`pltpu.SMEM`, `pltpu.VMEM`), lowering to Mosaic on TPU and Triton on GPU. On TPUs it shines; on GPUs it inherits Triton's ceiling, and in both cases it serializes the kernel as an opaque bytecode blob inside `stablehlo.custom_call`, blocking XLA fusion across the boundary.
- **CUDA C++** gives you unrestricted access to `wgmma`, `tcgen05`, TMA, warp specialization, and inline PTX. You pay for that control with NVIDIA lock-in, brittle C++ template errors, `#ifdef __CUDA_ARCH__` dual compilation, and untyped `float*` pointers where host, global, and shared addresses share one type.

Mojo occupies the middle ground none of those three cover: **single-source SIMT plus layout algebra in one MLIR compiler.**[^17] You can write structured indexing through `TileTensor` (which replaced `LayoutTensor`, removed in MAX 26.8),[^15] and in the same kernel drop directly to `thread_idx`, `block_idx`, explicit shared memory (`stack_allocation[dtype, address_space=.shared](...)`), warp shuffles, `barrier()`, and vendor hardware intrinsics.

To see why `comptime` parameterization plus explicit hardware memory control matters on current silicon, run the resource math on a BF16 tiled GEMM targeting NVIDIA Blackwell (`sm_100`), the workload Modular analyzed in its Blackwell matmul series.[^18]

Take a CTA tile of $$B_M = 128$$, $$B_N = 128$$, $$B_K = 64$$ with $$N_{\text{stages}} = 4$$ asynchronous TMA pipeline stages buffering $$A$$ and $$B$$ tiles in shared memory:

$$S_{\text{smem}} = N_{\text{stages}} \times (B_M B_K + B_K B_N) \times \text{sizeof}(\text{BF16}) = 4 \times (8{,}192 + 8{,}192) \times 2\text{ B} = 131{,}072\text{ B} = 128\text{ KiB}$$

Now size the FP32 accumulator for that $$128 \times 128$$ output tile:

$$S_{\text{acc}} = B_M \times B_N \times \text{sizeof}(\text{FP32}) = 16{,}384 \times 4\text{ B} = 65{,}536\text{ B} = 64\text{ KiB}$$

Across a 128-thread tile group (4 warps), keeping that 64 KiB accumulator in the general 32-bit register file demands:

$$R_{\text{acc}} = \frac{65{,}536}{128 \times 4} = 128\text{ registers/thread}$$

before reserving a single register for loop counters, pointers, predicates, or TMA barrier descriptors. Blackwell (`sm_100`) introduces 256 KB of dedicated on-chip Tensor Memory (`TMEM`) per SM so `tcgen05` MMA instructions accumulate straight into TMEM instead of exhausting the register file.[^18] AMD's CDNA4 (`MI355X`) uses distinct MFMA shapes and LDS banking; Apple Silicon (MAX's Metal targets cover `M1` through `M6`)[^3] uses threadgroup memory and 32-lane SIMD groups (the client-side heterogeneity problem I covered in [Apple Has the Silicon for AI Agents. It Doesn't Have the Language.]({% post_url 2026-11-08-apple-has-the-silicon-not-the-language %})).

In Mojo, `comptime` parameters specialize tile geometry and select target-specific MMA and memory paths via `comptime if`, while `AddressSpace` keeps global, shared, and local memory statically distinct. This transpose follows the `shared_tile_transpose.mojo` example in MAX's GPU memory guide:[^17]

```mojo
from layout import ImmTileTensor, MutTileTensor, TileTensor
from layout import row_major, stack_allocation
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier

comptime dtype = DType.float32
comptime SIZE = 1024
comptime TILE = 32
comptime ROWS_PER_PASS = 8
comptime matrix_layout = row_major[SIZE, SIZE]()


# 1. Single-source GPU kernel: TileTensor carries the static row-major layout
#    and dtype, so the body indexes [row, col] instead of doing stride math.
def staged_transpose(
    input: ImmTileTensor[
        dtype, type_of(matrix_layout), ImmUnsafeUntrackedOrigin
    ],
    output: MutTileTensor[
        dtype, type_of(matrix_layout), MutUnsafeUntrackedOrigin
    ],
):
    comptime assert input.flat_rank == 2 and output.flat_rank == 2
    # 2. Padded shared-memory tile: the +1 column shifts each row by one bank,
    #    so the transposed reads below do not conflict. `.shared` is part of
    #    the tile's type.
    var tile = stack_allocation[dtype, address_space=.shared](
        row_major[TILE, TILE + 1]()
    )
    comptime assert tile.flat_rank == 2

    var tx = thread_idx.x
    var ty = thread_idx.y
    var in_col = block_idx.x * TILE + tx
    var in_row = block_idx.y * TILE + ty
    comptime for i in range(0, TILE, ROWS_PER_PASS):
        tile[ty + i, tx] = input[in_row + i, in_col]

    # 3. Block-level barrier before threads read what other threads wrote.
    barrier()

    var out_col = block_idx.y * TILE + tx
    var out_row = block_idx.x * TILE + ty
    comptime for i in range(0, TILE, ROWS_PER_PASS):
        output[out_row + i, out_col] = tile[tx, ty + i]


def launch_transpose() raises:
    var ctx = DeviceContext()
    var dev_in = ctx.enqueue_create_buffer[dtype](SIZE * SIZE)
    var dev_out = ctx.enqueue_create_buffer[dtype](SIZE * SIZE)
    var input = TileTensor(dev_in, matrix_layout)
    var output = TileTensor(dev_out, matrix_layout)

    # 4. `enqueue_function` checks the kernel's argument types at compile time.
    ctx.enqueue_function[staged_transpose](
        input.as_imm(),
        output,
        grid_dim=(SIZE // TILE, SIZE // TILE),
        block_dim=(TILE, ROWS_PER_PASS),
    )

    # 5. `map_to_host()` is a context manager: it synchronizes and gives the
    #    CPU a view of the result for the length of the `with` block.
    with dev_out.map_to_host() as host_out:
        check_transpose(TileTensor(host_out, matrix_layout))

    # 6. A DeviceBuffer's device pointer has an untracked origin, so nothing
    #    ties `input` to `dev_in`. This use keeps `dev_in` alive until
    #    `map_to_host()` has synchronized with the kernel.
    _ = dev_in^
```

Now run Mojo through the three-question placement audit from [Types Without Places, Places Without Types]({% post_url 2026-11-04-types-without-places %}).

1. **Is the memory region *within* a device typed?** **Yes.** `address_space: AddressSpace` is a parameter of `Pointer` and `TileTensor`, lowering straight to target address spaces in LLVM (`ptr addrspace(N)`). Passing a `.shared` pointer where a `.global` one is expected fails at compile time. Beyond OpenCL's fixed four qualifiers, the enum already carries vendor-specific cases such as `shared_cluster` (NVIDIA) and `buffer_resource` (AMD).[^10] [^17]
2. **Is *which device* owns a buffer typed?** **No.** `DeviceContext` takes a compile-time `target` parameter for the kind of accelerator, but multi-GPU code selects the physical GPU via runtime integer IDs (`DeviceContext(device_id=0)` vs. `DeviceContext(device_id=1)` and optional `api="cuda"`, `"hip"`, or `"metal"`).[^17] `DeviceBuffer[dtype]` carries no target and does not encode which GPU owns the allocation.
3. **Is *where a function executes* part of its type?** **Partially.** Mojo eliminates CUDA's `__host__`/`__device__` preprocessor split and statically checks argument types at `enqueue_function`. Target branches use `comptime if`. Yet a function signature still cannot express "this pointer lives on GPU 0 and this function runs on GPU 0."

Here is the multi-GPU bug that compiles cleanly in Mojo, matching the SYCL `q0`/`q1` failure mode from [Types Without Places, Places Without Types]({% post_url 2026-11-04-types-without-places %}):

```mojo
from max.gpu import global_idx
from max.gpu.host import DeviceContext


def vector_add_kernel(
    dst: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    src: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    n: Int,
):
    if global_idx.x < n:
        dst.unsafe_offset(global_idx.x)[] += src.unsafe_offset(global_idx.x)[]


def multi_gpu_place_blindness(n: Int) raises:
    # 1. Two contexts bound to two physical GPUs via runtime integers.
    var ctx0 = DeviceContext(device_id=0)
    var ctx1 = DeviceContext(device_id=1)

    # 2. Both buffers share the identical static type: DeviceBuffer[DType.float32].
    #    Neither the buffer nor its pointer encodes `device_id` in the type.
    var buf0 = ctx0.enqueue_create_buffer[DType.float32](n)
    var buf1 = ctx1.enqueue_create_buffer[DType.float32](n)

    # 3. Launch on GPU 0 while passing `buf1` allocated on GPU 1.
    #    Type checking passes; cross-device access faults or silently degrades at runtime.
    ctx0.enqueue_function[vector_add_kernel](
        buf0,
        buf1,
        n,
        grid_dim=n // 256,
        block_dim=256,
    )
    ctx0.synchronize()
    _ = buf0^
    _ = buf1^
```

Mojo clears the intra-device memory bar better than CUDA and matches OpenCL/SYCL address spaces inside a far stronger metaprogramming system. Once you cross a PCIe or NVLink boundary onto a second device, placement drops back to runtime integers and discipline.

### Side-by-Side Architecture Comparison

| Dimension | Mojo (1.3 / MAX 26.8) | PyTorch (`torch.compile` + Triton) | JAX / XLA (Pallas + Mosaic / Triton) | CUDA C++ |
|---|---|---|---|---|
| **Compilation pipeline** | Direct MLIR (`lit` to `kgen`/`pop`/`hlcf` to Elaborator to `llvm`/`nvvm`/`rocdl`/Metal) | PEP 523 bytecode trace to FX to Inductor to Python AST to TTIR/TTGIR to LLVM/PTX | Python trace to jaxpr to StableHLO to HLO (Pallas serialized MLIR in `custom_call`) | `nvcc` / Clang C++ AST to split host/device IR to PTX to `ptxas` cubin |
| **GPU abstraction level** | Hybrid SIMT + tile/layout algebra (`TileTensor`, threads, intrinsics) | Block/tile only (compiler chooses threads, SMEM, swizzles, pipelining) | Block/tile over explicit `Ref<space>` (Mosaic TPU DMA/VMEM, Triton on GPU) | Full SIMT + inline PTX + CUTLASS / CuTe C++ templates |
| **Compile-time metaprogramming** | First-class `comptime` in KGEN MLIR bytecode interpreter (emulated heap) | Python `tl.constexpr` constants + runtime autotuner decorators | Python tracing meta-program + `BlockSpec` / `GridMapping` | C++ templates, `constexpr`, `#ifdef __CUDA_ARCH__` |
| **Memory safety & destruction** | Value semantics, `Origin` tracking, ASAP `__deinit__`, linear `not Deinitable` types | Python GC on host; untyped raw pointer arithmetic (`ptr + offs`) inside Triton | Functional arrays in JAX; raw `Ref` mutations inside Pallas kernels | Manual / lexical RAII on host; raw untyped pointers on device |
| **Hardware portability** | x86/Arm CPUs, NVIDIA (Hopper/Blackwell), AMD (MI300X/MI355X), Apple Metal | NVIDIA primary, AMD ROCm mature, CPU via Inductor C++/OpenMP | Google TPU first-class (Mosaic), NVIDIA/AMD GPUs (XLA + Triton) | NVIDIA only (HIP requires porting layer) |
| **Region within device typed?** | Yes (`AddressSpace` in `Pointer` / `TileTensor`, with vendor-specific cases) | No (compiler infers SMEM/register placement) | Yes on TPU (`tpu.memory_space` enum); opaque on GPU | No (`float*` for global, shared, local, host) |
| **Which device / topology typed?** | No (runtime `device_id` on `DeviceContext`) | No (runtime `torch.device` + Dynamo guards) | Mesh axes in JAX `ShapedArray` aval; concrete devices at runtime | No (runtime `int` device ID) |
| **Graph fusion across custom kernels** | Inside MAX, `elementwise()` custom ops fuse in the MAP stage; `execute()` ops run as their own kernels (`@extensibility.register`) | Inductor fuses Triton kernels; C++ custom ops need manual fake-tensor registrations | Blocked across `stablehlo.custom_call` bytecode barrier | External opaque library call from frameworks |

## Where Mojo Wins, and Where It Still Hurts

Stop asking whether Mojo replaces Python. It doesn't. Ask the real systems question: when does writing a subsystem in Mojo beat Triton, Pallas, or CUDA?

**Where Mojo wins decisively:**

- **Multi-vendor roofline kernels without surrendering hardware control.** Shipping custom FlashAttention, FP8/MXFP4 GEMMs, or paged KV-cache kernels across NVIDIA Blackwell, AMD MI355X, and Apple Silicon from one source tree is where Mojo shines. Triton hides Blackwell TMEM and warp specialization behind heuristics; CUDA locks you to NVIDIA; parallel CUDA/HIP/Metal C++ codebases burn engineering headcount.
- **Eliminating the Python-to-C++ binding tax.** `PythonModuleBuilder` and MAX `@extensibility.register` remove `pybind11`, CMake, and ABI boilerplate while sharing types and layout algebra across host and device code.
- **Saner compile-time metaprogramming.** Evaluating layout algebra and target specialization inside KGEN's MLIR interpreter beats untangling CUTLASS C++ template error traces every single day.

**Where Mojo still hurts:**

- **Ecosystem gravity and profiler muscle memory.** CUDA owns twenty years of NCCL, cuBLASLt, CUTLASS, and Nsight Compute source-level SASS workflows. PyTorch plus Triton owns research iteration speed because nobody leaves `torch.Tensor` unless latency or multi-vendor economics force them to.
- **Deferred post-1.0 systems features.** Modular kept 1.0 scoped to kernel programming and left async concurrency, private struct fields (access control), and pattern matching for after 1.0.[^19] Pattern matching has since landed: `match` shipped in 1.2 (October 2026), and `enum` and `union` declarations in 1.3.[^7] Access control is still marked not started on the roadmap. The 1.1 release notes call async support unfinished and made the coroutine types private.[^7] [^13] For general-purpose concurrent network services, Rust and C++ still offer a more complete toolbox.
- **Monomorphization discipline.** Making `comptime` easy tempts teams into over-parameterizing kernels and paying for it in compile latency and binary bloat.
- **Place-blind multi-GPU boundaries.** `AddressSpace` prevents intra-GPU pointer mixups, yet cross-device ownership and cluster topology still sit outside the type system.

As I argued in [Syntax Is Table Stakes]({% post_url 2026-12-27-syntax-is-table-stakes-why-ai-cannot-one-shot-a-programming-language %}), looking like Python is the easiest 5% of a programming language. Nobody should choose Mojo for its indentation. The real engineering breakthrough sitting inside `modular/modular` is the other 95%: proving that a systems language can make MLIR its native IR from parse to codegen, run general metaprograms in an IR bytecode interpreter, enforce ASAP and linear value lifecycles without garbage collection, and compile one kernel tree across incompatible GPU vendors. That holds up completely on its own, without the "Python superset" wrapper.

## References

[^1]: **Modular 26.5: Mojo 1.0 is here!:** Official release announcement for Mojo 1.0 (August 11, 2026). The 1.0.0 release notes define the stability promise: most core language features are stable, and the standard library starts with a deliberately small set of stable APIs. ([Blog](https://www.modular.com/blog/modular-26-5-mojo-1-0-is-here), [Release notes](https://github.com/modular/modular/blob/714b33fbefb3be23a5c9d3f26df436b2ac987225/Mojo/docs/site/releases/v1.0.0.md))

[^2]: **Mojo is now open source!:** Modular announcement open-sourcing the Mojo compiler and toolchain under the Apache 2.0 license with LLVM exceptions (August 18, 2026). ([Link](https://www.modular.com/blog/mojo-open-source))

[^3]: **Modular GitHub Monorepo (`modular/modular`) at `714b33f`:** Contains the Mojo compiler (`Mojo/lib/`), standard library (`Mojo/stdlib/`), MAX kernels (`max/kernels/`), graph compiler (`GraphCompiler/`), and runtime (`MLRT/`). `GraphCompiler/docs/GraphCompiler.md` documents the RMO, MO, MAP (where fusion runs), MOGG, and MGP dialects. The `max warm-cache` docs define MEF as the Modular Executable Format, and `max/_plugin/metal/targets.mojo` lists the Metal targets from `apple-m1` to `apple-m6`. ([Repository](https://github.com/modular/modular), [GraphCompiler.md](https://github.com/modular/modular/blob/714b33fbefb3be23a5c9d3f26df436b2ac987225/GraphCompiler/docs/GraphCompiler.md), [warm-cache.rst](https://github.com/modular/modular/blob/714b33fbefb3be23a5c9d3f26df436b2ac987225/max/python/docs/cli/warm-cache.rst), [Metal targets](https://github.com/modular/modular/blob/714b33fbefb3be23a5c9d3f26df436b2ac987225/max/mojo/max/_plugin/metal/targets.mojo))

[^4]: **Mojo Compiler Walkthrough (`MojoCompilerWalkthrough.md`):** Modular's architecture guide documenting the `lit`, `kgen`, `pop`, and `hlcf` MLIR dialects, `LowerLIT`, the Elaborator, the KGEN compile-time interpreter, and the `LowerKGENToLLVM`, `LowerPOPToLLVM`, and `LowerControlFlow` passes. ([Link](https://github.com/modular/modular/blob/714b33fbefb3be23a5c9d3f26df436b2ac987225/Mojo/docs/compiler/MojoCompilerWalkthrough.md))

[^5]: **Building Modern Language Frontends with MLIR: Lessons from Mojo's Compile-Time Meta-Programming:** Chris Lattner and Billy Zhu, 2025 US LLVM Developers' Meeting. Details how Mojo maps parametric polymorphism and compile-time metaprogramming directly onto MLIR attributes. ([Slides](https://llvm.org/devmtg/2025-10/slides/technical_talks/lattner_zhu.pdf), [Video](https://www.youtube.com/watch?v=5RpOF-F0Gps))

[^6]: **Mojo Compile-time Interpreter in MLIR:** Weiwei Chen, 2026 EuroLLVM Developers' Meeting. Covers the bytecode interpreter architecture, emulated virtual memory for compile-time allocations, and constant materialization into runtime IR. ([Slides](https://llvm.org/devmtg/2026-04/slides/quick_talk/quick_talk_chen.pdf))

[^7]: **Mojo release notes, 0.25.7 through 1.3.0, and Mojo Manual: Parameterization:** The release notes date each syntax change: `comptime` as a synonym for `alias` (0.25.7, November 20, 2025), `alias` warnings (0.26.1, January 29, 2026), `fn` deprecated and `comptime if`/`comptime for` added (0.26.2, March 19, 2026), `fn` an error (1.0.0b2, June 18, 2026), `read` renamed `imm` and `Pointer` unified with `UnsafePointer` (1.0.0), `fn`, `alias`, `read`, and `ImmutOrigin` removed (1.1.0, September 17, 2026), `match` added (1.2.0, October 22, 2026), and `enum`/`union` declarations plus the removal of the `UnsafePointer` alias (1.3.0, December 17, 2026). The 1.1.0 notes also describe async support as unfinished. ([Release notes](https://github.com/modular/modular/tree/714b33fbefb3be23a5c9d3f26df436b2ac987225/Mojo/docs/site/releases), [Parameterization](https://mojolang.org/docs/manual/parameters/))

[^8]: **Mojo Manual: Introduction to ownership:** Official guide to value semantics, the six argument conventions (`imm`, `mut`, `var`, `ref`, `out`, `deinit`), and ownership transfer with the `^` operator. ([Link](https://mojolang.org/docs/manual/values/))

[^9]: **Mojo Manual: Lifetimes, origins, and references:** Official documentation for `Origin`, `MutOrigin`, `ImmOrigin`, `origin_of()`, untracked origins, and compiler lifetime checking. ([Link](https://mojolang.org/docs/manual/values/lifetimes/))

[^10]: **Mojo Manual: Intro to pointers:** Official guide to the `Pointer` type, its `Origin` parameterization, and its `AddressSpace` parameter. ([Link](https://mojolang.org/docs/manual/pointers/))

[^11]: **Mojo Manual: Automatic value destruction:** Official specification of Mojo's As-Soon-As-Possible (ASAP) destruction policy, last-use liveness, `__deinit__(deinit self)`, and explicit lifetime extension with `_ = value` for lock guards and untracked pointers. ([Link](https://mojolang.org/docs/manual/lifecycle/death/))

[^12]: **Mojo Manual: Requiring explicit destruction:** Official documentation for linear types using `not Deinitable` and named `deinit self` consumption methods. ([Link](https://mojolang.org/docs/manual/lifecycle/explicit-destroy/))

[^13]: **Mojo's Vision and Roadmap:** Official Modular documents outlining Mojo's design goals. The Roadmap's Phase 3 (dynamic object-oriented programming, marked not started) says Mojo may or may not evolve into a full superset of Python, and it lists access control as not started. ([Vision](https://mojolang.org/project/vision/), [Roadmap](https://mojolang.org/project/roadmap/))

[^14]: **Mojo Manual: Python interoperability:** Official reference for `PythonObject`, `Python.import_module()`, and building CPython extension modules with `PythonModuleBuilder`, `@export`, `abi(.c)`, `Int(py=...)`, and `abort()`. ([Python interoperability](https://mojolang.org/docs/manual/python/), [Calling Mojo from Python](https://mojolang.org/docs/manual/python/mojo-from-python/))

[^15]: **MAX: Build custom ops for GPUs, and the MAX 26.5 and 26.8 release notes:** The guide registers Mojo kernels with `@extensibility.register` and tensor-trait arguments (`Some[Input & Tensor]`, `Some[Output & Tensor]`), and explains that ops with a static `elementwise()` method can fuse while `execute()` ops run as their own kernels. MAX 26.5 removed the `compiler` package. MAX 26.8 removed `LayoutTensor` and stopped accepting `ManagedTensorSlice` arguments in `execute()`. ([Guide](https://max.modular.com/develop/build-custom-ops/), [26.5 notes](https://github.com/modular/modular/blob/714b33fbefb3be23a5c9d3f26df436b2ac987225/max/docs/site/releases/v26.5.md), [26.8 notes](https://github.com/modular/modular/blob/714b33fbefb3be23a5c9d3f26df436b2ac987225/max/docs/site/releases/v26.8.md))

[^16]: **Triton issue #6206, "Performance Regression of Memory-bound MMA+Scale Kernels":** Reports a reproducer slowing from about 28.5 µs to 43.5 µs after three commits that changed layout propagation and shared-memory allocation. ([Link](https://github.com/triton-lang/triton/issues/6206))

[^17]: **MAX: GPU programming fundamentals and GPU memory hierarchy:** Official guides covering `DeviceContext`, `enqueue_function`, multi-GPU `device_id` and `api` selection, `AddressSpace` values including `shared_cluster` and `buffer_resource`, shared-memory `stack_allocation`, and the `shared_tile_transpose.mojo` example. ([Fundamentals](https://max.modular.com/gpu/fundamentals/), [Tutorial](https://max.modular.com/gpu/intro-tutorial/), [Memory](https://max.modular.com/gpu/memory/), [shared_tile_transpose.mojo](https://github.com/modular/modular/blob/714b33fbefb3be23a5c9d3f26df436b2ac987225/max/docs/site/code/gpu/memory/shared_tile_transpose.mojo))

[^18]: **Matrix Multiplication on Blackwell: Part 1 - Introduction:** Modular engineering series detailing custom Mojo GEMM kernels on NVIDIA Blackwell (`sm_100`) using TMA, `tcgen05` tensor core instructions, and 256 KB of on-chip TMEM. ([Link](https://www.modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-1-introduction))

[^19]: **The Path to Mojo 1.0:** Modular roadmap post establishing Phase 1 kernel-programming goals for 1.0 and deferring features such as async concurrency, access control, and pattern matching to post-1.0 versions. ([Link](https://www.modular.com/blog/the-path-to-mojo-1-0))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon, Claude Opus 5.5). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above.*
