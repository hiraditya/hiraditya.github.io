---
title: "Nothing in the Compiler Stack Is Disappearing"
date: 2026-12-22 09:30:00 -0800
categories: [Systems, Compilers]
tags: [compilers, llvm, formal-verification, z3, lean, llm, assembly, language-design, determinism]
mermaid: true
math: true
---

{% include katex.html %}

Here is a one-line C function that divides an unsigned 64-bit integer by seven:

```c
#include <stdint.h>

uint64_t div7(uint64_t x) {
    return x / 7;
}
```

Compile that with Clang 22.1.4 at `-O2 -S` targeting `arm64-apple-darwin`. Hardware integer division (`udiv`) has high latency and low throughput compared to multiplication, so LLVM's `TargetLowering::BuildUDIV` replaces the division with Torbjörn Granlund and Peter L. Montgomery's closed-form magic multiplier (`0x2492492492492493`),[^1] an upper-half 64×64 widening multiply (`umulh`), and three shifts and adds:

```assembly
_div7:
    mov     x8, #9363                   ; 1. Materialize 0x2492492492492493.
    movk    x8, #37449, lsl #16
    movk    x8, #18724, lsl #32
    movk    x8, #9362, lsl #48
    umulh   x8, x0, x8                  ; 2. hi = (x * M) >> 64.
    sub     x9, x0, x8                  ; 3. Fixup shift-add sequence avoiding 65-bit overflow.
    add     x8, x8, x9, lsr #1
    lsr     x0, x8, #2
    ret
```

Clang lowers that function in well under a millisecond.

Now test an architecture that keeps getting pitched on social media and conference stages: skip the compiler, let an AI model emit optimized assembly directly from source code or English prose, and stick an automated formal verifier in the build loop to guarantee the assembly matches the spec.

Translate Clang's four-instruction `div7` lowering into eight lines of SMT-LIB2 bit-vector logic (`QF_BV`) and hand it to **Z3 4.15.4** on the exact same Apple Silicon Mac, scaling the register width `N` from 8 bits toward 64 bits:

```lisp
(set-logic QF_BV)
(declare-const x (_ BitVec 64))
(define-fun x2 () (_ BitVec 128) ((_ zero_extend 64) x))
(define-fun hi () (_ BitVec 64) ((_ extract 127 64) (bvmul x2 #x00000000000000002492492492492493)))
(define-fun q  () (_ BitVec 64) (bvlshr (bvadd hi (bvlshr (bvsub x hi) #x0000000000000001)) #x0000000000000002))
(assert (distinct q (bvudiv x #x0000000000000007)))
(check-sat)
```

Run `z3 -in -T:5` (a five-second timeout per query) across increasing bit widths, alongside the even simpler textbook Euclidean division identity `(x / d) * d + (x % d) == x` for any non-zero `d`:

| Bit width `N` | Granlund-Montgomery `x / 7` in Z3 4.15.4 | Symbolic `(x / d) * d + (x % d) == x` in Z3 4.15.4 |
| --- | --- | --- |
| `8-bit` | `unsat` in **32.6 ms** | `unsat` in **131.2 ms** |
| `10-bit` | `unsat` in **39.5 ms** | `unsat` in **856.1 ms** |
| `12-bit` | `unsat` in **143.0 ms** | **Timeout (> 5,000 ms)** |
| `14-bit` | `unsat` in **573.3 ms** | **Timeout (> 5,000 ms)** |
| `16-bit` | `unsat` in **3,882.1 ms** | **Timeout (> 5,000 ms)** |
| `18-bit` | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** |
| `64-bit` | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** |

Every two extra bits of register width multiply Z3's runtime by roughly 4x to 6x. To decide non-linear bit-vector multiplication and division, the SMT solver has to bit-blast the 2N-bit multiplier and divider into large networks of Boolean XOR and carry gates and feed the resulting CNF formula to a CDCL SAT solver. On a one-line function with zero loops, zero memory accesses, and zero floating-point operations, per-compile SMT verification hits an exponential wall at **18 bits**. That is still 46 bits shy of a single 64-bit general-purpose register.

Clang emitted the right 64-bit instructions in microseconds for one reason: Granlund and Montgomery proved the number-theoretic bounds *once* on paper in 1994, and compiler engineers encoded their constructive closed-form formula directly into C++. Every compilation since has amortized that one-time proof at `O(1)` cost.

Over the past year, four overlapping predictions have dominated conversations around AI and systems software:

1. **Formal verification will swallow software engineering**, because models can now grind out Lean, Verus, and Dafny proofs cheaply.[^2]
2. **Programming languages will fade into legacy artifacts** (or freeze permanently around today's popular syntax), replaced by natural-language prompts fed straight into models.[^3]
3. **Compilers themselves will disappear**, because models will translate intent or high-level code straight into raw machine binaries.[^4]
4. **Handwritten assembly will either take over via AI kernel synthesis or vanish completely.**

My position is simple: **nothing in this stack is disappearing, and none of these verticals is going to swallow the others.**

Each layer of the modern compilation stack (legacy and domain-specific source languages, fast decidable type checkers, heavy proof assistants, multi-tier optimizing compilers, and handwritten assembly kernels) evolved to survive a hard physical constraint that its neighbors handle poorly. AI changes the marginal authoring cost of moving between layers. It does not repeal computational complexity, quantized floating-point non-determinism, or operating-system ABI contracts. The relative share of each vertical will shift by a few percentage points at the edges, and the overall portfolio five years from now will look remarkably close to the one running production today.

```mermaid
flowchart TD
    subgraph INTENT["1. Human & Agent Intent (Stochastic)"]
        I1["Natural language specs & LLM synthesis<br/>High expressiveness, zero determinism"]
    end

    subgraph LANG["2. Source Languages & Fast Type Checkers (Decidable, ms-scale)"]
        S1["Legacy languages (C, C++, Python)<br/>Carry deployed bug & timing parity"]
        S2["Typed systems languages (Rust, TS, Swift)<br/>Sub-second decidable formal oracles"]
        S3["Hardware & proof DSLs (Triton, CuTe, Lean, Vx)<br/>Expose placement, tiles & specs"]
    end

    subgraph PROOF["3. Heavy Formal Verification (Selective 1-3% Slice)"]
        P1["Lean 4 / Verus / Dafny / Alive2 + Z3<br/>Total soundness, bounded by solver & spec cost"]
    end

    subgraph COMP["4. Multi-Tier Deterministic Compilers (99% Backbone)"]
        C1["MLIR / LLVM IR / XLA<br/>Amortized proofs, SSA, regalloc, CFI, ABI relocations"]
    end

    subgraph ASM["5. Bespoke Assembly & PTX Leaves (Top 1% Hot Loops)"]
        A1["glibc SIMD .S, dav1d AVX/NEON, FlashAttention WGMMA PTX<br/>Last-mile silicon saturation inside compiler binaries"]
    end

    I1 --> S1 & S2 & S3
    S2 & S3 -.->|"Critical kernels & passes only"| P1
    S1 & S2 & S3 --> C1
    P1 --> C1
    C1 -->|"99% of instructions & all ABI glue"| BIN["Deterministic Production Binary"]
    A1 -->|"Linked into hot leaf symbols"| BIN
```

## Compilers already run formal methods, inside a strict compute budget

In December 2025, Martin Kleppmann argued that AI will bring formal verification into the mainstream because models eliminate the manual drudgery of writing proof scripts while proof kernels prevent models from hallucinating invalid arguments.[^2]

Half of that thesis is dead right. I argued the exact same oracle property from the compiler side in [A Type System Is a Search Oracle]({% post_url 2026-09-01-a-type-system-is-a-search-oracle %}): when an evaluation kernel is sound and total (like Lean 4's kernel), brute-force candidate sampling becomes a valid engineering algorithm. A model cannot bluff a proof kernel the way it bluffs a unit-test suite.

Where the hype goes off the rails is treating "formal verification" as an all-or-nothing novelty arriving from outside compilers, while ignoring **compile-time and CI compute budgets**.

Compilers have been running formal verification on every build for forty years. A static type checker *is* a formal theorem prover. When `rustc` accepts a crate without `unsafe`, it has constructed a machine-checked formal proof over an affine region calculus that no safe execution trace contains a data race, dangling reference, or uninitialized read. When LLVM verifies SSA dominance ([Sequence Points Are About Dominance]({% post_url 2026-10-16-sequence-points-are-about-dominance %})) or runs abstract interpretation over a monotone dataflow lattice ([Lattice Theory for Compiler Engineers]({% post_url 2026-06-24-lattice-theory-compiler-engineers %})), it is proving universal properties over all runtime inputs rather than testing a handful of examples.

The difference between `rustc`'s borrow checker and Z3 or Lean is not mathematical rigor. It is **where the language designer drew the decidability cliff**.

Write a benchmark file containing **200 distinct Rust functions** (`1,800` lines of source), each accepting a shared slice `&'a [u64]` and a mutable output slice `&'a mut [u64]`, dividing every element by `7`, and accumulating a wrapping sum. Run `rustc 1.95.0` on that file on the same Apple Silicon Mac where Z3 just timed out on a single 18-bit `x / 7` proof:

```text
200 Rust functions (1,800 LoC), type + borrow check (--emit=metadata): 197.5 ms  (0.99 ms / fn)
200 Rust functions (1,800 LoC), full LLVM -O machine-code emission:    505.5 ms  (2.53 ms / fn)
```

Under one millisecond per function to prove memory and concurrency safety across 200 functions, and 2.5 milliseconds per function to emit optimized 64-bit AArch64 object code. That speed is not an accident. Programming-language type systems restrict what you can state so that checking stays near-linear (`O(N)` to small-polynomial in AST and CFG size).

Step outside those restricted logics into full functional correctness via SMT solvers (`Verus`, `Dafny`, `Alive2`) or interactive dependent type theory (`Lean 4`, `Rocq`), and production hits three walls immediately:

1. **Solver complexity cliffs in CI.** Quantifier-free bit-vector satisfiability (`QF_BV`) is NP-complete. Add quantifiers over arrays or unbounded heap invariants and you climb into PSPACE and NEXPTIME, or undecidability. Look at **Alive2**, the bounded translation-validation tool we actually use in the LLVM community to verify LLVM IR optimizations with Z3.[^5] Alive2 is indispensable for catching subtle `poison` and `undef` miscompilations in `InstCombine`. It also has to enforce a **60-second timeout and 1 GiB RAM limit per Z3 query**, routinely times out on wide integer multiplications, floating-point bitcasts, and loops, and Lopes et al. showed that multiplying the Z3 timeout 5x (from one minute to five minutes) resolves fewer than 5% more functions because stuck queries sit on exponential bit-blasting cliffs.[^5] Running Z3 for minutes per translation unit works great in an overnight compiler-fuzzing farm. Put it on the critical path of a 30-million-line enterprise monorepo executing 80,000 incremental CI builds a day, and your build cluster melts.
2. **Proof-maintenance brittleness under churn.** The seL4 microkernel (`~10,000` lines of C) required roughly `200,000` to `500,000` lines of Isabelle/HOL proof, a roughly 50:1 proof-to-code footprint whose machine re-checking alone burns substantial CPU time whenever internal invariants shift.[^6] Even if an LLM generates those 50 lines of auxiliary loop-invariant lemmas for free, every agent iteration still has to run the Lean kernel or Z3 dozens of times per edit, turning a two-second incremental rebuild into twenty minutes of proof-search compute.
3. **The specification becomes as complex as the program.** Even CompCert, Xavier Leroy's landmark formally verified C compiler in Coq,[^7] did *not* run a theorem prover during user builds. It proved its passes *once* offline, extracted deterministic OCaml, and deliberately skipped aggressive high-complexity passes like general autovectorization and polyhedral loop fusion because specifying and proving every optimization heuristic carries steep diminishing returns. Worse, for 90% of messy systems software (HTTP middleboxes, UI layout, retry orchestration, hardware workarounds), there is no compact mathematical theorem like "output is a sorted permutation of input." Writing a complete formal specification of `libcurl`'s real-world HTTP/1.1 quirk handling is literally writing `libcurl` a second time in Lean.

So formal verification is not going to take over the whole codebase, and it is not going to stay an academic toy either. We will deploy heavy Lean, Verus, and Z3 proofs selectively where the state space is compact and a single bug corrupts persistent state or breaks security isolation: lock-free ring buffers, B-tree split logic, consensus protocols, cryptographic field arithmetic, and compiler peephole passes. For the other 97% of production lines, fast decidable compiler type systems remain the highest-leverage formal engine ever shipped, precisely because they finish before you lift your finger off the return key.

## English has no SHA-256, and quantized inference is not a compiler

The second popular claim goes further: why keep formal programming languages around at all when natural language ("English as the hottest new programming language"[^3]) can describe what we want and a frontier model can execute or regenerate the system directly?

Try running an operating system, a financial ledger, or a compiler build pipeline on that premise for one afternoon, and you rediscover why humanity spent seventy years inventing formal programming notations in the first place. **We did not invent programming languages because computers couldn't parse English. We invented programming languages so a specification would lower deterministically to the exact same state machine every single time.**

Take a ten-line C checksum function and compile it ten times in a row with Clang 22.1.4 (`clang -O2 -x c - -c -o -`):

```text
10x Clang 22.1.4 -O2 builds: avg = 73.44 ms | unique SHA-256 digests = 1 (1ded08addfa6ee6b...)
```

Ten runs, `73 ms` each, zero variance down to the last Mach-O byte, burning a tiny fraction of a watt-hour on a laptop core. Give two build servers in Tokyo and Frankfurt the pinned compiler binary and the same commit hash, and both produce bit-identical `.o` files. When a production crash wakes you up three months later, `git bisect` isolates the exact five-line AST diff that introduced the defect.

An LLM serving cluster possesses **zero** of those properties, even if you pin `temperature = 0.0` and fix the random seed.

I walked through the hardware mechanics of why in [The Illusion of Determinism in Disaggregated Inference]({% post_url 2026-08-25-the-illusion-of-determinism-in-disaggregated-inference %}). Production LLM inference runs over dynamic continuous-batching schedulers, quantized weights and activations (FP8, INT4, MXFP4), and shape-specialized Tensor Core kernels. If your prompt hits the prefix cache on Tuesday morning with `15` uncached suffix tokens (`GEMM M = 15`) and misses the prefix cache on Tuesday afternoon (`GEMM M = 31`), cuBLAS or Tensile selects a different block tile shape and a different warp-level `K`-dimension reduction tree. Because IEEE floating-point addition is non-associative (`(a + b) + c != a + (b + c)`), that tile change shifts Layer 0 activations by `1 ULP`. Threaded through thirty-plus transformer layers of global `RMSNorm` division and exponential `Softmax` stretching, `1 ULP` grows into an order-one logit shift that **flips `argmax` to a different token**.

Put a stochastic, quantized, batch-sensitive neural network in place of a deterministic language and compiler, and you lose reproducibility at the root. Worse, component error probabilities multiply. Suppose an English-to-execution model translates each individual module requirement with `99.5%` fidelity, an optimistic number given that English prose routinely omits integer overflow rules, character signedness, memory ordering, and timeout backpressure. Across a modest 500-module service:

$$0.995^{500} \approx 0.0816$$

You have an **8.2% chance** of generating a clean binary on any full regeneration, and every prompt edit risks silently perturbing three unrelated behaviors elsewhere in the binary that have no textual diff to audit. A programming language acts as a **ratchet**: you use stochastic human thinking (and stochastic AI assistance) *once* to crystallize ambiguous intent into a compact, reviewable, deterministic source file, and from that moment forward every build, audit, and deployment is exact.

That ratchet also explains why **neither old programming languages die nor new programming languages stop appearing**:

- **Old languages persist because deployed state locks them in.** As I argued last week in [A Rewrite Without Bug Parity Is an Outage]({% post_url 2026-12-13-a-rewrite-without-bug-parity-is-an-outage %}), decades-old C, C++, Python, Java, and SQL codebases carry undocumented bug-for-bug and latency contracts that downstream infrastructure leans on. In David Tolnay's eight-year Meta source-control dataset, C++ and Python remained enormous, steady pillars of daily engineering even after agentic coding arrived in Q1 2026, while statically checked languages (`Rust`, `TypeScript`, `Swift`, `Go`) took the sharpest growth inflection because their compilers give coding agents fast, deterministic error feedback.[^8]
- **New languages keep emerging because hardware keeps breaking old abstract machines.** Whenever silicon introduces an execution resource C's flat single-threaded abstract machine cannot express (GPU warp-group collectives, explicit SRAM-versus-HBM tensor placement, neural-engine tiles, or proof obligations), engineers invent new languages and DSLs to name those facts directly in source text ([The World Would Be a Better Place Had Compiler Engineers Stepped Up]({% post_url 2026-09-28-had-compiler-engineers-stepped-up %}), [Types Without Places, Places Without Types]({% post_url 2026-11-04-types-without-places %})). `Triton`, `CuTe` DSLs, `Slang`, `Mojo`, `WGSL`, `Lean 4`, and `Vx` all grew *during* the LLM wave. And the popular claim that models freeze language innovation for lack of pretraining tokens has already failed empirically: in the Idris feedback benchmark (`39%` zero-shot jumping to `96%` once compiler diagnostics entered the agent loop), a clear compiler diagnostic channel beat pretraining corpus size.[^8]

## A compiler is an abstraction engine, not an inconvenient middleman

The boldest prediction in the current cycle came from an xAI all-hands in early 2026, where Elon Musk argued that high-level source code and compilers are an obsolete intermediate step and that AI models will soon output raw, optimized machine binaries directly from prompts.[^4]

Anyone who has actually worked inside a production compiler backend immediately recognizes the category mistake behind that claim. **People who propose bypassing the compiler imagine "machine code" is a twelve-instruction arithmetic loop.**

Let's look at what a production compiler actually emits for eleven lines of completely ordinary C++:

```cpp
struct Guard {
    int fd;
    ~Guard();
};
int step(int x);

int process(int fd, const int *buf, int n) {
    Guard g{fd};
    int acc = 0;
    for (int i = 0; i < n; i++) {
        acc += step(buf[i]);
    }
    return acc;
}
```

Compile `process` with `clang++ 22.1.4 -O2 -S` on macOS arm64. Clang finishes in `68 ms` and emits **80 lines** of assembly and binary table directives. Only **five** of those lines are the inner loop (`ldr`, `bl`, `add`, `subs`, `b.ne`). Look at what the remaining 75 lines are doing:

```assembly
__Z7processiPKii:
Lfunc_begin0:
    .cfi_startproc
    .cfi_personality 155, ___gxx_personality_v0
    .cfi_lsda 16, Lexception0
    sub     sp, sp, #64
    stp     x22, x21, [sp, #16]         ; 1. Save AAPCS64 callee-saved registers & 16B align sp.
    stp     x20, x19, [sp, #32]
    stp     x29, x30, [sp, #48]
    add     x29, sp, #48
    .cfi_def_cfa w29, 16                ; 2. 11 DWARF CFI unwind state-machine transitions.
    .cfi_offset w30, -8
    .cfi_offset w29, -16
    ...
LBB0_2:
    ldr     w0, [x20], #4
Ltmp0:
    bl      __Z4stepi                   ; 3. Exception-range labels bracketing the call site.
Ltmp1:
    add     w19, w0, w19
    subs    x21, x21, #1
    b.ne    LBB0_2
    ...
LBB0_6:
Ltmp2:                                  ; 4. Exceptional cleanup landing pad for Guard::~Guard().
    mov     x19, x0
    add     x0, sp, #12
    bl      __ZN5GuardD1Ev
    mov     x0, x19
    bl      __Unwind_Resume
Lfunc_end0:
    .cfi_endproc
    .section __TEXT,__gcc_except_tab
GCC_except_table0:
Lexception0:                            ; 5. 15 lines of ULEB128 LSDA call-site range tables.
    .byte   255
    .byte   255
    .byte   1
    .uleb128 Lcst_end0-Lcst_begin0
Lcst_begin0:
    .uleb128 Ltmp0-Lfunc_begin0         ;    Exact byte offset [Ltmp0, Ltmp1) -> jump Ltmp2.
    .uleb128 Ltmp1-Ltmp0
    .uleb128 Ltmp2-Lfunc_begin0
    .byte   0
```

Read items 1 through 5 carefully. To link and run safely inside a real operating system process alongside `libc`, debuggers, profilers, and third-party shared libraries, a binary has to obey dozens of rigid, bit-exact contracts simultaneously:

- **Platform calling conventions and stack invariants** (AAPCS64 and System V AMD64 register partitioning, 16-byte `sp` alignment at call boundaries, red-zone rules, pointer authentication `PAC`/`BTI` sequences).
- **DWARF `.eh_frame` Call Frame Information (`.cfi_*`)** encoding a compact bytecode program that tells the stack unwinder and `perf`/Instruments profiler how to recover every caller register at every single program-counter address.
- **ULEB128-encoded Language-Specific Data Area (`__gcc_except_tab`) tables** mapping exact PC byte intervals (`[Ltmp0, Ltmp1)`) to destructor landing pads (`Guard::~Guard()`, equivalent to Rust `Drop` during `panic` unwinding).
- **Position-independent relocations** (`@PAGE` / `@GOTPAGEOFF` on Mach-O, `R_X86_64_GOTPCRELX` and TLS `TPOFF` on ELF) so the dynamic linker (`dyld` or `ld.so`) can slide ASLR pages and bind symbols across shared objects.

Hallucinate a single `-16` instead of `-24` in `.cfi_offset`, or miscount one byte offset inside the ULEB128 call-site table, and **every happy-path benchmark and unit test passes 100%**. Three weeks later, one transient network error triggers stack unwinding in production, `_Unwind_RaiseException` restores a corrupted frame pointer, and your service dies with `SIGSEGV`.

Production compilers like Clang/LLVM, `rustc`, GCC, MLIR, and XLA are large, battle-tested **abstraction and factoring engines**. Instead of solving `M` source languages times `N` hardware ISAs from scratch (`M × N`), progressive lowering factors the problem into `M + N` composable intermediate representations, keeping each pass where its structural facts still exist ([An Optimization Belongs Where Its Facts Live]({% post_url 2026-10-21-an-optimization-belongs-where-its-facts-live %})). SSA construction via dominance frontiers, graph-coloring and linear-scan register allocation, alias analysis, instruction selection, hazard scheduling, and relocation emission are fast, deterministic polynomial algorithms refined over five decades. Burning megajoules of GPU tensor-core inference to make a transformer probabilistically re-invent Chaitin-Briggs register allocation and ULEB128 unwind tables on every build makes zero engineering or economic sense.

## Where direct assembly actually wins, and always did

Rejecting "delete the compiler" does not mean compilers produce optimal machine code everywhere. They don't, and systems engineers have never pretended they do.

Take a seven-line C `strcmp` implementation and ask Clang 22.1.4 to vectorize it at `-O3 -fno-builtin -Rpass-missed=loop-vectorize`:

```c
int my_strcmp(const char *a, const char *b) {
    while (*a && (*a == *b)) {
        a++;
        b++;
    }
    return *(const unsigned char *)a - *(const unsigned char *)b;
}
```

Clang refuses to vectorize the loop and emits a one-byte-at-a-time scalar `ldrb` scan:

```assembly
; remark: loop not vectorized [-Rpass-missed=loop-vectorize]
LBB0_2:
    ldrb    w10, [x1]                   ; 1. Load one byte from b.
    cmp     w8, w10
    b.ne    LBB0_4
    add     x1, x1, #1
    ldrb    w8, [x9], #1                ; 2. Load one byte from a and branch.
    cbnz    w8, LBB0_2
```

`LoopVectorize` bailed out for two sound compiler reasons. `ScalarEvolution` cannot compute a trip count before reading the bytes, and in the ISO C abstract machine, reading 16 or 32 bytes past a terminating `\0` is out-of-bounds undefined behavior that could cross a 4 KiB MMU guard page and fault. Because ISO C has no notion of 4 KiB hardware pages, a standard-conforming C pass cannot synthesize the `(addr & 4095) <= 4080` page-offset guard that makes wide SIMD string scans safe on silicon.

Whenever an inner loop sits on the critical path of billions of CPU cycles or thousands of GPUs, and exploits hardware geometry that source languages and generic IRs cannot express cleanly, **we bypass the compiler's code generator for that specific leaf function and write assembly.** We have been doing that continuously since the 1970s:

1. **`libc` memory and string primitives.** Open `glibc`'s `sysdeps/x86_64/multiarch/` (`memcpy-vec-unaligned-erms.S`, `strcmp-avx2.S`, `strlen-evex.S`) or Apple's `libsystem_platform.dylib`.[^9] Those routines are hundreds of lines of handwritten x86-64 and AArch64 assembly managing 4 KiB page-cross hazards, Arm MTE 16-byte tag-granule alignment ([A Language Spec Has No Threat Model]({% post_url 2026-12-02-a-language-spec-has-no-threat-model %})), peeled unaligned AVX-512/NEON vector loads, `rep movsb` (ERMS) size thresholds, and non-temporal cache-bypassing stores (`vmovntdq`).
2. **Video codecs and constant-time cryptography.** VideoLAN's `dav1d` AV1 decoder contains over **150,000 lines of handwritten x86 AVX2/AVX-512 and Arm NEON assembly** (more handwritten assembly than all of FFmpeg combined) because generic compiler autovectorizers still miss 2x to 4x speedups on Wiener filters, inverse transforms, and intra-prediction loops.[^10] BoringSSL and OpenSSL maintain dedicated assembly generators (`perlasm`) for AES-GCM, SHA-256, and elliptic-curve primitives both for throughput and to prevent C optimizers from turning constant-time bitmasks back into secret-dependent branches.
3. **AI accelerator kernels.** On NVIDIA Hopper (`sm_90`) and Blackwell (`sm_100`), high-level C++ loops compiled with `nvcc` cannot come close to saturating Tensor Cores on attention or low-bit quantized GEMMs. **FlashAttention-3** drops directly into inline PTX and CUTLASS/CuTe primitives (`wgmma.mma_async.sync.aligned`, Tensor Memory Accelerator bulk async transfers, hardware `mbarrier` phase tracking, and explicit warp-group register reallocation `setmaxnreg`) to overlap asynchronous HBM-to-SMEM copies, `WGMMA` matrix multiplies, and `exp2` softmax rescaling across warp-specialized producer and consumer warps.[^11]

This narrow, high-value leaf layer is the exact place where AI-generated assembly and PTX synthesis *does* pay off.

Think about why the economics flip completely on a 150-instruction `WGMMA` attention epilogue or an AVX-512 quantized dequantizer compared to a 500,000-line application binary:

- **Zero ABI glue inside the tile.** The kernel leaf has a flat C ABI boundary (`extern "C"` pointer + strides), no C++ exception landing pads, no dynamic relocations, and fixed tile shapes (`128×128×64`). The surrounding C++, Rust, or Python compiler toolchain still handles all linking, memory allocation, DWARF unwind tables, and host orchestration.
- **Bounded verification and direct hardware scoring.** Because a tile microkernel operates on fixed register blocks and bounded loop counts, you *can* afford 20 minutes of offline SMT equivalence checking, exhaustive FP/INT8 tile differential testing, and real hardware cycle-counter benchmarking inside an evolutionary search loop. That is the exact superoptimization niche STOKE and AlphaDev explored earlier, now accelerated by LLMs proposing candidate instruction schedules.
- **High runtime amortization.** Shaving 12% off a `vLLM` PagedAttention or FP8 MoE GEMM kernel running across 20,000 GPUs saves millions of dollars a year in cluster power and silicon, paying back hours of offline synthesis compute in a single afternoon.

So yes, we will see *more* machine-synthesized assembly and PTX microkernels in AI serving engines, codecs, compression libraries, and `libc`-class primitives over the next five years. That is not the death of compilers. That is the exact division of labor `glibc`, `dav1d`, BoringSSL, and CUTLASS have practiced for decades, with AI lowering the human labor barrier to writing the hot 1%.

## The distribution shifts at the margins; the layers stay

Put all five verticals side by side and look at why none of them can eat the rest:

| Stack layer | What it buys | The physical ceiling stopping total takeover | How AI actually shifts its share |
| --- | --- | --- | --- |
| **Natural language & LLM prompts** | Fast intent capture, exploratory scaffolding, boilerplate synthesis | Non-deterministic quantized inference, compounding error rates, un-auditable diffs | Grows as the human authoring front-end that emits *typed source code*, never replaces source or binaries |
| **Legacy & new programming languages** | Deterministic source of truth; legacy languages hold operational parity, new DSLs expose silicon facts | Rewriting legacy fleets breaks bug/timing parity; freezing languages blinds compilers to new hardware | Legacy C/C++/Python decay slowly; fast-oracle typed languages (`Rust`, `TS`) and hardware DSLs (`Triton`, `CuTe`, `Vx`) grow |
| **Fast compiler type & borrow checkers** | Sub-second formal proofs of memory, type, and alias invariants across millions of LoC | Expressiveness intentionally restricted to keep checking linear/polynomial (`~1 ms / fn`) | **Strongest winner**: cheap, deterministic compiler diagnostics steer agentic coding loops at CI scale |
| **Full formal verification (`Lean`, `Verus`, `Z3`)** | Total mathematical functional correctness over proven specs | NP/NEXPTIME solver timeouts (`18-bit` `div7` cliff), spec-writing bottleneck, CI compute cost | Expands from `~0.01%` academic/microkernel niches to `~1–3%` high-value state machines, crypto, and compiler passes |
| **Multi-tier compilers (`LLVM`, `MLIR`, `XLA`)** | `M + N` target lowering, amortized math proofs, SSA regalloc, DWARF CFI, ABI relocations in milliseconds | Generic heuristics leave 2x–4x on the table on exotic SIMD/Tensor-Core microkernels | Remains the **98–99% deterministic backbone** turning every language and verified module into linkable binaries |
| **Handwritten / synthesized assembly & PTX** | Peak last-mile silicon utilization (`glibc` SIMD, `dav1d`, FlashAttention `WGMMA`/TMA) | Unmaintainable at application scale; fragile across ISAs and ABI/unwinding boundaries | Expands slightly (say `0.3%` to `1%` of critical libraries) as AI + hardware-in-the-loop search cheapens hot-kernel tuning |

Every ten years, our industry convinces itself that a new tool is about to collapse the entire software stack into a single layer. Fourth-generation languages were going to kill general-purpose programming in the 1980s. UML and Model-Driven Architecture were going to kill source code in the 2000s. Tracing JITs were going to make ahead-of-time optimizing compilers irrelevant in the 2010s.

None of them killed the stack, because the stack was never an arbitrary historical accident. Each boundary sits on a real discontinuity in verification complexity, determinism, or hardware specialization. AI gives us better leverage inside every single one of those boxes: faster proof drafting in Lean and Verus, faster kernel exploration in PTX and AVX-512, and faster code iteration against `rustc` and Clang diagnostics. The shares at the margins will move a few points. Every layer stays on the board.

---

## References

[^1]: **Torbjörn Granlund and Peter L. Montgomery, *"Division by Invariant Integers using Multiplication,"* Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI), 1994.** Proves the closed-form N-bit magic-multiplier bounds and shift-add lowering implemented in LLVM's `TargetLowering::BuildUDIV` (and GCC's `expmed.cc`), amortizing integer-division strength reduction across every compilation in constant time. ([DOI: 10.1145/178243.178249](https://doi.org/10.1145/178243.178249), [Paper PDF](https://gmplib.org/~tege/divcnst-pldi94.pdf))

[^2]: **Martin Kleppmann, *"Prediction: AI will make formal verification go mainstream,"* December 8, 2025.** Argues that LLM proof synthesis paired with sound proof-assistant kernels (`Lean`, `Verus`, `Dafny`) lowers the human authoring barrier to formal verification while noting specification fidelity as the remaining human bottleneck. ([martin.kleppmann.com/2025/12/08/ai-formal-verification.html](https://martin.kleppmann.com/2025/12/08/ai-formal-verification.html))

[^3]: **Andrej Karpathy, *"The hottest new programming language is English,"* January 24, 2023.** Popularized the framing of natural-language prompts driving LLMs as a replacement or higher-level successor to traditional programming notations. ([x.com/karpathy/status/1617979122625712128](https://x.com/karpathy/status/1617979122625712128))

[^4]: **Chris Cummins et al., *"Meta Large Language Model Compiler: Foundation Models of Compiler Optimization,"* 2024 (`arXiv:2407.02524`), alongside Elon Musk's February 2026 xAI All-Hands Remarks on Direct-to-Binary AI Generation.** Explores training foundation models directly over LLVM IR and assembly representations, contrasted against public predictions that frontier models will bypass source languages and deterministic compilers altogether to emit raw machine executables from natural-language intent. ([arxiv.org/abs/2407.02524](https://arxiv.org/abs/2407.02524))

[^5]: **Nuno P. Lopes, Juneyoung Lee, Chung-Kil Hur, Zhengyang Liu, and John Regehr, *"Alive2: Bounded Translation Validation for LLVM,"* ACM SIGPLAN PLDI, 2021.** Details SMT-backed translation validation of LLVM IR passes using Z3 with a 60-second / 1 GiB per-query budget, documenting bit-vector multiplication/division bit-blasting cliffs and showing `< 5%` additional solved queries when scaling timeouts 5x from 1 minute to 5 minutes. ([DOI: 10.1145/3453483.3454030](https://doi.org/10.1145/3453483.3454030), [Paper PDF](https://web.ist.utl.pt/nuno.lopes/pubs/alive2-pldi21.pdf))

[^6]: **Gerwin Klein et al., *"seL4: Formal Verification of an OS Kernel,"* ACM SOSP, 2009, and Trustworthy Systems seL4 Verification Statistics.** Documents the `~8,700–10,000` lines of C versus `200,000–500,000+` lines of Isabelle/HOL proof script (`~50:1` proof-to-code ratio) and proof-maintenance engineering costs on evolving kernel invariants. ([sel4.systems/Info/FAQ/proof.pml](https://sel4.systems/Info/FAQ/proof.pml))

[^7]: **Xavier Leroy, *"Formal verification of a realistic compiler,"* Communications of the ACM, 52(7), 2009.** Describes the architecture of CompCert, proving compiler passes once offline in Coq and extracting deterministic OCaml code rather than invoking a theorem prover per user compilation, while deliberately scoping out complex mid-end loop/vectorization heuristics. ([xavierleroy.org/publi/compcert-CACM.pdf](https://xavierleroy.org/publi/compcert-CACM.pdf))

[^8]: **Zijian Li and Bhaskar Krishnamachari, *"Evaluating Large Language Models on Idris,"* 2025, and David Tolnay, *Language Adoption Inflection Under Agentic Coding at Meta (2018–2026)*, 2026.** Shows Idris synthesis climbing from `22/56` (`39%`) zero-shot to `54/56` (`96%`) with compiler error diagnostics in the loop, alongside Meta's Q1 2026 inflection toward statically checked languages (`Rust`, `TypeScript`, `Swift`, `Go`) while large `C++` and `Python` codebases remained flat and load-bearing. ([A Type System Is a Search Oracle]({% post_url 2026-09-01-a-type-system-is-a-search-oracle %}))

[^9]: **GNU C Library (`glibc`), `sysdeps/x86_64/multiarch/` (`memcpy-vec-unaligned-erms.S`, `strcmp-avx2.S`, `strlen-evex.S`) and `sysdeps/aarch64/multiarch/`.** Handwritten multi-architecture SIMD assembly implementations for foundational C memory and string primitives managing alignment, page boundaries, non-temporal stores, and hardware memory tagging. ([sourceware.org/git/glibc.git](https://sourceware.org/git/?p=glibc.git;a=tree;f=sysdeps/x86_64/multiarch))

[^10]: **VideoLAN `dav1d` AV1 Decoder Repository (`src/x86/*.asm`, `src/arm/64/*.S`) and Jean-Baptiste Kempf, *dav1d Assembly Architecture Notes*.** Over 150,000 lines of handwritten AVX2, AVX-512, SSSE3, and Arm NEON assembly kernels driving production software AV1 decoding performance far past C autovectorization. ([code.videolan.org/videolan/dav1d](https://code.videolan.org/videolan/dav1d))

[^11]: **Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao, *"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision,"* NeurIPS 2024 (`arXiv:2407.08608`).** Uses Hopper `WGMMA` (`wgmma.mma_async`), TMA bulk asynchronous tensor copies, hardware `mbarrier` synchronization, and warp-specialized PTX register allocation (`setmaxnreg`) to saturate GPU Tensor Cores beyond high-level CUDA C++ lowering. ([arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Carbon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above. All C, C++, Rust, assembly, and SMT-LIB2 benchmarks were compiled and measured locally on macOS arm64 using Homebrew Clang/LLVM 22.1.4, `rustc` 1.95.0, and Z3 4.15.4.*
