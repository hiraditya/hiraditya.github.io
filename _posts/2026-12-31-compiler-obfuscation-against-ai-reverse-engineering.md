---
title: "Compiler-Based Code and Binary Obfuscation Against AI Reverse Engineering"
date: 2026-12-31 21:00:00 -0800
categories: [Systems, Compilers]
tags: [compilers, llvm, obfuscation, mba, reverse-engineering, z3, security, binary-analysis]
mermaid: true
math: true
---

{% include katex.html %}

In [Shipping Secrets in the Post-AI Age: Confidential Computing, ZKPs, and Encrypted Execution]({% post_url 2026-12-31-protecting-secrets-in-the-post-ai-age-confidential-computing-and-zk %}), the clean architectural move was keeping untrusted silicon away from your secrets altogether. Put the model weights or pricing logic behind an attested server-side Trusted Execution Environment (TEE), and let hardware memory encryption lock out the host.

Sometimes you do not get a server.

If you ship an on-device inference engine, a desktop CAD kernel, baseband firmware, a mobile anti-fraud SDK, a game anti-cheat module, or a proprietary vendor compiler, execution happens on the customer's CPU at native latency. You cannot round-trip every frame or tile schedule to an enclave over the network. You cannot pay the $$10^{4}\times$$ to $$10^{6}\times$$ compute tax of Fully Homomorphic Encryption or zero-knowledge proofs on a local real-time binary. You have to hand the adversary native `x86-64` or `arm64` instructions and let their processor execute them.

For thirty years, engineering teams survived that constraint on human boredom. You ran `strip --strip-all`, XOR-masked a few `.rodata` strings, and bet that no competitor wanted to stare at forty thousand unnamed `sub_14008a3f0` functions in IDA Pro for six months.

That truce died between 2024 and 2026.

First, LLMs erased decompiler noise. **DeGPT** (Hu et al., NDSS 2024) wired a three-role LLM pipeline onto Ghidra output to recover meaningful variable names, structural simplifications, and verified C pseudocode.[^1] **LLM4Decompile** (Tan et al., 2024) fine-tuned open-weight models directly on assembly lifting and decompiler refinement, graded on re-compilability and re-executability.[^2] Then tool use closed the loop. Between 2025 and 2026, Model Context Protocol (MCP) bridges connected frontier reasoning models directly to live disassemblers: **GhidraMCP**,[^3] **IDA Pro MCP**,[^4] and **Binary Ninja MCP**.[^5]

Watch one of these agents attack a stripped commercial C++ shared library. It does not read instructions top to bottom. It scans imports and `.rodata` artifacts using the exact assertion and ABI archaeology techniques from [Hacking by Breaking: Five Strategies to Reverse Engineer Opaque Compilers]({% post_url 2026-10-28-hacking-by-breaking-compiler-frameworks %}), pulls decompiled C pseudocode over MCP, reconstructs struct layouts and vtables from pointer offsets, and renames dozens of functions in parallel. When it hits a naive XOR string decryptor or a block of dead arithmetic, it recognizes the idiom immediately, writes a twenty-line IDAPython script on the fly, patches the decoded strings into the database, and keeps crawling the call graph.

Security through stripping is finished. And we need to be honest about the theoretical ceiling on the other side: **Barak et al. proved in 2001 that general-purpose virtual black-box obfuscation is cryptographically impossible.**[^6] Any native code running on hardware owned by an attacker can eventually be reversed. Binary obfuscation buys attacker compute cost, automated-tool failure, and calendar time. It is economic deterrence, not cryptographic impossibility.

To actually raise that cost against LLMs paired with Ghidra, Hex-Rays, and symbolic solvers, obfuscation has to happen in the **compiler middle-end (LLVM IR)** after standard scalar optimization and before target code generation, then get reinforced at the machine and binary level.

## Why obfuscation belongs in the compiler middle-end

In 1997, Christian Collberg, Clark Thomborson, and Douglas Low organized obfuscation into four classes (layout, control, data, and preventative) graded along four axes: **potency** against human readers, **resilience** against automated deobfuscators, **stealth** in normal compiler output, and **cost**.[^7]

AI reverse-engineering agents drove layout potency to zero. Stripping symbols or mangling names slows a frontier LLM by fractions of a second. Every defense that still holds value targets **resilience** against structural decompilers, algebraic simplifiers, SMT solvers, and statistical ISA pattern matching.

Teams who try to build that resilience usually make the same mistake first: they write obfuscation macros in C or C++ source and compile at `-O2`. Don't do this. This is a trap.

An optimizing compiler is a fifty-year-old deobfuscation engine built to fold constants, delete unreachable paths, and canonicalize algebra ([A Language Spec Has No Threat Model]({% post_url 2026-12-02-a-language-spec-has-no-threat-model %})). Feed source-level obfuscation into `-O2` and you are paying Clang to strip your own protection.

Look at what **Homebrew Clang 22.1.4** (`arm64-apple-darwin`) emits at `-O2 -S -emit-llvm` for three common C obfuscation patterns:

```c
#include <stdint.h>

// 1. Naive compile-time XOR constant masking.
uint64_t xor_const_str(uint64_t x) {
    uint64_t k = 0x5555555555555555ULL;
    uint64_t enc = 0xdeadbeefcafebabeULL ^ k;
    return x ^ (enc ^ k);
}

// 2. Naive parity opaque predicate: consecutive LSBs cannot both be 1.
uint64_t opaque_parity(uint64_t x, uint64_t y) {
    if (((x & 1) * ((x + 1) & 1)) == 0) {
        return x + y;
    }
    return x ^ 0xdeadbeefULL;
}

// 3. Hand-written 5-term linear MBA for (x + y).
uint64_t mba_add_naive(uint64_t x, uint64_t y) {
    return 4 * (x | y) - 2 * (x & ~y) - 2 * (~x & y) - (x & y) + ~(x | y) + 1;
}
```

Here is the LLVM IR Clang 22.1.4 actually produces:

```llvm
define noundef i64 @xor_const_str(i64 noundef %0) local_unnamed_addr {
  ; 1. InstCombine folded (enc ^ k) back to plaintext 0xdeadbeefcafebabe.
  %2 = xor i64 %0, -2401053089206453570
  ret i64 %2
}

define noundef i64 @opaque_parity(i64 noundef %0, i64 noundef %1) local_unnamed_addr {
  ; 2. KnownBits proved the LSB product is always 0 and deleted the bogus path.
  %3 = add i64 %1, %0
  ret i64 %3
}

define noundef i64 @mba_add_naive(i64 noundef %0, i64 noundef %1) local_unnamed_addr {
  %3 = or i64 %1, %0
  %4 = shl i64 %3, 2
  %5 = xor i64 %1, %0
  %6 = mul i64 %5, -2
  ; 3. InstCombine collapsed -(x & y) - (x | y) straight into -(x + y).
  %7 = add i64 %1, %0
  %8 = sub i64 %6, %7
  %9 = add i64 %8, %4
  ret i64 %9
}
```

Clang gutted all three before codegen even began. `xor_const_str` folded straight back to plaintext `0xdeadbeefcafebabe`. `opaque_parity` proved the guard always holds via `KnownBits` and deleted the dead branch. Even on `mba_add_naive`, `InstCombine` recognized `~(x | y) + 1` as `-(x | y)` and collapsed `-(x & y) - (x | y)` into `-(x + y)`, re-materializing `%7 = add i64 %1, %0` right inside the IR.

Post-link binary rewriting fails from the opposite end. Once LLVM finishes register allocation and emits ELF or Mach-O bytes, you have lost SSA def-use graphs, exact jump-table bounds, C++ exception LSDA call-site offsets, and DWARF `.eh_frame` unwind state machines. Mutating machine bytes post-link without breaking PIE relocations, `arm64` branch ranges, stack unwinding, or code signing is fragile and architecture-specific.

Middle-end **LLVM IR obfuscation**, pioneered by **Obfuscator-LLVM (O-LLVM)** (Junod et al., SPRO 2015)[^8] and extended by **Hikari**,[^9] **Pluto**,[^10] and C-level frameworks like **Tigress**,[^11] lands in the exact structural sweet spot. You retain SSA form, dominance trees, and integer widths across C, C++, Rust, and Swift, and LLVM's backend still generates valid register allocation, ABI glue, and unwind tables for `x86-64` and `arm64`. Schedule the obfuscation passes **after** `-O2` scalar simplification (`InstCombine`, `GVN`, `SimplifyCFG`, `LICM`), partition hot versus sensitive functions, insert anti-DCE barriers, and hand the result to target lowering.

```mermaid
flowchart TD
    SRC["Source Code (C / C++ / Rust)"] --> FE["Frontend to LLVM IR"]
    FE --> OPT["Standard -O2 Scalar and Loop Opts (InstCombine, GVN, LICM)"]
    OPT --> PART["Selective Hot / Cold Partitioning (Attributes and PGO)"]

    PART -->|"Hot Numeric Kernels (Tier 0)"| TGT["Target Lowering (x86-64 / arm64 RegAlloc and CFI)"]
    PART -->|"Sensitive IP and Control Planes (Tiers 1 and 2)"| OBF

    subgraph OBF["Late Middle-End Obfuscation Passes"]
        P1["Control-Flow Flattening (Encoded State Dispatcher)"]
        P2["Non-Linear MBA Over Z/2^w Z"]
        P3["Opaque Predicates and Pointer-Aliasing Traps"]
        P4["Data-Flow and Constant Domain Encoding"]
        P5["Per-Build Randomized Bytecode VM Lowering"]
        P6["Anti-DCE Inline-Asm Opacity Barriers"]
        P1 --> P2 --> P3 --> P4 --> P5 --> P6
    end

    OBF --> TGT
    TGT --> BIN["Binary Hardening (Full RELRO, CFI, Integrity Checks, Packing)"]
```

The fork right after `-O2` is the architectural key. Global `-obfuscate-everything` flags destroy performance without raising security where it matters.

## Five compiler techniques that actually hurt LLMs and automated solvers

A compiler pass only earns its runtime cost if it degrades both halves of the modern reversing pipeline: the **LLM interpreting decompiled pseudocode** and the **automated simplifiers (`angr`, `Triton`, `D-810`, `SiMBA`, `GAMBA`, `msynth`)** attackers run before feeding code to the model.

### 1. Control-flow flattening and encoded state dispatchers

Decompilers like Ghidra and Hex-Rays reconstruct `if`, `while`, and `for` statements by building dominator trees and folding Single-Entry Single-Exit (SESE) regions. **Control-Flow Flattening (CFF)** destroys that dominance hierarchy.

In LLVM IR, a CFF pass collects every basic block except entry, assigns each block a randomized state ID, allocates a state variable `%state`, and hoists every block into a single `switch` inside an outer `while` dispatcher loop. Each conditional branch `br i1 %c, label %T, label %F` becomes a `select i1 %c, i32 %id_T, i32 %id_F` storing the next state and jumping back to the loop header. Because sibling `switch` arms no longer dominate one another, cross-block SSA values and `PHI` nodes get demoted to stack allocas first (`DemoteRegToStack` and `DemotePHIToStack`).

Every block is now dominated only by the dispatcher. Instead of a clean forty-line algorithm, Ghidra feeds the LLM a six-hundred-line `switch (state)` soup connected through stack slots. Context windows burn rapidly tracking non-local state writes across indirect jumps.

Now look at how attackers break it. **Plain O-LLVM flattening fell in 2014**, when Francis Gabriel at Quarkslab recovered flattened CFGs automatically with Miasm.[^12] Today, attackers run **angr** (Shoshitaishvili et al., IEEE S&P 2016),[^13] **Triton**,[^14] or **D-810** (eShard's IDA Pro plugin rewriting Hex-Rays microcode).[^15] When blocks end in plain constant assignments like `state = 0x7a3b1201`, D-810 or a short symbolic slicer evaluates each arm, records the target state ID, deletes the dispatcher, and restores the clean CFG in seconds.

Production compiler passes harden CFF in three ways:

1. **MBA-encoded state transitions.** Replace constant assignments with `next_state = MBA_Update(prev_state, cond, runtime_key)`. Static microcode unflattening in `D-810` fails when no block writes a constant case label.
2. **Opaque bogus dispatcher edges.** Mix infeasible branches guarded by opaque predicates into the state update so `angr` and `Triton` have to invoke Z3 on every arm and stall under path explosion.
3. **Cross-function flattening.** Merge private helper functions into a shared dispatcher and route calls through encoded function-pointer tables, breaking the clean function boundaries MCP agents rely on to chunk a binary into LLM prompts.

### 2. Mixed Boolean-Arithmetic over the modular ring

**Mixed Boolean-Arithmetic (MBA)** targets instruction-level semantics and SMT solvers directly.

Formalized by Yongxin Zhou, Alec Main, Yuan X. Gu, and Harold Johnson (WISA 2007)[^16] and analyzed in depth by Ninon Eyrolles (2017),[^17] MBA exploits the algebraic gap inside every CPU register. Hardware runs both the **modular ring** $$(\mathbb{Z}/2^{w}\mathbb{Z}, +, \times)$$ with bit-to-bit carries and the **Boolean algebra** $$(\{0, 1\}^{w}, \oplus, \land, \lor, \neg)$$ acting independently per bit lane. No simple distributive law connects them.

Start from the elementary ring-Boolean identities over $$\mathbb{Z}/2^{w}\mathbb{Z}$$:

$$x + y \equiv (x \oplus y) + 2(x \land y) \equiv 2(x \lor y) - (x \oplus y) \pmod{2^{w}}$$

Adding linear combinations of bitwise nullspace identities (like $$(x \lor y) - (x \oplus y) - (x \land y) = 0$$ and $$\neg u + u + 1 \equiv 0 \pmod{2^{w}}$$) generates multi-term **linear MBA** expressions valid for every bit width $$w \ge 1$$:

$$L(x, y) = 4(x \lor y) - 2(x \land \neg y) - 2(\neg x \land y) - (x \land y) + \neg(x \lor y) + 1 \equiv x + y \pmod{2^{w}}$$

Composing $$L(x, y)$$ with an invertible **affine bijection** $$p(z) = a z + b \pmod{2^{w}}$$ where $$\gcd(a, 2^{w}) = 1$$ (any odd $$a$$, with exact inverse $$p^{-1}(u) = a^{-1}(u - b) \pmod{2^{w}}$$) distributes wide odd multipliers across every term, hiding small coefficients (`1`, `2`, `4`).

Stepping into **non-linear polynomial MBA** breaks linearity altogether. By Ronald Rivest's theorem on permutation polynomials modulo $$2^{w}$$ (2001),[^18]

$$P(z) = a_{0} + a_{1} z + a_{2} z^{2} \pmod{2^{w}}$$

is a bijection on $$\mathbb{Z}/2^{w}\mathbb{Z}$$ if and only if $$a_{1}$$ is odd and $$a_{2}$$ is even. Setting $$a_{2} = 2^{\lceil w/2 \rceil}$$ makes $$a_{2}^{2} \equiv 0 \pmod{2^{w}}$$, giving an exact, compact quadratic inverse $$Q = P^{-1}$$:

$$r = a_{1}^{-1}(u - a_{0}) \pmod{2^{w}}, \qquad Q(u) = r - a_{1}^{-1} a_{2} r^{2} \pmod{2^{w}}$$

Substitute $$u = a_{0} + a_{1} z + a_{2} z^{2}$$: you get $$r = z + a_{1}^{-1} a_{2} z^{2}$$, and because $$a_{2}^{2} \equiv 0 \pmod{2^{w}}$$, every higher-order term in $$a_{2} r^{2}$$ vanishes identically, leaving $$Q(P(z)) \equiv z \pmod{2^{w}}$$.

Go one step further and build a **full-width non-linear product MBA** where every multiplication mixes all $$w$$ bits. Take three distinct linear MBA forms of $$x + y$$:

$$s_{1} = (x \oplus y) + 2(x \land y), \quad s_{2} = 2(x \lor y) - (x \oplus y), \quad s_{3} = (x \land \neg y) + (\neg x \land y) + 2(x \land y)$$

Because $$(x \lor y) - (x \oplus y) - (x \land y) = 0$$ holds with zero carries between disjoint bit masks, multiplying against $$s_{1}, s_{2}, s_{3}$$ yields an exact full-width quadratic identity across all bit widths $$w$$:

$$N(x, y) = s_{1} + s_{1}(x \lor y) - s_{2}(x \oplus y) - s_{3}(x \land y) \equiv x + y \pmod{2^{w}}$$

To measure how these four identities hit a real SMT solver, I tested them locally on an **Apple M4** using **Python 3.13.7** and **Z3 4.15.4** (`QF_BV`, five-second timeout `-T:5`). First, Python checked all four formulas (`Pure Linear MBA`, `Affine Linear MBA` with $$a=39, b=111$$, `Quad Perm Poly MBA` with $$a_{0}=73, a_{1}=39, a_{2}=2^{\lceil w/2 \rceil}$$, and `Full-Width Non-Linear MBA`) against `(x + y) & ((1 << 64) - 1)` across **100,000 random 64-bit input pairs** (`295.8 ms`, **0 mismatches**). Then I timed Z3 4.15.4 proving equivalence (`assert (distinct mba (bvadd x y))` returning `unsat`) from 8 bits to 64 bits:

| Bit width $$w$$ | Pure Linear MBA (Z3 4.15.4) | Affine Linear MBA (Z3 4.15.4) | Quad Perm Poly MBA (Z3 4.15.4) | Full-Width Non-Linear MBA (Z3 4.15.4) |
| --- | --- | --- | --- | --- |
| `8-bit` | `unsat` in **53.5 ms** | `unsat` in **38.8 ms** | `unsat` in **15.3 ms** | `unsat` in **109.3 ms** |
| `12-bit` | `unsat` in **126.7 ms** | `unsat` in **320.8 ms** | `unsat` in **321.6 ms** | **Timeout (> 5,000 ms)** |
| `16-bit` | `unsat` in **343.2 ms** | `unsat` in **872.2 ms** | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** |
| `24-bit` | `unsat` in **1,791.1 ms** | `unsat` in **4,704.5 ms** | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** |
| `32-bit` | `unsat` in **3,507.8 ms** | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** |
| `64-bit` | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** | **Timeout (> 5,000 ms)** |

Compare that table to the **18-bit** Z3 bit-blasting cliff we measured for Granlund-Montgomery `x / 7` in [Nothing in the Compiler Stack Is Disappearing]({% post_url 2026-12-22-nothing-in-the-compiler-stack-is-disappearing %}). The same CDCL bit-blasting wall that breaks per-compile SMT verification now defends the binary. Quadratic permutation polynomial MBA hits the 5-second wall at **16 bits**; full-width non-linear product MBA hits it at **12 bits**, fifty-two bits short of a 64-bit register.

Do not ship linear MBA on the strength of that table. That is a classic trap.

Attackers do not feed linear MBA into raw Z3 bit-blasting anymore. **MBA-Blast** (Liu et al., USENIX Security 2021)[^19] and **SiMBA** (Reichenwallner & Meerwald-Stadler, ACM CCS CheckMATE 2022)[^20] proved that any linear MBA over $$\mathbb{Z}/2^{w}\mathbb{Z}$$ is uniquely determined by its values on the Boolean hypercube $$\{0, 1\}^{n}$$. Run a ten-line Python SiMBA 1-bit probe against the exact 64-bit `Pure Linear MBA` and `Affine Linear MBA` functions that just timed out Z3:

```python
# SiMBA 1-bit basis recovery over Z/2^64Z for f(x, y) = c0 + cx*x + cy*y + cxy*(x & y).
f00 = fn(0, 0, 64)
f10 = fn(1, 0, 64)
f01 = fn(0, 1, 64)
f11 = fn(1, 1, 64)
c0  = f00
cx  = (f10 - f00) & mask64
cy  = (f01 - f00) & mask64
cxy = (f11 - f10 - f01 + f00) & mask64
```

Measured on the same Apple M4:

```text
SiMBA 1-bit algebraic probe on Pure Linear MBA (64b):   c0=0, cx=1, cy=1, cxy=0 in 8.1 us
SiMBA 1-bit algebraic probe on Affine Linear MBA (64b): c0=0, cx=1, cy=1, cxy=0 in 6.0 us
```

Z3 timed out past five million microseconds; SiMBA recovered `1*x + 1*y` in **6.0 microseconds**. Hex-Rays' open-source **`gooMBA`** plugin wires this algebraic reduction directly into IDA Pro.[^21]

Attackers went further still. **GAMBA** (Reichenwallner & Meerwald-Stadler, 2023) extends algebraic simplification to general non-linear MBA by inverting outer polynomials and simplifying inner linear subtrees.[^22] Program synthesizers like **Syntia** (Blazytko et al., USENIX Security 2017),[^23] **msynth** (Blazytko),[^24] and superoptimizers like **Souper** (Sasnauskas et al., 2017)[^25] attack from the outside by sampling concrete input-output pairs on an isolated expression and matching against a precomputed synthesis oracle.

All three simplifiers (`SiMBA`, `GAMBA`, `msynth`) depend on the same structural assumption: **the obfuscated expression computes a clean, low-arity plaintext primitive inside a self-contained AST.** If you replace `x + y` with $$Q(P(L(x, y)))$$ and decode it in the same basic block, `msynth` still guesses `x + y` from concrete samples even when Z3 cannot prove it at 64 bits.

Defeating modern simplifiers requires breaking that isolation:

1. **Combine non-linear polynomial MBA with cross-block domain encoding** (Technique 4) so the expression computes $$E_{\text{out}}(E_{x}^{-1}(X) + E_{y}^{-1}(Y))$$, a genuinely non-linear map that sits outside SiMBA's linear basis and outside `msynth`'s small-grammar lookup tables.
2. **Couple MBA subtrees with indirect memory loads and loop-carried state.** Once an expression depends on aliased pointers into a mutable state table, pure algebraic rewriters like `GAMBA` lose visibility into the polynomial domain and cannot invert it statically.

### 3. Opaque predicates and pointer-aliasing traps

An **opaque predicate** is a branch condition whose truth value is fixed at compile time yet difficult for static analyzers or symbolic engines to decide.

Take the textbook number-theoretic invariant

$$7 y^{2} - 1 \neq x^{2}$$

Most tutorials prove it over $$\mathbb{Z}$$ and never check whether unsigned 64-bit wraparound breaks it. Check modulo 8 instead: any square satisfies $$x^{2} \bmod 8 \in \{0, 1, 4\}$$, while $$7 y^{2} - 1 \equiv -y^{2} - 1 \pmod{8}$$ lands strictly in $$\{7, 6, 3\}$$. Those sets are disjoint. Because $$8 \mid 2^{w}$$ for every $$w \ge 3$$, $$7 y^{2} - 1 \not\equiv x^{2} \pmod{2^{w}}$$ holds **unconditionally under 64-bit wrapping arithmetic**.

Even so, I hate standalone static predicates like $$x(x + 1) \equiv 0 \pmod{2}$$ or isolated $$7 y^{2} - 1 \neq x^{2}$$ checks. Clang 22.1.4 already deleted our parity guard at `-O2`. An LLM reading Ghidra output spots textbook invariants instantly, and dynamic fuzzing reveals that the bogus branch is never taken across ten thousand runs, letting an attacker patch `jne` to `jmp`.

Two stronger constructions fix both flaws:

- **Contextual and dynamic opaque predicates.** Maintain correlated state variables $$u$$ and $$v$$ updated across multiple blocks under a shared invariant, or split execution across an input-dependent branch where *both* arms run valid, differently encoded paths that converge to the same logical result. Dynamic traces observe both edges firing, defeating trace-based dead-branch pruning.
- **Pointer-aliasing opaque predicates.** Chenxi Wang, Jonathan Hill, John Knight, and Jack Davidson proved the leverage here in 2000-2001: precise inter-procedural points-to and alias analysis over dynamic memory is NP-hard and undecidable in general.[^26] Maintain a small cyclic struct graph mutated across helper calls where pointers `p` and `q` obey a compiler-known aliasing invariant, then guard bogus edges with `p->tag == q->tag` or mutate state through `p` before reading via `q`. Static decompilers emit conservative memory-aliased C, and symbolic engines (`angr`, `KLEE`) choke on symbolic pointer indices via memory concretization or exponential path forking.

### 4. Data-flow encoding and keeping plaintext out of registers

Even with flattened control flow, leaving plaintext constants in `.rodata` or CPU immediates hands an LLM the blueprint of your system ([Hacking by Breaking]({% post_url 2026-10-28-hacking-by-breaking-compiler-frameworks %})). Seeing `cmp w8, #0x80` beside a loop header reveals `tile_k == 128`; seeing `0x811c9dc5` immediately identifies FNV-1a.

Borrowing from white-box cryptography (**Chow, Eisen, Johnson, and van Oorschot, SAC 2002**),[^27] **data-flow domain encoding** stores sensitive variables exclusively under per-variable secret bijections:

$$X = E_{x}(x)$$

Every operation lowers directly inside the encoded domain:

- **Encoded comparisons.** Testing $$x == C$$ compiles to $$X == E_{x}(C)$$, replacing recognizable thresholds (`128`, `0.875f`, magic hashes) with pseudorandom 64-bit immediates.
- **Encoded arithmetic.** With distinct per-variable bijections $$E_{x}, E_{y}, E_{z}$$, the compiler synthesizes $$Z = E_{z}(E_{x}^{-1}(X) + E_{y}^{-1}(Y))$$ directly as non-linear MBA. Plaintext $$x$$, $$y$$, and $$x + y$$ never materialize in any CPU register or stack slot.
- **Encoded lookup tables.** Replace constant table `T[i]` with `T_enc[E_in(i)] = E_out(T[i])`. Dumping `.rodata` or inspecting memory in a debugger yields uniformly distributed bytes meaningless outside the next encoded block.

One backend trap kills careless implementations here: `SelectionDAG`'s `DAGCombiner`, `MachineCSE`, and LTO passes will eagerly fold encoded operations back toward plaintext. Many open-source LLVM obfuscators fight this by spilling intermediates into `volatile` stack allocas. Don't do this. Volatile allocas wreck register allocation, cause L1 store-forwarding stalls, and stamp loud `str`/`ldr` frame signatures across Ghidra's pseudocode.

Use a **zero-instruction inline-assembly opacity barrier** instead:

```llvm
%opaque = tail call i64 asm sideeffect "", "=r,0"(i64 %val)
```

Verified on **Homebrew Clang 22.1.4** (`arm64-apple-darwin`, `-O2`), `a = opaque_barrier(x ^ y); b = opaque_barrier(x & y); return a + 2 * b;` compiles to:

```assembly
_mba_with_barrier:
    eor     x8, x1, x0
    and     x9, x1, x0
    add     x0, x8, x9, lsl #1
    ret
```

The empty asm template (`""`) with tied register constraint (`"=r,0"`) blinds `InstCombine`, `GVN`, and `DAGCombiner` while emitting **zero bytes, zero instructions, and zero stack spills**.

### 5. Code virtualization and per-build randomized bytecode ISAs

Every technique so far still lowers to native `x86-64` or `arm64`. Frontier LLMs have ingested billions of tokens of those ISAs and decompiled C during pretraining, giving them strong statistical priors over native instruction idioms.

**Code virtualization** removes those priors completely.

Instead of emitting `x86-64` or `arm64`, a virtualization pass lowers selected LLVM IR functions into a **fresh, randomized, per-build custom bytecode ISA** (stack or virtual-register machine) packed into an encrypted byte array in `.rodata`. The original function becomes a stub entering an embedded interpreter:

1. **Fetch:** Read the next opcode byte via a virtual program counter (`vpc`), decrypting with a rolling key mixed with `vpc` and prior opcode state.
2. **Decode:** Jump through a permuted handler table or threaded direct-branch chain (avoiding a single conspicuous central `switch` dispatcher).
3. **Execute:** Run handlers that are themselves flattened, MBA-obfuscated, and fused into **super-instructions** (such as `LOAD_IMM + XOR + ROTL + STORE_VREG`) so opcodes do not map 1-to-1 onto LLVM IR operations.

When an LLM wired to GhidraMCP opens a virtualized gate, Ghidra shows only `vm_enter(&bytecode, &args)` pointing at an interpreter loop. Because the custom ISA was minted randomly during the CI build, **zero pretraining tokens of that ISA exist.** The agent is knocked completely out of distribution: it has to identify the virtual register file and `vpc`, reverse every MBA-obfuscated handler, write a bespoke disassembler and IR lifter, and re-optimize the lifted bytecode.

Commercial virtualizers like **VMProtect** and **Themida** and academic ones like **Tigress**[^11] still face automated devirtualizers. **Syntia** (Blazytko et al., USENIX Security 2017) recovered handler semantics via Monte Carlo Tree Search synthesis on execution traces.[^23] **VMHunt** (Xu et al., ACM CCS 2018) traced partially virtualized code under Intel PIN and applied multi-granularity symbolic execution to simplify virtualized snippets.[^28] **Loki** (Schloegel et al., USENIX Security 2022) answered directly by hardening VM handlers with formally verified high-complexity MBA and key-dependent dispatch to break both synthesis and symbolic slicing.[^29] Regenerating the opcode map, register layout, and super-instruction fusions on every release build breaks attacker amortization: every patch invalidates their custom lifter.

## Writing an LLVM New Pass Manager obfuscation pass

Abstract descriptions hide the compiler invariants that actually miscompile production code. Here is an idiomatic **LLVM New Pass Manager (`PassInfoMixin`)** pass implementing selective non-linear MBA substitution with zero-instruction opacity barriers:

```cpp
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/ADT/SmallVector.h"

using namespace llvm;

namespace {

// 1. Emit a zero-instruction inline-asm barrier (`"=r,0"`) that blinds
//    InstCombine, GVN, and DAGCombiner without touching the stack or emitting bytes.
Value *emitOpacityBarrier(IRBuilder<> &B, Value *V) {
    Type *Ty = V->getType();
    FunctionType *FTy = FunctionType::get(Ty, {Ty}, /*isVarArg=*/false);
    InlineAsm *Asm = InlineAsm::get(FTy, "", "=r,0", /*hasSideEffects=*/true);
    return B.CreateCall(Asm, {V});
}

// 2. Modular multiplicative inverse of odd `a` modulo 2^W via Newton-Hensel lifting.
uint64_t modInversePow2(uint64_t A, unsigned Width) {
    uint64_t Inv = 1;
    for (unsigned I = 0; I < 6; ++I) {
        Inv *= 2ULL - A * Inv;
    }
    if (Width < 64) {
        Inv &= (1ULL << Width) - 1ULL;
    }
    return Inv;
}

struct SelectiveMbaPass : public PassInfoMixin<SelectiveMbaPass> {
    PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM) {
        // 3. Never obfuscate globally. Require explicit opt-in and skip optnone/declarations.
        if (F.isDeclaration() || F.hasOptNone() || !F.hasFnAttribute("obf_mba")) {
            return PreservedAnalyses::all();
        }

        // 4. Query LoopInfo so we skip innermost hot loops marked for latency budgets.
        const LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
        SmallVector<BinaryOperator *, 32> Targets;

        // 5. Collect candidate `add` instructions BEFORE mutating basic blocks
        //    to avoid iterator invalidation while inserting MBA sequences.
        for (BasicBlock &BB : F) {
            if (Loop *L = LI.getLoopFor(&BB)) {
                if (L->isInnermost() && F.hasFnAttribute("obf_skip_hot_loops")) {
                    continue;
                }
            }
            for (Instruction &I : BB) {
                auto *BinOp = dyn_cast<BinaryOperator>(&I);
                if (!BinOp || BinOp->getOpcode() != Instruction::Add) {
                    continue;
                }
                auto *IntTy = dyn_cast<IntegerType>(BinOp->getType());
                if (!IntTy || IntTy->getBitWidth() < 32 || IntTy->getBitWidth() > 64) {
                    continue;
                }
                Targets.push_back(BinOp);
            }
        }

        if (Targets.empty()) {
            return PreservedAnalyses::all();
        }

        for (BinaryOperator *Add : Targets) {
            IRBuilder<> B(Add);
            auto *IntTy = cast<IntegerType>(Add->getType());
            unsigned W = IntTy->getBitWidth();

            Value *X = Add->getOperand(0);
            Value *Y = Add->getOperand(1);

            // 6. CRITICAL SOUNDNESS RULE: Strip nsw/nuw on all emitted ops.
            //    Intermediate MBA terms wrap modulo 2^W even when the original
            //    signed addition did not overflow; keeping nsw injects poison UB.
            Value *OrXY  = emitOpacityBarrier(B, B.CreateOr(X, Y));
            Value *XorXY = emitOpacityBarrier(B, B.CreateXor(X, Y));
            Value *AndXY = emitOpacityBarrier(B, B.CreateAnd(X, Y));

            // 7. Build two distinct linear MBA forms of (x + y):
            //    s1 = (x ^ y) + 2*(x & y), s2 = 2*(x | y) - (x ^ y).
            Value *Two = ConstantInt::get(IntTy, 2);
            Value *S1  = emitOpacityBarrier(B, B.CreateAdd(XorXY, B.CreateMul(Two, AndXY)));
            Value *S2  = emitOpacityBarrier(B, B.CreateSub(B.CreateMul(Two, OrXY), XorXY));

            // 8. Wrap inside Rivest's quadratic permutation polynomial:
            //    P(z) = a0 + a1*z + a2*z^2 (mod 2^W), a1 odd, a2 = 2^(W/2).
            //    In production, draw (a0, a1) from a per-build CSPRNG keyed per site.
            uint64_t A0 = 73;
            uint64_t A1 = 39;
            uint64_t A2 = 1ULL << ((W + 1) / 2);
            uint64_t A1Inv = modInversePow2(A1, W);

            Value *C0 = ConstantInt::get(IntTy, A0);
            Value *C1 = ConstantInt::get(IntTy, A1);
            Value *C2 = ConstantInt::get(IntTy, A2);
            Value *CInv = ConstantInt::get(IntTy, A1Inv);
            Value *CInvA2 = ConstantInt::get(IntTy, A1Inv * A2);

            // Add full-width non-linear zero: S1*(x|y) - S2*(x^y) - S1*(x&y) == 0.
            Value *NlZero = B.CreateSub(
                B.CreateSub(B.CreateMul(S1, OrXY), B.CreateMul(S2, XorXY)),
                B.CreateMul(S1, AndXY));
            Value *U = emitOpacityBarrier(
                B, B.CreateAdd(
                       B.CreateAdd(B.CreateAdd(C0, B.CreateMul(C1, S2)),
                                   B.CreateMul(C2, B.CreateMul(S1, S2))),
                       NlZero));

            // Exact quadratic inverse Q(u) = r - (a1^-1 * a2) * r^2.
            Value *R = emitOpacityBarrier(B, B.CreateMul(CInv, B.CreateSub(U, C0)));
            Value *Res = B.CreateSub(R, B.CreateMul(CInvA2, B.CreateMul(R, R)));

            // 9. Replace uses in place; SSA dominance and CFG stay intact.
            Add->replaceAllUsesWith(Res);
            Add->eraseFromParent();
        }

        PreservedAnalyses PA;
        PA.preserveSet<CFGAnalyses>();
        return PA;
    }
};

} // namespace
```

Comment 6 prevents a silent miscompilation bug that bites teams writing custom obfuscation passes. Signed C addition carries `nsw` (*no signed wrap*) in LLVM IR. Even when `x + y` never overflows `INT64_MAX`, intermediate MBA products like `a1 * z` and `s1 * (x | y)` intentionally wrap modulo $$2^{64}$$. Copying `IRFlags` onto MBA ops turns routine wraparound into `poison` and silently corrupts release binaries.

Control-flow flattening carries a matching SSA dominance trap. Once basic blocks become sibling cases inside a dispatcher `switch`, values defined in block `A` no longer dominate uses in block `B`. A sound CFF pass demotes escaping registers and `PHI` nodes before wiring the MBA-encoded state machine:

```cpp
// Sketch: Preserving SSA dominance before Control-Flow Flattening in LLVM IR.
// 1. Collect all non-entry blocks (splitting entry first if it ends in a cond branch).
SmallVector<Instruction *, 32> EscapingVals;
SmallVector<PHINode *, 16> Phis;

for (BasicBlock *BB : OrigBlocks) {
    for (Instruction &I : *BB) {
        if (auto *Phi = dyn_cast<PHINode>(&I)) {
            Phis.push_back(Phi);
        } else if (I.isUsedOutsideOfBlock(BB)) {
            EscapingVals.push_back(&I);
        }
    }
}

// 2. Demote PHIs and cross-block values to entry allocas so sibling switch arms
//    pass llvm::verifyFunction without dominance violations.
BasicBlock::iterator AllocaPt = F.getEntryBlock().getFirstInsertionPt();
for (PHINode *Phi : Phis) {
    DemotePHIToStack(Phi, AllocaPt);
}
for (Instruction *V : EscapingVals) {
    DemoteRegToStack(*V, /*VolatileLoads=*/false, AllocaPt);
}

// 3. Allocate encoded `%state`, build `LoopEntry -> SwitchInst(load %state)`,
//    and rewrite every branch into `next = MBA_Encode(prev_state, cond, keys)`.
```

Attach these passes via `PassBuilder::registerOptimizerLastEPCallback` (or on the post-link pipeline under ThinLTO/FullLTO so cross-module `InstCombine` does not erode them), and gate every CI build with `llvm::verifyFunction(F)`.

## Engineering economics: overhead budgets and selective partitioning

Never put a 50x bytecode interpreter around a hot SIMD kernel, a `vLLM` quantizer, or a CAD ray-marcher. Your product will miss its latency SLO long before anyone opens Ghidra.

Compare the six protection layers side by side:

| Technique | Runtime overhead (local scope) | Binary size bloat (local scope) | Resistance to LLM + MCP alone | Resistance to LLM + MCP + SiMBA / GAMBA / angr | Ideal scope |
| --- | --- | --- | --- | --- | --- |
| **Symbol stripping + XOR strings** | `~1.0x` (negligible) | `~1.0x` | Very low (minutes via GhidraMCP) | Zero (scripted out automatically) | Baseline hygiene only; never rely on it for IP |
| **Plain CFF (constant states)** | `1.3x - 2.5x` | `1.5x - 3x` | Medium (breaks decompiler regions) | Low (`D-810` / `angr` unflatten in seconds) | Only when paired with encoded state transitions |
| **Pure or affine linear MBA** | `1.5x - 3x` | `2x - 4x` | Medium-High (clutters C pseudocode) | Very low (`SiMBA` / `gooMBA` solve in `~6-10 us`) | Never ship standalone |
| **Non-linear poly MBA + domain encoding + hardened CFF** | `3x - 10x` | `3x - 8x` | High (no plaintext constants or CFG) | Medium-High (stalls Z3 at `12-16` bits; breaks linear probes) | Proprietary heuristics, schedulers, scoring rules |
| **Opaque predicates + pointer-aliasing traps** | `1.5x - 4x` | `2x - 5x` | Medium-High (hides branch intent) | High against symbolic execution (path explosion) | Guards around sensitive control edges and CFF dispatchers |
| **Per-build randomized bytecode VM (hardened handlers)** | `20x - 100x+` | `5x - 20x` | Very high (zero ISA pretraining tokens) | High per release (forces fresh lifter per build) | Licensing gates, key schedules, attestation, anti-tamper |

Treat software protection like performance engineering: **profile first, partition aggressively, and spend your obfuscation budget exclusively on the 1% to 5% of instructions carrying actual business IP.**

Enforce three explicit tiers through function attributes (`__attribute__((annotate("obf_mba")))`, `"obf_vm"`) and Profile-Guided Optimization (PGO) hotness maps:

- **Tier 0: Bulk numeric compute (95%+ of cycles).** Zero obfuscation. Keep `-O3`, AVX-512/NEON, and register allocation untouched. If bulk weights or numeric formulas are the crown jewel, keep them off untrusted client CPUs inside Part 1's server-side TEE ([Shipping Secrets in the Post-AI Age]({% post_url 2026-12-31-protecting-secrets-in-the-post-ai-age-confidential-computing-and-zk %})).
- **Tier 1: Proprietary heuristics and control planes (1% to 4% of cycles).** In an on-device ML compiler, trading router, or anti-fraud SDK, the moat lives in tile-selection policies, fusion rules, and calibrated scoring graphs. A `5x` local slowdown on code taking `1.5%` of wall-clock cycles adds only `6%` end-to-end latency. Apply hardened CFF (MBA-encoded state), non-linear polynomial MBA, white-box domain encoding, and pointer-aliasing opaque predicates.
- **Tier 2: Security gates, key schedules, and anti-tamper checks (< 0.1% of cycles).** Startup checks and heartbeat verifiers absorb a `50x` slowdown effortlessly (20 microseconds to 1 millisecond). Lower Tier 2 into a **per-build randomized bytecode VM** with Loki-style MBA-hardened super-instruction handlers regenerated on every release.

Finish by locking down the binary perimeter underneath your LLVM passes:

1. **Couple code-integrity hashes into encoded data flow.** Never write `if (!check_hash()) exit(1);`, which an MCP agent locates and NOPs in thirty seconds. Fold rolling checksums of protected `.text` pages directly into the domain-encoding offset $$b$$ or VM rolling decryption key so patching a single byte silently corrupts downstream math ten thousand cycles later.
2. **Harden the ELF/Mach-O format.** Link with **Full RELRO** (`-Wl,-z,relro,-z,now`) to make `.got.plt` read-only at startup and block trivial GOT hooking ([Hardening the ELF: Understanding RELRO and GOT Overwrites]({% post_url 2026-06-12-hardening-the-elf-understanding-relro %})). Enable hardware CFI (`-fcf-protection=full` on x86-64 CET, `-mbranch-protection=standard` on Arm64 PAC/BTI), disable RTTI where ABI permits, and strip assertion file paths from release `.rodata`.
3. **Rotate every release.** Fuzz-test obfuscated outputs in CI, track PGO latency regressions, and regenerate MBA constants, bijections, and VM opcode tables on every build.

AI reverse-engineering agents ended free secrecy. Stripping symbols and XOR-masking strings now fold to an automated GhidraMCP run before lunch. That does not make client-side IP indefensible, and compiler passes will never repeal Barak's theorem. It means software protection is now real compiler engineering: keep cryptographic roots off untrusted silicon whenever latency allows, and for the native code you must ship, push non-linear algebra, domain encoding, alias traps, and per-build randomized virtualization into the LLVM middle-end where you dictate the economics of every cycle an attacker spends.

---

## References

[^1]: **Peiwei Hu, Ruigang Liang, and Kai Chen, *"DeGPT: Optimizing Decompiler Output with LLM,"* Proceedings of the Network and Distributed System Security Symposium (NDSS), 2024.** Introduces a three-role multi-agent LLM pipeline (Referee, Advisor, Operator) that lifts raw decompiler pseudocode into cleaner C with recovered identifiers and semantic checks. ([DOI: 10.14722/ndss.2024.24401](https://doi.org/10.14722/ndss.2024.24401))

[^2]: **Hanzhuo Tan, Qi Luo, Jing Li, and Yuqun Zhang, *"LLM4Decompile: Decompiling Binary Code with Large Language Models,"* 2024 (`arXiv:2403.05286`).** Fine-tunes open-weight LLMs (1.3B to 33B parameters) for end-to-end assembly decompilation and decompiler output refinement, evaluated on re-compilability and re-executability. ([arxiv.org/abs/2403.05286](https://arxiv.org/abs/2403.05286))

[^3]: **LaurieWired, *GhidraMCP: Model Context Protocol Server for Ghidra*.** Bridges Ghidra directly with LLM agents via MCP to automate decompilation traversal, cross-referencing, and symbol renaming. ([github.com/LaurieWired/GhidraMCP](https://github.com/LaurieWired/GhidraMCP))

[^4]: **mrexodia, *IDA Pro MCP Server (`ida-pro-mcp`)*.** Exposes IDA Pro and Hex-Rays disassembly, decompilation, and scripting capabilities to MCP-compatible LLM reverse-engineering agents. ([github.com/mrexodia/ida-pro-mcp](https://github.com/mrexodia/ida-pro-mcp))

[^5]: **MCPPhalanx, *Binary Ninja MCP (`binaryninja-mcp`)*.** Provides an MCP server exposing Binary Ninja High-Level IL, pseudo-C views, and symbol-renaming primitives to autonomous LLM clients. ([github.com/MCPPhalanx/binaryninja-mcp](https://github.com/MCPPhalanx/binaryninja-mcp))

[^6]: **Boaz Barak, Oded Goldreich, Russell Impagliazzo, Steven Rudich, Amit Sahai, Salil Vadhan, and Ke Yang, *"On the (Im)possibility of Obfuscating Programs,"* Advances in Cryptology (CRYPTO 2001), LNCS vol. 2139.** Proves that general-purpose virtual black-box (VBB) program obfuscation is cryptographically impossible, framing practical binary obfuscation around bounded economic deterrence rather than absolute secrecy. ([DOI: 10.1007/3-540-44647-8_1](https://doi.org/10.1007/3-540-44647-8_1))

[^7]: **Christian S. Collberg, Clark D. Thomborson, and Douglas Low, *"A Taxonomy of Obfuscating Transformations,"* Technical Report 148, Department of Computer Science, University of Auckland, July 1997.** Establishes the foundational classification of layout, control, data, and preventative transformations along with potency, resilience, stealth, and cost metrics. ([University of Auckland ResearchSpace PDF](https://researchspace.auckland.ac.nz/bitstream/handle/2292/3491/TR148.pdf))

[^8]: **Pascal Junod, Julien Rinaldini, Johan Wehrli, and Julie Michielin, *"Obfuscator-LLVM: Software Protection for the Masses,"* Proceedings of the 1st IEEE/ACM International Workshop on Software Protection (SPRO '15), 2015.** Demonstrates implementing control-flow flattening, bogus control flow, and instruction substitution as target-independent LLVM IR middle-end passes. ([DOI: 10.1109/SPRO.2015.10](https://doi.org/10.1109/SPRO.2015.10), [github.com/obfuscator-llvm/obfuscator](https://github.com/obfuscator-llvm/obfuscator))

[^9]: **Naville, *Hikari: An LLVM-Based Obfuscator*.** Extends the O-LLVM architecture with string encryption, indirect branching, anti-class-dump, and function-wrapper passes in LLVM IR. ([github.com/HikariObfuscator/Hikari](https://github.com/HikariObfuscator/Hikari))

[^10]: **bluesadi, *Pluto: An Obfuscator Based on Modern LLVM*.** Implements flattening, MBA substitution, global encryption, and indirect call obfuscation passes on modern LLVM versions. ([github.com/bluesadi/Pluto](https://github.com/bluesadi/Pluto))

[^11]: **Christian Collberg, *The Tigress C Diversifier/Obfuscator*.** Source-to-source C obfuscation framework supporting virtualization, dynamic code generation, control-flow flattening, opaque predicates, and data encoding. ([tigress.wtf](https://tigress.wtf/))

[^12]: **Francis Gabriel, *"Deobfuscation: recovering an OLLVM-protected program,"* Quarkslab Blog, December 4, 2014.** Demonstrates automated recovery of O-LLVM flattened control-flow graphs and bogus control flow using Miasm symbolic execution and simplification. ([blog.quarkslab.com/deobfuscation-recovering-an-ollvm-protected-program.html](https://blog.quarkslab.com/deobfuscation-recovering-an-ollvm-protected-program.html))

[^13]: **Yan Shoshitaishvili, Ruo-Yu Wang, Christopher Salls, Nick Stephens, Mario Polino, Andrew Dutcher, John Grosen, Siji Feng, Christophe Hauser, Christopher Kruegel, and Giovanni Vigna, *"SoK: (State of) The Art of War: Offensive Techniques in Binary Analysis,"* IEEE Symposium on Security and Privacy (S&P), 2016.** Introduces the `angr` binary analysis and symbolic execution framework widely used to slice flattened state dispatchers and opaque predicates. ([DOI: 10.1109/SP.2016.17](https://doi.org/10.1109/SP.2016.17))

[^14]: **Jonathan Salwan, *Triton: Dynamic Binary Analysis and Symbolic Execution Framework*.** Provides dynamic taint analysis, symbolic AST lifting across x86-64/AArch64/RISC-V, expression synthesis, and SMT solver integration for binary deobfuscation. ([github.com/JonathanSalwan/Triton](https://github.com/JonathanSalwan/Triton))

[^15]: **eShard, *D-810: Hex-Rays Microcode Deobfuscation Plugin for IDA Pro*.** Rewrites Hex-Rays microcode at decompilation time to strip control-flow flattening, opaque predicates, and instruction substitution automatically. ([gitlab.com/eshard/d810](https://gitlab.com/eshard/d810))

[^16]: **Yongxin Zhou, Alec Main, Yuan X. Gu, and Harold Johnson, *"Information Hiding in Software with Mixed Boolean-Arithmetic Transforms,"* Proceedings of WISA 2007, LNCS vol. 4867.** Formalizes linear and polynomial Mixed Boolean-Arithmetic (MBA) expressions over modular integer rings for code and data obfuscation. ([DOI: 10.1007/978-3-540-77535-5_5](https://doi.org/10.1007/978-3-540-77535-5_5))

[^17]: **Ninon Eyrolles, *"Obfuscation with Mixed Boolean-Arithmetic Expressions: Reconstruction, Analysis and Simplification Tools,"* Ph.D. Thesis, Universite Paris-Saclay, 2017 (`tel-01623849`).** Provides a comprehensive algebraic analysis of linear and polynomial MBA identities, permutation polynomials, and automated simplification limits. ([theses.hal.science/tel-01623849](https://theses.hal.science/tel-01623849))

[^18]: **Ronald L. Rivest, *"Permutation Polynomials Modulo `2^w`,"* *Finite Fields and Their Applications*, 7(2), pp. 287-292, April 2001.** Proves necessary and sufficient parity conditions on polynomial coefficients for bijectivity over the modular ring of machine integers. ([DOI: 10.1006/ffta.2000.0282](https://doi.org/10.1006/ffta.2000.0282))

[^19]: **Binbin Liu, Junfu Shen, Jiang Ming, Qilong Zheng, Jing Li, and Dongpeng Xu, *"MBA-Blast: Unveiling and Simplifying Mixed Boolean-Arithmetic Obfuscation,"* 30th USENIX Security Symposium, 2021.** Exploits the equivalence between 1-bit Boolean truth tables and n-bit modular ring identities to simplify linear MBA expressions rapidly without bit-blasting. ([usenix.org/conference/usenixsecurity21/presentation/liu-binbin](https://www.usenix.org/conference/usenixsecurity21/presentation/liu-binbin))

[^20]: **Benjamin Reichenwallner and Peter Meerwald-Stadler, *"Efficient Deobfuscation of Linear Mixed Boolean-Arithmetic Expressions (SiMBA),"* ACM CCS CheckMATE Workshop, 2022 (`arXiv:2209.06335`).** Presents a fast algebraic algorithm recovering canonical simplified forms of linear MBA expressions directly from Boolean-corner evaluations. ([arxiv.org/abs/2209.06335](https://arxiv.org/abs/2209.06335), [github.com/DenuvoSoftwareSolutions/SiMBA](https://github.com/DenuvoSoftwareSolutions/SiMBA))

[^21]: **Garrett Gu and Hex-Rays, *gooMBA: Mixed Boolean-Arithmetic Deobfuscation Plugin for Hex-Rays*.** Integrates algebraic and heuristic MBA simplification directly into the Hex-Rays decompiler pipeline inside IDA Pro. ([github.com/HexRaysSA/goomba](https://github.com/HexRaysSA/goomba))

[^22]: **Benjamin Reichenwallner and Peter Meerwald-Stadler, *"Simplification of General Mixed Boolean-Arithmetic Expressions: GAMBA,"* 2023 (`arXiv:2305.06763`).** Extends algebraic MBA simplification past linear expressions to handle general non-linear polynomial MBA trees. ([arxiv.org/abs/2305.06763](https://arxiv.org/abs/2305.06763), [github.com/DenuvoSoftwareSolutions/GAMBA](https://github.com/DenuvoSoftwareSolutions/GAMBA))

[^23]: **Tim Blazytko, Moritz Contag, Cornelius Aschermann, and Thorsten Holz, *"Syntia: Synthesizing the Semantics of Obfuscated Code,"* 26th USENIX Security Symposium, 2017.** Uses Monte Carlo Tree Search program synthesis on execution traces to recover semantic summaries of virtualized VM handlers and MBA expressions. ([usenix.org/conference/usenixsecurity17/technical-sessions/presentation/blazytko](https://www.usenix.org/conference/usenixsecurity17/technical-sessions/presentation/blazytko))

[^24]: **Tim Blazytko, *msynth: Code Deobfuscation Framework for MBA Expressions*.** Simplifies complex MBA ASTs using precomputed input-output equivalence oracles and stochastic program synthesis. ([github.com/mrphrazer/msynth](https://github.com/mrphrazer/msynth))

[^25]: **Raimondas Sasnauskas, Yang Chen, Peter Collingbourne, Jeroen Ketema, Gratian Lup, Jubi Taneja, and John Regehr, *"Souper: A Synthesizing Superoptimizer,"* 2017 (`arXiv:1711.04422`).** SMT-backed LLVM IR superoptimizer demonstrating both the power and bit-vector solver cost of automated semantic expression simplification. ([arxiv.org/abs/1711.04422](https://arxiv.org/abs/1711.04422))

[^26]: **Chenxi Wang, Jonathan Hill, John C. Knight, and Jack W. Davidson, *"Software Tamper Resistance: Obstructing Static Analysis of Programs,"* Technical Report CS-2000-12, University of Virginia, December 2000, and *"Protection of Software-Based Survivability Mechanisms,"* IEEE DSN, July 2001.** Establishes the reduction of control-flow and opaque-predicate deobfuscation to NP-hard inter-procedural pointer alias analysis. ([DOI: 10.1109/DSN.2001.941409](https://doi.org/10.1109/DSN.2001.941409))

[^27]: **Stanley Chow, Philip Eisen, Harold Johnson, and Paul C. van Oorschot, *"White-Box Cryptography and an AES Implementation,"* Selected Areas in Cryptography (SAC 2002), LNCS vol. 2595, pp. 250-270.** Introduces the white-box attack context and bijective input/output domain encodings to execute sensitive operations over encoded tables without exposing plaintext keys in memory. ([DOI: 10.1007/3-540-36492-7_17](https://doi.org/10.1007/3-540-36492-7_17))

[^28]: **Dongpeng Xu, Jiang Ming, Yu Fu, and Dinghao Wu, *"VMHunt: A Verifiable Approach to Partially-Virtualized Binary Code Simplification,"* Proceedings of the ACM SIGSAC Conference on Computer and Communications Security (CCS), 2018.** Traces partially virtualized binaries and applies multi-granularity symbolic execution to recover verifiable simplified formulas for commercial VM protectors. ([DOI: 10.1145/3243734.3243827](https://doi.org/10.1145/3243734.3243827))

[^29]: **Moritz Schloegel, Tim Blazytko, Moritz Contag, Cornelius Aschermann, Julius Basler, Thorsten Holz, and Ali Abbasi, *"Loki: Hardening Code Obfuscation Against Automated Attacks,"* 31st USENIX Security Symposium, 2022.** Designs a virtualization obfuscator whose VM handlers are hardened with verified high-complexity MBA expressions specifically to defeat Syntia, symbolic execution, and taint-based devirtualization. ([usenix.org/conference/usenixsecurity22/presentation/schloegel](https://www.usenix.org/conference/usenixsecurity22/presentation/schloegel))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above. The MBA algebraic equivalence tests and Z3 4.15.4 bit-vector timings were run locally on Apple Silicon.*
