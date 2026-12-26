---
title: "C Hides Under Assembly for Performance"
date: 2026-12-25 14:15:00 -0800
categories: [Systems, Compilers]
tags: [c, compilers, assembly, llvm, simd, aliasing, type-systems, performance, rust, vx]
mermaid: true
---

Here is a five-line C function that adds two four-element float arrays into a third:

```c
// 1. The programmer wrote [4] on every parameter.
// 2. ISO C silently decays every parameter to a raw float* pointer.
void add4_c(float out[4], const float a[4], const float b[4]) {
    for (int i = 0; i < 4; i++) {
        out[i] = a[i] + b[i];
    }
}
```

Compile that with Homebrew Clang 22.1.4 at `-O3 -S` targeting `arm64-apple-darwin`. You get seventeen scalar instructions:

```assembly
_add4_c:
    ldr     s0, [x1]                    ; 1. Load a[0], b[0], add, store out[0].
    ldr     s1, [x2]
    fadd    s0, s0, s1
    str     s0, [x0]
    ldr     s0, [x1, #4]                ; 2. Must wait until out[0] commits: out might equal a + 1.
    ldr     s1, [x2, #4]
    fadd    s0, s0, s1
    str     s0, [x0, #4]
    ldr     s0, [x1, #8]                ; 3. Repeat scalar lane by lane for elements 2 and 3.
    ldr     s1, [x2, #8]
    fadd    s0, s0, s1
    str     s0, [x0, #8]
    ldr     s0, [x1, #12]
    ldr     s1, [x2, #12]
    fadd    s0, s0, s1
    str     s0, [x0, #12]
    ret
```

Now write the same operation in Vx and compile with `vxc 0.0.7 -O3 -c` on the same Apple M4:

```vx
// 1. `<4 x f32>` keeps the four-lane width in the type without decaying to a pointer.
// 2. `&mut` / `&` encode borrow-checked disjointness at the function boundary.
pub fn add4_vx(out: &mut <4 x f32>, a: &<4 x f32>, b: &<4 x f32>) -> void {
    *out = *a + *b;
}
```

You get five instructions:

```assembly
_add4_vx:
    ldr     q0, [x1]                    ; 1. Load all four floats of a in one 128-bit NEON load.
    ldr     q1, [x2]                    ; 2. Load all four floats of b.
    fadd.4s v0, v0, v1                  ; 3. Add all four lanes in one instruction.
    str     q0, [x0]                    ; 4. Store the full 16-byte result.
    ret
```

Call both functions 50 million times in a separate translation unit on this Apple M4 (median of five runs). The C version takes **46.96 ms**. Vx takes **33.76 ms** (1.39x faster), with less than a third of the instructions, zero `unsafe`, zero target-specific intrinsics, and zero compiler pragmas.

Clang did not miss an obvious optimization in `add4_c`. It obeyed ISO C. Under C23 §6.7.6.3, a parameter declared as `float out[4]` is adjusted to `float *out`, throwing away both the size and any disjointness contract.[^1] If the caller passed `add4_c(buf + 1, buf, other)`, storing `out[0]` modifies `a[1]` before iteration 1 reads it. Loading all four floats of `a` up front with `ldr q0, [x1]` would miscompile a legal C call. LLVM's SLP vectorizer had no choice but to serialize every lane. In `add4_vx`, the type carries both facts down to MLIR and LLVM IR: `<4 x f32>` lowers to a portable `vector<4xf32>`, while the borrow checker attaches `llvm.noalias` to `out` and `llvm.noalias, llvm.readonly` to `a` and `b`. (Write the same four-element loop in Rust over `&mut [f32; 4]` and `rustc 1.95.0 -C opt-level=3` emits the exact same five instructions.)

There is a stubborn misunderstanding in systems programming that if you want fast code, you have to drop down to C. The opposite is closer to the truth. C is not a high-level language, its type system is weak, and its machine model was built for a 1970s PDP-11 that no longer exists. Where C looks fast in production, it is usually hiding under handwritten assembly, architecture-specific intrinsics, or forty years of compiler crutches bolted onto GCC and LLVM to guess back facts the source language threw away. Literally every modern systems programming language with stronger static guarantees can perform better than C.

## Open the "fast C" repositories and look past the headers

Whenever this argument comes up, people reach for the same list of fast C software: `glibc`, FFmpeg, x264, `dav1d`, OpenBLAS, OpenSSL, GMP, and the top C entries on the Computer Language Benchmarks Game.

Read the source trees instead of the GitHub language badges. Almost none of their hot cycles run in portable ISO C.

Start with the Computer Language Benchmarks Game itself. In [vx-lang/SpeedTest](https://github.com/vx-lang/SpeedTest), we took the fastest C submission from the Benchmarks Game site for each of the ten tasks and timed them unchanged on an Intel Xeon 6975P-C.[^2] Open the C source files that represent "fast C" in that suite:

- **`fannkuchredux.gcc-6.c`** opens with `#include <smmintrin.h> /* SSE 4.1 */`, wraps GCC extensions in `#define ALIGN(n) __attribute__((aligned(n)))`, `#define LIKELY(x) __builtin_expect(!!(x), 1)`, and `__builtin_unreachable()`, and runs its permutation inner loop through `_mm_setr_epi8`, `_mm_movemask_epi8`, `__builtin_ctz`, `_mm_shuffle_epi8`, and `_mm_blendv_epi8` stuffed inside a preprocessor macro.[^3] It is x86 SSE4.1 assembly written in C call syntax. It will not even compile on Arm64.
- **`nbody.gcc-9.c`** includes `<x86intrin.h>` and computes gravitational pair distances with explicit `__m256d` registers, `_mm256_cvtpd_ps`, `_mm_rsqrt_ps`, `_mm256_hadd_pd`, `_mm256_permute2f128_pd`, and `_mm256_blend_pd`, plus `__attribute__((aligned(sizeof(__m256d))))` on stack arrays.[^4]
- **`spectralnorm.gcc-6.c`** includes `<x86intrin.h>`, hand-schedules a 4x4 block through `_mm256_permute_pd`, `_mm256_blend_pd`, `_mm_rcp_ps`, and `_mm256_unpacklo_pd`, and delegates parallelism to `#pragma omp parallel for schedule(static)`.[^5]
- **`mandelbrot.gcc-6.c`** uses `<emmintrin.h>`, non-standard GCC vector subscript indexing (`v[0][0]`), OpenMP, and compiles with `-O3 -ffast-math -fno-finite-math-only -march=native -mfpmath=sse -msse3 -fopenmp`.[^6]
- **`pidigits.gcc-2.c`** is the **only task out of ten** where C (GCC) finished first in our SpeedTest run. Read all 72 lines of it.[^7] It is a thin `for (;;)` loop calling `mpz_tdiv_q`, `mpz_mul_si`, `mpz_mul`, and `mpz_add` in **GMP**. GMP's speed does not come from C. Its low-level `mpn` core (`mpn_add_n`, `mpn_mul_1`, `mpn_addmul_1`, `mpn_divrem`) is written in architecture-specific handwritten assembly (`.asm` files under `mpn/x86_64/`) to control hardware carry chains and widening multipliers directly.[^8]

Production systems libraries follow the exact same pattern. C writes the option parser, the struct headers, and the ABI wrappers. Assembly runs the hot loops.

In multimedia, FFmpeg maintains an entire curriculum, the *FFmpeg School of Assembly Language* (`FFmpeg/asm-lessons`), explaining why the project refuses to rely on C autovectorization or even C SIMD intrinsics for hot codec kernels.[^9] Their stated numbers are blunt: handwritten assembly beats compiler-lowered C intrinsics by 10% to 15% because compilers spill vector registers under pressure, reload constants from memory, and re-schedule instructions around calling conventions that standalone assembly can bypass. As I covered in [Nothing in the Compiler Stack Is Disappearing]({% post_url 2026-12-22-nothing-in-the-compiler-stack-is-disappearing %}), `dav1d` ships over 150,000 lines of handwritten x86 and Arm assembly for the same reason, and `glibc` puts `memcpy`, `strcmp`, and `strlen` in multi-architecture `.S` files behind `IFUNC` dispatch.

In dense linear algebra, Kazushige Goto and Robert van de Geijn's 2008 GotoBLAS paper formalized the split that OpenBLAS and BLIS still run on today.[^10] C handles the outer cache-blocking loops and panel packing. The innermost `m_r x n_r` micro-kernel, where nearly all FLOPs happen, is written in hand-scheduled assembly so the output accumulator tile stays pinned in vector registers across the entire `k_c` reduction without spilling.

In cryptography, OpenSSL does not trust C compilers for either throughput or constant-time execution. Under `crypto/*/asm/`, it ships `perlasm`: Perl scripts that emit raw platform assembly (GAS, NASM, MASM) for AES-GCM, SHA-256, ChaCha20, and elliptic-curve field arithmetic.[^11] Putting those loops in C risks both slower vector utilization and compilers turning branchless bitmasks back into secret-dependent branches ([A Language Spec Has No Threat Model]({% post_url 2026-12-02-a-language-spec-has-no-threat-model %})).

C even hides under assembly when the programmer never typed a single intrinsic or linked a single `.S` file. Compile this five-line zero-fill loop with Clang 22.1.4 at `-O2`:

```c
#include <stddef.h>
#include <stdint.h>

void zero_bytes_c(uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = 0;
    }
}
```

Here is the entire function Clang emits:

```assembly
_zero_bytes_c:
    cbz     x1, LBB0_2                  ; 1. Skip call when n == 0.
    b       _bzero                      ; 2. Delete the C loop; tail-call libc's assembly.
LBB0_2:
    ret
```

LLVM's `LoopIdiomRecognize` pass pattern-matched the C loop, threw it away, replaced it with `@llvm.memset`, and lowered that to a tail call into `_bzero` inside Apple's `libsystem_platform.dylib`. That `_bzero` symbol is a handwritten ARM64 assembly routine using `dc zva` cache-line zeroing and unrolled `stp` stores.[^12] Pass `-fno-builtin` so Clang actually has to compile the C loop itself, and the three-instruction tail call expands into a 43-instruction manual NEON store loop without `dc zva`.

```mermaid
flowchart TD
    C["'Fast C' Codebase or Benchmark"]
    C --> P1["Handwritten .S / .asm / perlasm<br/>glibc, FFmpeg, dav1d, OpenBLAS, OpenSSL, GMP"]
    C --> P2["ISA Intrinsics + Non-Standard Extensions<br/>x86intrin.h, __builtin_expect, -ffast-math, OpenMP"]
    C --> P3["LoopIdiomRecognize Escape Hatch<br/>C byte loop deleted -> tail-call libc assembly"]
    C --> P4["Actual Portable ISO C Hot Loop"]
    P4 --> H1["Aliasing blindness -> 12-reg spills & 22 runtime checks"]
    P4 --> H2["Weak types & char* rules -> struct reloads & scalar loops"]
    P4 --> H3["Array decay -> lost lengths & serialized SLP lanes"]
```

When a language gets credit for speed on benchmarks that run inside GMP's assembly, FFmpeg's `.asm` files, `<x86intrin.h>` register scripts, and `libc`'s `_bzero`, we are not measuring C. We are measuring assembly with a C calling convention taped to the front.

## Built for a PDP-11, carried forward by legacy

In 2018, David Chisnall published *"C Is Not a Low-level Language"* in *ACM Queue* and *Communications of the ACM*, with the subtitle *"Your computer is not a fast PDP-11."*[^13] Modern processors run out-of-order pipelines, deep cache hierarchies, speculative execution, SIMD lanes, and heterogeneous accelerators. None of that resembles C's sequential, flat-memory abstract machine. I explored the hardware cost of simulating that abstract machine in silicon in [The World Would Be a Better Place Had Compiler Engineers Stepped Up]({% post_url 2026-09-28-had-compiler-engineers-stepped-up %}) and its blind spot around heterogeneous memory spaces in [Types Without Places, Places Without Types]({% post_url 2026-11-04-types-without-places %}).

The other half of the diagnosis gets far less attention, and for performance it hurts just as much: **C is not a high-level language either.**

An optimizing compiler needs one of two things from a source language. Either the language sits close enough to the actual silicon to name vector widths, alignment, memory hierarchies, and hardware collectives directly. Or it sits high enough above the silicon with a strong type system that lets the compiler *prove* non-aliasing, bounds, immutability, and data layout statically, then lower aggressively onto whatever hardware sits underneath.

C sits in the dead zone between the two. It cannot name modern hardware without dropping into vendor intrinsics. And its type system is too weak to let the compiler prove basic facts about ordinary programs.

Look at how that weakness entered the language. It was not a deliberate plan for twenty-first-century compiler optimization. It was a series of pragmatic 1972 hacks for a 16-bit DEC PDP-11 with tens of kilobytes of memory.

In his 1993 HOPL-II paper *"The Development of the C Language,"* Dennis Ritchie documented the exact moment array-to-pointer decay was born.[^14] C's predecessors, BCPL and B, stored every array as a physical pointer variable pointing to a separate data block. When Ritchie added `struct` to C to model Unix directory entries (`struct { int inumber; char name[14]; };`) on the PDP-11, storing a hidden pointer word inside every struct array broke raw copying and predictable memory layout. His fix was to store array elements inline and introduce a rule converting any array identifier in an expression into a pointer to its first element. Ritchie called it *"the crucial jump in the evolutionary chain between typeless BCPL and typed C."*

That 1972 shortcut solved PDP-11 directory layouts. It also amputated array lengths from C's type system for the next fifty-four years. You still cannot pass a fixed-size array by value to a C function without wrapping it in a `struct`, and writing `float out[4]` in a prototype compiles identically to `float *out`.

The rest of C's PDP-11 legacy compounds the damage:

- **Universal byte aliasing.** ISO C (§6.5p7) lets a pointer to a character type (`char *`, `signed char *`, `unsigned char *`, which includes `uint8_t *` on every mainstream platform) legally access the stored value of *any* object in memory.[^15] That single clause means any store through a byte pointer can overwrite any field of any struct in scope, including the pointer and length governing the loop itself.
- **Weak type boundaries.** `void *` converts implicitly to and from any object pointer type without a cast. Struct pointers carry no ownership, lifetime, or disjointness relation to the buffers they point to.
- **Null-terminated strings.** Strings carry no length in their type or representation. Computing length is `O(n)`. Autovectorizers cannot read 16 or 32 bytes ahead without risking a 4 KiB page-boundary fault, which pushes C string functions straight back into handwritten assembly.
- **Integer promotions and fragile arithmetic contracts.** Every type narrower than `int` silently promotes to `int`. Signed overflow is undefined behavior, unsigned overflow wraps modulo `2^N`, and neither tells the optimizer cleanly whether an index stays inside a slice bound.

Here is what C's weak type system costs on the simplest data structure in systems programming: a pointer-and-length slice.

```c
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *data;
    size_t len;
} ByteSlice;

// 1. Idiomatic C byte loop over a slice struct (XOR cipher / masking / framing).
void xor_slice_c(ByteSlice *s, uint8_t mask) {
    for (size_t i = 0; i < s->len; i++) {
        s->data[i] ^= mask;
    }
}

typedef struct {
    size_t *data;
    size_t len;
} SizeSlice;

// 2. No char* anywhere: plain 64-bit word elements matching the length field's type.
void scale_slice_c(SizeSlice *s, size_t k) {
    for (size_t i = 0; i < s->len; i++) {
        s->data[i] *= k;
    }
}
```

Compile both with Clang 22.1.4 at `-O3 -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize`. Both loops fail completely:

```text
exp.c:11:5: remark: loop not vectorized: Cannot vectorize uncountable loop [-Rpass-analysis=loop-vectorize]
exp.c:12:9: remark: loop not vectorized: cannot identify array bounds [-Rpass-analysis=loop-vectorize]
exp.c:23:5: remark: loop not vectorized: Cannot vectorize uncountable loop [-Rpass-analysis=loop-vectorize]
```

Here is the AArch64 assembly Clang emits for `xor_slice_c`:

```assembly
LBB0_2:
    ldr     x9, [x0]                    ; 1. Reload s->data on EVERY byte: uint8_t* may alias s->data.
    ldrb    w10, [x9, x8]               ; 2. Load 1 byte.
    eor     w10, w10, w1                ; 3. Scalar XOR.
    strb    w10, [x9, x8]               ; 4. Store 1 byte.
    add     x8, x8, #1
    ldr     x9, [x0, #8]                ; 5. Reload s->len on EVERY byte: uint8_t* may alias s->len.
    cmp     x8, x9
    b.lo    LBB0_2
```

One byte per iteration, with two extra loads from `*s` on every single byte.

And do not blame this solely on `uint8_t` being `unsigned char`. Look at `scale_slice_c`, which never touches a byte pointer at all:

```assembly
LBB1_2:
    ldr     x10, [x9, x8, lsl #3]       ; 1. Load s->data[i].
    mul     x10, x10, x1
    str     x10, [x9, x8, lsl #3]       ; 2. Store may legally overwrite s->len (both are size_t).
    add     x8, x8, #1
    ldr     x10, [x0, #8]               ; 3. So Clang reloads s->len on every iteration.
    cmp     x8, x10
    b.lo    LBB1_2
```

Because `s->data` has type `size_t *` and `s->len` has type `size_t`, Type-Based Alias Analysis says `s->data[i] *= k` might overwrite `s->len` mid-loop. ScalarEvolution cannot compute a trip count, so the loop becomes "uncountable" and stays 100% scalar.

Now write the exact same two loops in Vx over `SliceMut` (`core::slice`) and compile with `vxc 0.0.7 -O3 -c` on the same LLVM 22 backend:

```vx
import core::slice;

pub fn xor_slice_vx(s: &mut SliceMut<u8>, mask: u8) -> void {
    let n = s.len();
    for i in 0..n {
        s[i] = s[i] ^ mask;
    }
}

pub fn scale_slice_vx(s: &mut SliceMut<u64>, k: u64) -> void {
    let n = s.len();
    for i in 0..n {
        s[i] = s[i] * k;
    }
}
```

Because `&mut SliceMut<T>` hands LLVM an exclusive `llvm.noalias` slice header and the `0..n` loop proves every index in bounds, `vxc` loads `ptr` and `len` once before the loop, unrolls `xor_slice_vx` into **64 bytes per iteration** (`ldp q1, q2`, `ldp q3, q4`, four 16-byte NEON `eor.16b` instructions), and unrolls `scale_slice_vx` 4x with `ldp`/`stp` and zero reloads of `len`. (Safe Rust over `&mut [u8]` and `&mut [usize]` on `rustc 1.95.0 -C opt-level=3` emits the same 64 B/iter NEON and 4x unrolled loops.)

Timed across five runs (median reported) on Apple M4:

| Benchmark (Apple M4, LLVM 22 backend) | Idiomatic C (`clang 22.1.4 -O3`) | Vx (`vxc 0.0.7 -O3`) | C / Vx ratio |
| --- | ---: | ---: | ---: |
| `xor_slice` (1 MiB x 500 iters) | **138.75 ms** (1 B/iter + 2 reloads) | **6.72 ms** (64 B/iter NEON) | **20.6x slower** |
| `scale_slice` (128K `size_t`/`u64` x 1,000 iters) | **32.17 ms** (scalar + `len` reload) | **14.53 ms** (4x unrolled, 0 reloads) | **2.21x slower** |

Sure, an experienced C programmer knows the ritual to fix `xor_slice_c`: hoist `uint8_t *p = s->data; size_t n = s->len;` into local variables before the loop. Every C performance guide is full of rituals like that. Those rituals exist because C's types force programmers to manually hand-feed the optimizer facts that a real slice type encodes automatically.

## Forty years of compiler patches to rescue a weak type system

Because C did not change its core type system, compiler teams spent the next four decades building workarounds around it. Much of what systems engineers call "compiler optimization" (TBAA, pointer-escape analyses, speculative loop versioning, profile-guided specialization, non-standard attribute dialects) was invented or heavily engineered specifically to keep C programs from crawling.

The aliasing war started in the 1980s, when Fortran compilers routinely beat C compilers on numerical loops. Fortran's standard (today ISO/IEC 1539-1:2018 §15.5.2.13) makes non-aliasing the default contract on subprogram dummy arguments unless explicitly marked otherwise.[^16] In 1987–1988, the ANSI X3J11 committee tried to close that gap by adding a `noalias` type qualifier to draft C89.

Dennis Ritchie killed it in March 1988 with a famous public comment to X3J11: *"Noalias must go. This is non-negotiable."*[^17] Ritchie was right on the technical point he raised: `noalias` tried to attach a relational property between access paths onto the type of the pointed-to object, which broke standard library prototypes and C's qualifier rules. But removing `noalias` left C with no way to express non-aliasing at all for another eleven years.

In 1995, Bill Homer submitted WG14 N448 (*"Restricted Pointers"*), which finally landed in ISO C99 §6.7.3.1 as `restrict`.[^18] Every design flaw of a bolt-on patch shows up in `restrict`:

- Opt-in rather than default, so almost every existing C API leaves it off.
- Completely unchecked by the compiler, turning a single mistaken annotation into silent undefined behavior.
- Never adopted into ISO C++ (compilers only accept vendor-specific `__restrict` / `__restrict__`).
- Unusable across struct fields in the way ownership types work without fragile provenance rules that still trip up LLVM's own `noalias` metadata passes.

Even `const` in C fails to give the compiler immutability. Programmers assume `const float *gain` means `*gain` does not change while the function runs. It means no such thing. In ISO C, `const` restricts writes through *that specific pointer expression*, while another non-`const` pointer of the same type can legally point to the exact same address and mutate it.

Compile this three-line gain loop with Clang 22.1.4 `-O3`:

```c
void apply_gain_c(const float *gain, float *samples, size_t n) {
    for (size_t i = 0; i < n; i++) {
        samples[i] *= *gain;
    }
}
```

Because `samples[i]` could overwrite `*gain`, Clang cannot simply hoist `ldr s0, [x0]` once and run a vector loop. It has to emit a runtime range check testing whether `gain` lies inside `[samples, samples + n)`:

```assembly
_apply_gain_c:
    cbz     x2, LBB2_7
    cmp     x2, #4
    b.lo    LBB2_4                      ; 1. Short slices fall straight into the scalar loop.
    add     x8, x0, #4
    cmp     x1, x8                      ; 2. Runtime alias check: does gain overlap samples?
    b.hs    LBB2_8
    add     x8, x1, x2, lsl #2
    cmp     x0, x8
    b.hs    LBB2_8
LBB2_4:                                 ; 3. Scalar fallback loop if overlap check fails (or n < 4):
    ...
LBB2_6:
    ldr     s0, [x0]                    ; 4. Reload *gain on EVERY iteration.
    ldr     s1, [x8]
    fmul    s0, s0, s1
    str     s0, [x8], #4
    subs    x9, x9, #1
    b.ne    LBB2_6
```

In Vx's `apply_gain_vx(gain: &f32, samples: &mut SliceMut<f32>)`, `&f32` carries `llvm.noalias, llvm.readonly` and `&mut SliceMut<f32>` carries `llvm.noalias`. `vxc 0.0.7 -O3` emits `ldr s0, [x0]` once at instruction five, skips the overlap guard entirely, vectorizes to 16 floats per iteration (`fmul.4s`), and never reloads `*gain` even in the scalar tail. (`rustc` emits the same single-load hoist over `&f32` and `&mut [f32]`.)

That single-pointer overlap check looks cheap in a toy two-argument function. Now watch what happens in realistic numerical, signal-processing, or ML code where a loop reads four arrays and writes four arrays.

```c
// 4 output arrays + 4 input arrays. Every pair involving an output might alias in ISO C.
void multi4_clean_c(float *out0, float *out1, float *out2, float *out3,
                    const float *a, const float *b, const float *c, const float *d,
                    size_t n) {
    for (size_t i = 0; i < n; i++) {
        float x = a[i] + b[i];
        float y = c[i] + d[i];
        out0[i] = x + y;
        out1[i] = x - y;
        out2[i] = x * y;
        out3[i] = a[i] * d[i];
    }
}
```

With `w` output pointers and `r` input pointers, proving independence at runtime requires checking `w(w - 1) / 2 + w * r` overlapping address intervals. For `w = 4` and `r = 4`, that is **22 pairwise interval checks**.

Compile `multi4_clean_c` with Clang 22.1.4 `-O3`. Here is what the compiler actually has to emit just to recover what a typed slice language knows for free:

```assembly
_multi4_clean_c:
    sub     sp, sp, #128                ; 1. Allocate a 128-byte stack frame just for alias checks.
    stp     x28, x27, [sp, #32]         ; 2. Spill TWELVE callee-saved registers (x19..x30)!
    stp     x26, x25, [sp, #48]
    stp     x24, x23, [sp, #64]
    stp     x22, x21, [sp, #80]
    stp     x20, x19, [sp, #96]
    stp     x29, x30, [sp, #112]
    ldr     x8, [sp, #128]
    cbz     x8, LBB0_5
    cmp     x8, #32                     ; 3. Vectorization threshold raised from 4 to 32!
    b.hs    LBB0_6                      ;    Any n in [4, 31] runs 100% scalar.
    ...
LBB0_6:
    ; 4. 22 pairwise interval comparisons (cmp / ccmp / cset) spilling 5 more booleans
    ;    to [sp, #8..#24] because even hijacking x30 ran out of integer registers,
    ;    followed by 22 conditional tbnz branches before the first vector instruction runs.
```

Compare the binary footprint and measured runtime (median of three runs on Apple M4) against two baselines: the same C loop decorated with eight `restrict` keywords (`multi4_clean_restrict_c`), and safe Rust taking `&mut [f32]` / `&[f32]` slices (`multi4_clean_rs`):

| Metric / Array length `n` | Plain C (`clang 22.1.4 -O3`) | C + 8x `restrict` | Safe Rust (`rustc 1.95.0 -O`) | Plain C / Rust |
| --- | ---: | ---: | ---: | ---: |
| Emitted code size | **187 insns (748 B)** | 65 insns (260 B) | **65 insns (260 B)** | **2.88x larger** |
| Stack spills / runtime alias checks | **128 B frame, 12 regs, 22 checks** | 16 B frame, 2 regs, 0 checks | **16 B frame, 2 regs, 0 checks** | — |
| Minimum vector trip count | **`n >= 32`** | `n >= 4` | **`n >= 4`** | — |
| `n = 16` (10M calls) | **110.27 ms** | 31.36 ms | **30.79 ms** | **3.58x slower** |
| `n = 28` (10M calls) | **183.59 ms** | 47.34 ms | **47.17 ms** | **3.89x slower** |
| `n = 64` (5M calls) | **72.36 ms** | 51.01 ms | **50.84 ms** | **1.42x slower** |
| `n = 256` (1M calls) | **43.02 ms** | 41.21 ms | **41.36 ms** | **1.04x slower** |

Safe Rust compiles to the **exact same 65 instructions (260 bytes)** as hand-annotated `restrict` C, with zero runtime alias checks and zero undefined-behavior traps. Plain C expands to 187 instructions, burns 128 bytes of stack and 12 register spills on every call, refuses to vectorize altogether below `n = 32` (running **3.89x slower** at `n = 28`), and still runs **1.42x slower** at `n = 64` even when it enters the vector loop because the 22-branch prologue eats the win. (I kept Rust rather than Vx for this eight-buffer table on purpose: in `vxc 0.0.7`, `SliceMut<f32>` is still a library struct wrapping a raw `*mut f32` field, and host-side `memref` lowering in MLIR currently drops `llvm.noalias` when unpacking a five-argument descriptor, a pass gap `VxLowering.cpp` already patches for GPU kernels, and a neat reminder that type-level guarantees only pay off when every lowering step carries them all the way to LLVM IR.)

Push past a few more buffers and the runtime-check crutch breaks completely. Inside LLVM's `LoopAccessAnalysis`, runtime disambiguation is gated by hard caps (`-runtime-memory-check-threshold`, defaulting to 8 for general loop passes, and `-vectorize-memory-check-threshold`, defaulting to 128 for the loop vectorizer).[^19] Write a stencil with 12 output arrays and 6 input arrays (`12 * 11 / 2 + 12 * 6 = 138` pairs) and compile with Clang 22.1.4 `-O3 -Rpass-analysis=loop-vectorize`. LLVM gives up and prints this verbatim plea:

```text
remark: loop not vectorized: too many memory checks needed; allow reordering by
specifying '#pragma clang loop vectorize(enable)' before the loop; if the arrays
will always be independent, specify '#pragma clang loop vectorize(assume_safety)'
before the loop or provide the '__restrict__' qualifier with the independent array
arguments -- erroneous results will occur if these options are incorrectly applied
```

Read that last clause again: *"erroneous results will occur if these options are incorrectly applied."* That is C performance engineering in one sentence. The compiler cannot prove a basic disjointness invariant from your types, so it throws up its hands and asks you to sign a liability waiver in `#pragma` syntax.

Aliasing is only one shelf of the forty-year crutch museum. Look at GCC's attribute reference and Clang's builtin catalog: `__attribute__((pure))`, `__attribute__((const))`, `__attribute__((malloc))`, `__attribute__((nonnull))`, `__attribute__((aligned))`, `__attribute__((hot))`, `__builtin_expect`, `__builtin_unreachable`, `__builtin_assume_aligned`, `-fstrict-aliasing`, `-ffast-math`, ThinLTO, and PGO.[^20] I cataloged how programmer annotations act as apologies for discarded facts in [An Optimization Belongs Where Its Facts Live]({% post_url 2026-10-21-an-optimization-belongs-where-its-facts-live %}). In C, those crutches are not optional polish. They are load-bearing scaffolding holding up the illusion that C is natively fast.

## What happens when you time C against modern systems languages

Take the claims out of isolated micro-loops and look at a full ten-task benchmark suite.

In [vx-lang/SpeedTest](https://github.com/vx-lang/SpeedTest) (measured December 7, 2026 on an Intel Xeon 6975P-C running Ubuntu 26.04 LTS, pinned to 4 CPUs via `taskset -c 8,9,11,12`, with SHA-256 output verification on every run), we built and timed the fastest site programs from the Computer Language Benchmarks Game across eight languages: GCC 15.2.0 (`C`), Clang 22.1.8 (`C`), `g++` 15.2.0 (`C++`), `rustc` 1.98.1 (`Rust`), OpenJDK 25.0.5.1 (`Java`), OCaml 5.4.0, Python 3.14.4, and `vxc -O3` (`Vx`, the systems language I am building).[^2] Every native language compiled with `-march=native` (`-C target-cpu=native` for Rust).

Here is the overall geometric mean of each language's median time divided by the fastest time on each task (`1.000` means fastest on all ten tasks):

| Rank | Language | Compiler / runtime | Geometric mean (`time / fastest`) | Fastest in |
| ---: | --- | --- | ---: | ---: |
| 1 | **Vx** | `vxc -O3` | **1.005** | **6 of 10** |
| 2 | **C++** | `g++ 15.2.0 -march=native` | **1.175** | **2 of 10** |
| 3 | **Rust** | `rustc 1.98.1 -C target-cpu=native` | **1.181** | **1 of 10** |
| 4 | **C (gcc)** | `gcc 15.2.0 -march=native` | **1.239** | **1 of 10** |
| 5 | **C (clang)** | `clang 22.1.8 -march=native` | **1.392** | **0 of 10** |
| 6 | Java | OpenJDK 25.0.5.1 | 3.802 | 0 of 10 |
| 7 | OCaml | OCaml 5.4.0 | 4.652 | 0 of 10 |
| 8 | Python | Python 3.14.4 `-OO` | 26.937 | 0 of 10 |

Before you even look at Vx, **C finishes fourth under GCC and fifth under Clang.** Both C++ (`1.175`) and Rust (`1.181`) beat both GCC-C (`1.239`) and Clang-C (`1.392`) across the ten tasks, even though the C entries are already stuffed with `<x86intrin.h>`, `<smmintrin.h>`, OpenMP pragmas, and `-ffast-math`.

Now look at the per-task medians (in seconds) across the five compiled systems entries:

| Task | C (gcc 15.2) | C (clang 22.1.8) | C++ (g++ 15.2) | Rust (1.98.1) | Vx (`vxc -O3`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `binary-trees` | 0.647 | 0.947 | 0.534 | 0.844 | **0.533** |
| `fannkuch-redux` | 2.192 | 1.983 | 3.258 | 3.307 | **1.980** |
| `fasta` | 0.710 | 0.710 | 0.646 | 0.650 | **0.507** |
| `k-nucleotide` | 1.671 | 3.638 | 1.000 | 0.968 | **0.904** |
| `mandelbrot` | 0.666 | 0.697 | **0.512** | 0.558 | 0.528 |
| `n-body` | 1.381 | 1.429 | 1.361 | 1.454 | **1.306** |
| `pidigits` | **0.510** | 0.510 | 0.571 | 0.562 | 0.513 |
| `regex-redux` | 0.736 | 0.734 | 0.912 | **0.659** | 0.660 |
| `reverse-complement` | 0.714 | 0.704 | 0.789 | 0.627 | **0.587** |
| `spectral-norm` | 0.211 | 0.220 | **0.161** | 0.163 | 0.163 |

The individual rows show why:

- **`pidigits` (`0.510 s` C vs `0.513 s` Vx):** C's sole win out of ten tasks. As we saw in `pidigits.gcc-2.c`, both programs spend almost all their execution time inside GMP's handwritten assembly `mpn` routines via FFI.
- **`binary-trees` (`0.533 s` Vx vs `0.647 s` C gcc / `0.947 s` C clang):** Vx stores nodes in a typed `RefArena` and emits `noalias` on `&` parameters (`vx-lang/Vx#4632`), so tree-building functions read the arena's fields once instead of reloading them after every call, paired with two-level recursive self-inlining (`vx-lang/Vx#4420`).[^21] C's APR pool pointers carry no such guarantee.
- **`fasta` (`0.507 s` Vx vs `0.710 s` C gcc/clang, 29% faster on one thread):** The bottleneck is the serial LCG chain `(s * IA + IC) % IM`. Because `vxc` proves that `s * IA + IC` stays below `2^32` from the modulo bound (`vx-lang/Vx#4752`), it lowers the remainder to two back-to-back multiplies instead of three.[^21] C's integer types never gave GCC or Clang that range proof.
- **`k-nucleotide` (`0.904 s` Vx vs `1.671 s` C gcc / `3.638 s` C clang):** In C, generic hash tables mean preprocessor macro code generation (`khash.h`), weak inlining boundaries, and wide compiler variance (Clang takes more than 2x longer than GCC on the same file). Typed generics in C++ (`1.000 s`), Rust (`0.968 s`), and Vx (`0.904 s`) all beat GCC-C by 40% or more, with Vx adding portable 16-byte vector lookups.
- **`n-body` (`1.306 s` Vx vs `1.381 s` C gcc) and `fannkuch-redux` (`1.980 s` Vx vs `2.192 s` C gcc):** Instead of non-portable `<x86intrin.h>` and `<smmintrin.h>` register scripts, Vx models vectors directly in the type system (`<4 x f64>`, `<16 x u8>`) with portable operations (`lookup_or_zero` lowering to `pshufb`, `rsqrt_estimate` lowering to `vrsqrt14pd`) and lets the compiler enforce 64-byte loop alignment on x86-64 (`vx-lang/Vx#4794`).[^21]

`binary-trees` and `fannkuch-redux` are effective ties (within 0.2% of C++ and Clang-C respectively), `mandelbrot` goes to C++ (`0.512 s` vs `0.528 s`), `spectral-norm` goes to C++ (`0.161 s` vs `0.163 s`), and `regex-redux` goes to Rust (`0.659 s` vs `0.660 s`), where every top entry delegates regex matching to PCRE2's JIT. Even discounting every Vx row completely, the C entries lose on geometric mean to both C++ and Rust while leaning on x86 intrinsics and GMP assembly.

## Better typing guarantees produce better optimizations

The reason modern systems languages can beat C is structural, not accidental. Compilers transform programs by applying rewrites whose legality depends on static facts. Every time a language pushes a fact out of the type system and into a comment, a naming convention, or an unchecked `#pragma`, the optimizer loses leverage.

Four categories of static guarantees decide most of the performance gap between C and modern systems languages:

1. **Disjointness and mutability in the type.** When unique mutable references (`&mut T`, `&mut Tensor`, Fortran dummy arguments) forbid aliasing by construction, the compiler emits `noalias` unconditionally. That single invariant deletes `O(w^2 + w * r)` runtime overlap checks, eliminates 12-register prologue spills, drops minimum vectorization trip counts back to the hardware SIMD width, and stops inner loops from reloading struct headers on every iteration. And unlike `restrict`, the type checker rejects violations at compile time instead of turning them into silent miscompilations.
2. **Lengths and bounds attached to data.** A slice `&[T]`, fixed array `&[T; N]`, or shaped tensor carries its extent across every function boundary. Array-to-pointer decay disappears. Vectorizers see contiguous 16-byte or 32-byte loads immediately, counted loops stay countable, and string operations stop scanning for sentinel null bytes that block wide SIMD loads at 4 KiB page edges.
3. **First-class portable vectors and data layouts.** Modern CPUs have 128-bit NEON, 256-bit AVX2, and 512-bit AVX-512 registers. C has no standard portable vector type, so performance-critical C forks into `#ifdef __AVX512F__` / `#ifdef __ARM_NEON` intrinsic islands that freeze code to one ISA and fight the compiler's register allocator. Putting `<N x T>` vectors (`add4_vx`), alignment, and explicit memory spaces (host DRAM, GPU shared memory, accelerator HBM) into the language lets one typed source program lower cleanly across architectures.
4. **Checked value and range invariants instead of UB traps.** When range constraints, non-nullness, and algebraic properties live in types and structured loop constructs rather than unchecked assumptions (`[[assume]]`, signed-overflow UB), compilers get the strength reductions (`fasta`'s two-multiply modulo) and dead-branch eliminations without turning defensive checks into security holes.

C still dominates large stretches of systems infrastructure, and it is not vanishing tomorrow. Operating system kernels, POSIX interfaces, and foreign-function boundaries speak the C ABI. Rewriting deployed C infrastructure carries real operational and bug-parity costs ([A Rewrite Without Bug Parity Is an Outage]({% post_url 2026-12-13-a-rewrite-without-bug-parity-is-an-outage %})).

Just stop mistaking ABI inertia for a performance advantage. Better typing guarantees give you better abstractions and better optimizations. Once a systems language hands those guarantees to the compiler instead of hiding behind raw pointers and unchecked pragmas, it does not merely match C. It beats it.

---

## References

[^1]: **ISO/IEC 9899:2024 (C23), §6.7.6.3 "Function declarators" (Paragraph 7).** Specifies that a parameter declaration of "array of *type*" is adjusted to "qualified pointer to *type*", stripping array bounds from function parameter types. ([WG14 N3220 Working Draft PDF](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3220.pdf))

[^2]: **`vx-lang/SpeedTest`, Benchmarks Game 10-task comparison (2026-12-07 run).** Timed on an Intel Xeon 6975P-C (16 CPUs, 61.8 GiB RAM, Ubuntu 26.04 LTS, Linux 7.0.0-1014-aws), pinned to 4 CPUs via `taskset -c 8,9,11,12`, comparing GCC 15.2.0, Clang 22.1.8, `g++` 15.2.0, `rustc` 1.98.1, OpenJDK 25.0.5.1, OCaml 5.4.0, Python 3.14.4, and `vxc -O3`. ([Repository README](https://github.com/vx-lang/SpeedTest/blob/main/README.md), [Benchmarks Game Suite Notes](https://github.com/vx-lang/SpeedTest/blob/main/suites/benchmarksgame/README.md))

[^3]: **Computer Language Benchmarks Game, `fannkuchredux.gcc-6.c` (Ilya Kurdyukov).** Uses `<smmintrin.h>` SSE 4.1 intrinsics (`_mm_shuffle_epi8`, `_mm_blendv_epi8`, `_mm_movemask_epi8`), `__attribute__((aligned(16)))`, `__builtin_expect`, `__builtin_unreachable`, and `__builtin_ctz`. ([Source in SpeedTest](https://github.com/vx-lang/SpeedTest/blob/main/suites/benchmarksgame/fannkuchredux/c/fannkuchredux.gcc-6.c))

[^4]: **Computer Language Benchmarks Game, `nbody.gcc-9.c` (Miles).** Uses `<x86intrin.h>` AVX/SSE intrinsics (`__m256d`, `_mm_rsqrt_ps`, `_mm256_hadd_pd`, `_mm256_permute2f128_pd`, `_mm256_blend_pd`) and aligned stack buffers for the inner physics loop. ([Source in SpeedTest](https://github.com/vx-lang/SpeedTest/blob/main/suites/benchmarksgame/nbody/c/nbody.gcc-9.c))

[^5]: **Computer Language Benchmarks Game, `spectralnorm.gcc-6.c` (Miles).** Implements its 4x4 matrix-vector kernel via `<x86intrin.h>` AVX intrinsics (`_mm256_permute_pd`, `_mm_rcp_ps`, `_mm256_blend_pd`, `_mm256_unpacklo_pd`) and `#pragma omp parallel for schedule(static)`. ([Source in SpeedTest](https://github.com/vx-lang/SpeedTest/blob/main/suites/benchmarksgame/spectralnorm/c/spectralnorm.gcc-6.c))

[^6]: **Computer Language Benchmarks Game, `mandelbrot.gcc-6.c` (Kevin Miller).** Uses `<emmintrin.h>` SSE2 types, GCC vector subscript extensions, OpenMP, and compiles with `-O3 -ffast-math -fno-finite-math-only -march=native -mfpmath=sse -msse3 -fopenmp`. ([Source in SpeedTest](https://github.com/vx-lang/SpeedTest/blob/main/suites/benchmarksgame/mandelbrot/c/mandelbrot.gcc-6.c))

[^7]: **Computer Language Benchmarks Game, `pidigits.gcc-2.c` (Michael Ganss / Mr Ledrug).** 72-line C driver delegating all arbitrary-precision arithmetic (`mpz_tdiv_q`, `mpz_mul_si`, `mpz_mul`, `mpz_add`, `mpz_cmp`) to GNU GMP (`<gmp.h>`). ([Source in SpeedTest](https://github.com/vx-lang/SpeedTest/blob/main/suites/benchmarksgame/pidigits/c/pidigits.gcc-2.c))

[^8]: **GNU Multiple Precision Arithmetic Library (GMP), *"Low-level Functions (`mpn`)"* and *"Assembly Coding"* Manuals.** Documents the `mpn` limb-level layer whose inner arithmetic loops (`mpn_add_n`, `mpn_mul_1`, `mpn_addmul_1`, `mpn_divrem`) are implemented in architecture-specific assembly across x86-64, Arm, and other targets. ([Low-level Functions](https://gmplib.org/manual/Low_002dlevel-Functions), [Assembly Coding](https://gmplib.org/manual/Assembly-Coding))

[^9]: **FFmpeg Project, *FFmpeg School of Assembly Language* (`FFmpeg/asm-lessons`).** Documents FFmpeg's rationale for writing hot multimedia kernels in handwritten SIMD assembly rather than C autovectorization or C compiler intrinsics, citing a typical 10–15% performance gap from register spilling, constant reloads, and compiler scheduling interference. ([GitHub](https://github.com/FFmpeg/asm-lessons))

[^10]: **Kazushige Goto and Robert A. van de Geijn, *"Anatomy of High-Performance Matrix Multiplication,"* ACM Transactions on Mathematical Software (TOMS), 34(3), Article 12, May 2008.** Establishes the layered cache-blocking macro-kernel and handwritten assembly register micro-kernel architecture behind GotoBLAS, OpenBLAS, and BLIS. ([DOI: 10.1145/1356052.1356053](https://doi.org/10.1145/1356052.1356053))

[^11]: **OpenSSL Project, `crypto/perlasm/` Assembly Generation Framework.** Generates platform-specific assembly (`x86_64-xlate.pl`, `arm-xlate.pl`) for AES-GCM, SHA-256, ChaCha20, and elliptic-curve primitives to guarantee both peak SIMD throughput and constant-time execution immune to C optimizer transformations. ([GitHub](https://github.com/openssl/openssl/tree/master/crypto/perlasm))

[^12]: **LLVM 22.1.4, `llvm/lib/Transforms/Scalar/LoopIdiomRecognize.cpp`.** Recognizes idiomatic C byte-fill and copy loops and replaces them with `@llvm.memset` / `@llvm.memcpy` calls lowered to target `libc` assembly (`_bzero` / `_memcpy`). ([GitHub](https://github.com/llvm/llvm-project/blob/llvmorg-22.1.4/llvm/lib/Transforms/Scalar/LoopIdiomRecognize.cpp))

[^13]: **David Chisnall, *"C Is Not a Low-level Language: Your computer is not a fast PDP-11,"* ACM Queue 16(2), March–April 2018; Communications of the ACM 61(7), July 2018.** Analyzes the widening mismatch between C's PDP-11 abstract machine and modern multicore, out-of-order, cached hardware. ([DOI: 10.1145/3209212](https://doi.org/10.1145/3209212))

[^14]: **Dennis M. Ritchie, *"The Development of the C Language,"* ACM SIGPLAN History of Programming Languages (HOPL-II), 1993.** Explains how eliminating B/BCPL's stored pointer word for struct arrays on the PDP-11 led directly to C's array-to-pointer decay rule. ([DOI: 10.1145/154766.155580](https://doi.org/10.1145/154766.155580), [Bell Labs PDF](https://www.nokia.com/bell-labs/about/dennis-m-ritchie/chist.pdf))

[^15]: **ISO/IEC 9899:2024 (C23), §6.5 "Expressions" (Paragraph 7).** Permits an object's stored value to be accessed through an lvalue of character type (`char`, `signed char`, `unsigned char`), forcing compilers to assume byte pointers may alias any object in memory. ([WG14 N3220 Working Draft PDF](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3220.pdf))

[^16]: **ISO/IEC 1539-1:2018 (Fortran 2018), §15.5.2.13 "Restrictions on entities associated with dummy arguments."** Prohibits modifying an entity associated with a dummy argument through another dummy argument in the same subprogram unless explicitly declared otherwise, giving Fortran compilers default non-aliasing guarantees. ([J3/18-007r1 Fortran 2018 Interpretation Document](https://j3-fortran.org/doc/year/18/18-007r1.pdf))

[^17]: **Dennis M. Ritchie, *"noalias comments to X3J11,"* March 1988 (`comp.lang.c`).** Technical critique of X3J11's proposed `noalias` type qualifier concluding *"Noalias must go. This is non-negotiable,"* which led the committee to drop `noalias` from ANSI C89. ([Lysator Archive](https://www.lysator.liu.se/c/dmr-on-qualifiers.html))

[^18]: **Bill Homer, WG14 N448 *"Restricted Pointers"* (1995), standardized in ISO/IEC 9899:1999 (C99) §6.7.3.1.** Introduces the opt-in, unchecked `restrict` pointer qualifier to recover Fortran-like non-aliasing facts in C. ([WG14 N448 PDF](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n448.pdf))

[^19]: **LLVM 22.1.4, `llvm/lib/Analysis/LoopAccessAnalysis.cpp` and `llvm/lib/Transforms/Vectorize/LoopVectorize.cpp`.** Defines `-runtime-memory-check-threshold` (default `8`) and `-vectorize-memory-check-threshold` (default `128`), gating loop vectorization when C pointer ambiguity produces too many pairwise runtime overlap checks. ([LoopAccessAnalysis.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-22.1.4/llvm/lib/Analysis/LoopAccessAnalysis.cpp))

[^20]: **GNU Compiler Collection (GCC) Manual, *"Common Function Attributes"* and *"Other Built-in Functions Provided by GCC."*** Documents `pure`, `const`, `malloc`, `nonnull`, `aligned`, `hot`, `__builtin_expect`, `__builtin_unreachable`, and `__builtin_assume_aligned`. ([GCC Function Attributes](https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html))

[^21]: **Vx Compiler Performance Changes Documented in `vx-lang/SpeedTest`.** Tracks `&`-parameter `noalias` emission (`vx-lang/Vx#4632`), two-level self-recursion inlining (`vx-lang/Vx#4420`), value-range LCG modulo strength reduction (`vx-lang/Vx#4752`), and 64-byte loop alignment on x86-64 (`vx-lang/Vx#4794`). ([SpeedTest Suite README](https://github.com/vx-lang/SpeedTest/blob/main/suites/benchmarksgame/README.md))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini Neon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above. All local C, Vx, Rust, and AArch64 assembly benchmarks were compiled and measured on macOS arm64 (Apple M4) using Homebrew Clang/LLVM 22.1.4, `vxc` 0.0.7, and `rustc` 1.95.0. Vx is my own project, so discount the Vx and SpeedTest paragraphs accordingly.*
