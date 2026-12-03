---
title: "A Language Spec Has No Threat Model"
date: 2026-12-02 19:00:00 -0800
categories: [Systems, Compilers]
tags: [compilers, llvm, security, undefined-behavior, c, cryptography, side-channels, mte, lto]
mermaid: true
---

Here is a bounds check written for two 32-bit dimensions arriving in a network packet header:

```c
// 1. Reject non-positive dimensions from the wire.
// 2. Multiply, then divide back to check whether the 32-bit product wrapped.
int check_extent(int count, int stride) {
    if (count <= 0 || stride <= 0) return -1;
    int bytes = count * stride;
    if (bytes / stride != count) return -1;
    return bytes;
}
```

Compile that with `clang -O2 -Wall -Wextra` on LLVM 22.1.4. Clang prints zero warnings. And here is the entire function after optimization:

```llvm
define dso_local range(i32 -1, -2147483648) i32 @check_extent(i32 noundef %count, i32 noundef %stride) {
  %c     = icmp slt i32 %count, 1
  %s     = icmp slt i32 %stride, 1
  %bad   = or i1 %c, %s
  %bytes = mul nuw nsw i32 %stride, %count     ; 1. Signed multiply marked no-signed-wrap.
  %res   = select i1 %bad, i32 -1, i32 %bytes  ; 2. The division check is completely gone.
  ret i32 %res
}
```

The division and the inequality test vanished. If an attacker sends `count = 50000` and `stride = 50000`, the hardware `imull` wraps in 32-bit two's complement to `-1794967296`. `check_extent` skips the `-1` error path and returns `-1794967296`. Any caller that tests `if (len == -1)` and passes `len` to `malloc((size_t)len)` or `memcpy` converts that negative `int` into `18446744071914584320`, turning a sanity check into an allocation bug or a wild write.

Look closer at the function header LLVM emitted: `range(i32 -1, -2147483648)`. In LLVM's half-open `ConstantRange` notation, that attribute tells the rest of the module that `@check_extent` can only ever return values in `[-1, 2147483647]`. Even if you mark `check_extent` `__attribute__((noinline))` and write a defensive caller that checks `if (n < -1) abort();`, LLVM's interprocedural range propagation reads that return attribute across the call site and deletes the caller's fallback branch too.

Nothing in LLVM miscompiled this code. Every pass acted within ISO C. The vulnerability exists because the programmer wrote a defense against *malicious input* in a language whose specification assumes inputs that trigger undefined corner cases never happen. A language spec defines an abstract machine on valid executions. It has no threat model.

```mermaid
flowchart TD
    subgraph SRC["Defensive Intent in C / C++ Source"]
        S1["Post-hoc overflow & pointer wrap checks"]
        S2["Stack secret scrubbing (memset / wipe loop)"]
        S3["Byte-exact loops & short-circuit == chains"]
        S4["Branchless constant-time bitmasks"]
    end

    subgraph PASS["Standard-Compliant LLVM 22 Passes"]
        P1["InstCombine + CorrelatedValuePropagation (nsw / inbounds -> poison)"]
        P2["LoopIdiomRecognize + PostOrderFunctionAttrs + DeadStoreElimination"]
        P3["LoopIdiomRecognize + MergeICmps + ExpandMemCmp"]
        P4["InstCombine (mask -> select i1) + LoopVectorize + SelectionDAG"]
    end

    subgraph HW["Physical Machine Outcome"]
        H1["Guard branches deleted, negative wrap escapes"]
        H2["Stores & noinline calls deleted before ret"]
        H3["16/32-byte SIMD over-reads fault MTE / CHERI"]
        H4["Secret-dependent je / beqz jumps emitted"]
    end

    S1 --> P1 --> H1
    S2 --> P2 --> H2
    S3 --> P3 --> H3
    S4 --> P4 --> H4
```

## Why `-fwrapv` is a half-fix

C and C++ define execution on an abstract machine through two rules that drive almost every mid-end optimization.[^1] The **as-if rule** (C23 §5.1.2.4) lets the compiler replace any code sequence with another that produces the same observable behavior (volatile accesses and I/O) on defined executions. **Undefined behavior** (§3.4.3) bounds the domain of those executions: when an expression overflows a signed integer, dereferences a null pointer, or steps a pointer more than one element past an allocation, the standard places no requirements on the program.

An optimizer reads those two rules backwards. Because undefined behavior never has to be preserved, any path that inevitably executes UB is unreachable, and any check that could only fail *after* UB has occurred folds to a constant.

In LLVM IR, signed C arithmetic carries the `nsw` (*no signed wrap*) flag, and pointer arithmetic carries `inbounds`.[^2] Overflowing an `nsw` instruction produces `poison`. Inside `check_extent`, `InstCombine` applies the exact identity `(X *nsw Y) sdiv Y -> X` (valid whenever `Y != 0` because signed overflow is `poison`), turning `bytes / stride != count` into `count != count`, which folds to `false`.

Security checks fail uniquely hard under this rule because of what they test. Ordinary business logic almost never asks whether adding a non-negative offset makes a size smaller, or whether dividing a product by one factor fails to recover the other. The *only* inputs on which those checks trigger are adversarial inputs attempting to wrap an allocation size, and those are the exact inputs the C standard gives the compiler permission to ignore.

When teams get bitten by this, someone inevitably adds `-fwrapv` to `CFLAGS` and declares integer and pointer bounds checks fixed. I hate seeing `-fwrapv` treated as a blanket cure for wraparound guards. This is a trap.

Put an integer wrap check and a pointer wrap check in the same file and compile them side by side:

```c
// 1. Signed integer wrap check.
int check_add_wrap(int size, int offset) {
    if (offset < 0) return -1;
    if (size + offset < size) return -1;
    return size + offset;
}

// 2. Pointer address-space wrap check.
int check_ptr_wrap(const char *buf, size_t len) {
    if (buf + len < buf) return -1;
    return 0;
}
```

`-fwrapv` defines signed integer overflow as two's-complement wraparound, stripping `nsw` from `add i32`. It does *nothing* to pointer provenance or `getelementptr inbounds`. Under `clang -O2 -fwrapv`, `check_add_wrap` keeps its `icmp slt` branch, while `check_ptr_wrap` still compiles to `xorl %eax, %eax; retq`:

| Guard pattern | `-O2 -Wall` warning | `-O2` | `-O2 -fwrapv` | `-O2 -fno-strict-overflow` |
| --- | --- | --- | --- | --- |
| `(count * stride) / stride != count` | **None** | Deleted (`mul nsw`) | Kept (`sdiv` + `icmp`) | Kept (`sdiv` + `icmp`) |
| `size + offset < size` (`offset >= 0`) | **None** | Deleted (`add nsw`) | Kept (`icmp slt`) | Kept (`icmp slt`) |
| `buf + len < buf` | `-Wtautological-compare` | Deleted (`gep inbounds`) | **Deleted (`gep inbounds`)** | Kept (`gep` without `inbounds`) |

In Clang, `-fno-strict-overflow` implies both `-fwrapv` and `-fwrapv-pointer`, dropping `inbounds` so `buf + len` lowers to a bare `getelementptr i8, ptr %buf, i64 %len` whose unsigned comparison survives. Even then, relying on compiler flags to rehabilitate UB-bearing C leaves your security invariants at the mercy of whichever build target or LTO link unit forgot the flag. Checking `len > UINTPTR_MAX - (uintptr_t)buf` before forming the pointer never steps outside defined C in the first place.

## Separate compilation was load-bearing, and `noinline` won't save you

Developers audit security-critical code one function at a time. Historically, putting a helper in its own `.c` file doubled as an accidental **information barrier**: the callee could not assume what callers did beforehand, and callers could not inspect how the callee touched memory afterward.

I argued in [An Optimization Belongs Where Its Facts Live]({% post_url 2026-10-21-an-optimization-belongs-where-its-facts-live %}) that losing source facts during lowering forces later passes into imprecise recovery. Security bugs run that movie in reverse. Separate compilation was *hiding* facts that the optimizer can use to prove your defenses dead. Turn on Link-Time Optimization (`-flto`), or move helpers into headers, and those facts cross the boundary.

Start with secret erasure on the way out of a function. There is no undefined behavior anywhere in `auth`:

```c
void auth(const char *input) {
    char key[32];
    derive_key(key, input);
    use_secret(key);
    memset(key, 0, sizeof(key));
}
```

The as-if rule alone kills the `memset`.[^3] Because `llvm.lifetime.end.p0` for `key` immediately follows the call, no legal C execution can read `key` again. `DeadStoreElimination` deletes the store, the epilogue adds 32 to `%rsp`, and the derived key sits intact in physical stack memory waiting for the next uninitialized-read bug or core dump.

Every few months I still see someone try to outsmart `DeadStoreElimination` by replacing `memset` with a manual zeroing loop inside a `__attribute__((noinline))` helper:

```c
// 1. Marked noinline so the caller supposedly cannot see inside the wipe.
__attribute__((noinline))
void wipe_noinline(char *buf, size_t len) {
    for (size_t i = 0; i < len; i++)
        buf[i] = 0;
}

void auth_wipe(const char *input) {
    char key[32];
    derive_key(key, input);
    use_secret(key);
    wipe_noinline(key, sizeof(key));
}
```

Don't do this. Compile those two functions in the same translation unit (or across separate `.c` files under `-flto`) with Clang 22.1.4 at `-O2`, and inspect the IR:

```llvm
; 1. LoopIdiomRecognize turns the byte loop into llvm.memset.
; 2. PostOrderFunctionAttrs stamps the function: willreturn + memory(argmem: write) + captures(none).
define dso_local void @wipe_noinline(ptr noundef writeonly captures(none) %0, i64 noundef %1) #3 {
  %3 = icmp eq i64 %1, 0
  br i1 %3, label %5, label %4
4:
  tail call void @llvm.memset.p0.i64(ptr align 1 %0, i8 0, i64 %1, i1 false)
  br label %5
5:
  ret void
}

; 3. Without ever inlining @wipe_noinline, DeadStoreElimination deletes the call.
define dso_local void @auth_wipe(ptr noundef %0) #4 {
  %2 = alloca [32 x i8], align 16
  call void @llvm.lifetime.start.p0(ptr nonnull %2)
  call void @derive_key(ptr noundef nonnull %2, ptr noundef %0)
  call void @use_secret(ptr noundef nonnull %2)
  call void @llvm.lifetime.end.p0(ptr nonnull %2)
  ret void
}
```

`noinline` kept the call out-of-line, and it did not matter at all. `PostOrderFunctionAttrs` summarized `@wipe_noinline` bottom-up: it always returns (`willreturn`), never throws (`nounwind`), does not capture `%0` (`captures(none)`), and *only* writes memory reachable through its pointer argument (`memory(argmem: write)`). LLVM's `MemorySSA`-backed `DeadStoreElimination` sees a write-only call targeting a non-escaping `alloca [32 x i8]` right before `@llvm.lifetime.end.p0`, and deletes the `call` instruction itself.

When inlining *does* happen, facts travel forward from caller to callee with equally bad results. Consider a defensive access check called after a caller reads a header field:

```c
struct Ctx {
    int version;
    int priv_level;
};

int check_access(struct Ctx *ctx) {
    if (ctx == NULL) return -1;
    return ctx->priv_level == 0 ? 0 : -1;
}

int handle_request(struct Ctx *ctx) {
    int ver = ctx->version;           // 1. Dereference before the guard.
    if (check_access(ctx) < 0) return -1;
    return ver;
}
```

Compiled standalone, `check_access` emits `testq %rdi, %rdi` and rejects `NULL`. Inlined into `handle_request` at `-O2`, the null check disappears:

```llvm
define dso_local i32 @handle_request(ptr noundef readonly captures(none) %ctx) {
  %ver  = load i32, ptr %ctx, align 4
  %priv = getelementptr inbounds nuw i8, ptr %ctx, i64 4
  %val  = load i32, ptr %priv, align 4
  %ok   = icmp eq i32 %val, 0
  %res  = select i1 %ok, i32 %ver, i32 -1
  ret i32 %res
}
```

Because `%ver = load i32, ptr %ctx` [dominates]({% post_url 2026-10-16-sequence-points-are-about-dominance %}) the inlined body of `check_access`, `GVN` and null-check propagation prove `%ctx != null`. If `%ctx` were null, the dominating load would already have executed undefined behavior.

In an ordinary Linux or macOS user process where page zero is unmapped, `%ver = load` faults in hardware before the missing check matters. That assumption fails in three real environments:

1. **OS kernels without zero-page protection.** Linux 2.6.30's `tun_chr_poll` vulnerability (CVE-2009-1897) had this exact shape inside a single function: `struct sock *sk = tun->sk;` preceded `if (!tun) return POLLERR;`.[^4] GCC deleted the `if (!tun)` check, an unprivileged local user mapped page zero via `mmap` with a fake `tun_struct`, and polling `/dev/net/tun` yielded ring-0 code execution. The bug forced the Linux kernel to enable `-fno-delete-null-pointer-checks` globally. Inlining manufactures the exact same bug across two clean functions written by two different authors years apart.
2. **Bare-metal firmware.** On many Arm Cortex-M and RISC-V microcontrollers, `0x00000000` maps flash, SRAM, or the interrupt vector table. Reading `ctx->version` at `0x0` silently loads the initial stack pointer word and proceeds into privileged logic if `0x4` happens to hold zero.
3. **WebAssembly linear memory.** Wasm's linear address space starts at byte `0` with no hardware guard page. In C or C++ compiled to `wasm32`, dereferencing a null pointer in linear memory is UB to LLVM (`addrspace(0)` still treats `null` as non-dereferenceable unless `null_pointer_is_valid` is set), yet `i32.load` at offset `0` succeeds cleanly at runtime.

Even when inlining deletes zero instructions, merging two stack frames alters physical machine state:

- **Extended secret lifetimes.** A non-inlined key-derivation function pops its frame on return so subsequent calls quickly overwrite its stack slots. Inlining hoists its `alloca` buffers and register spill slots into the caller's prologue, pinning secret material on the stack for the lifetime of an outer event or connection loop.
- **Merged stack-protector domains.** `-fstack-protector-strong` places one stack canary per physical activation record, right above the saved return address. Inlining a low-level packet parser into a privileged dispatcher places the parser's buffer inside the dispatcher's frame, letting an overflow corrupt the dispatcher's local state variables without ever touching the canary.

## Synthesizing a library call changes what memory you touch

Deleting guards and stores is half the story. Optimizers also *synthesize* calls to library routines whose assembly implementations touch memory the source program never touched.

LLVM's `LoopIdiomRecognize` pass (`llvm/lib/Transforms/Scalar/LoopIdiomRecognize.cpp`) uses Scalar Evolution (`ScalarEvolution`) and `TargetLibraryInfo` to inspect natural loops.[^5] When a loop's trip count and memory accesses match a standard C routine, the pass deletes the loop and emits a library or intrinsic call (`memset`, `memcpy`, `memmove`, `strlen`, `wcslen`).

Write a three-line byte scan that stops at the first NUL byte:

```c
size_t scan_nul(const char *p) {
    size_t i = 0;
    while (p[i] != '\0')
        i++;
    return i;
}
```

Compile for x86-64 Linux at `-O2`. The loop is gone, replaced by a single jump:

```assembly
scan_nul:
    jmp strlen@PLT    # TAILCALL
```

A companion backend pass chain (`MergeICmps` followed by `ExpandMemCmp`) does the same kind of widening on short-circuiting equality chains. Take a defaulted C++20 equality operator on fixed-size token structs:

```cpp
struct Token32 {
    long a, b, c, d;
    bool operator==(const Token32&) const = default;
};

struct Token64 {
    long a, b, c, d, e, f, g, h;
    bool operator==(const Token64&) const = default;
};
```

In the C++ abstract machine, `operator==` compares `a` first and short-circuits on mismatch. Because C++ references carry `dereferenceable(32)` and `dereferenceable(64)` in LLVM IR, `MergeICmps` collapses all four (or eight) branchy comparisons into a contiguous byte comparison. On x86-64 at `-O2`, `Token32::operator==` becomes two unconditional 16-byte `movdqu` loads (`pcmpeqb` + `pmovmskb`), and `Token64::operator==` emits `callq memcmp@PLT`.

On benign inputs in the C abstract machine, `scan_nul` and `strlen` compute the exact same integer. On silicon, their memory footprints are completely different: **the scalar loop never reads a single byte past the NUL terminator, whereas vectorized `strlen` routinely over-reads past the end of the allocation.**

Open `glibc`'s `sysdeps/x86_64/multiarch/strlen-avx2.S` or AArch64's `sysdeps/aarch64/multiarch/strlen_asimd.S`.[^6] They do not execute `movzbl` one byte at a time. They issue 16- or 32-byte SIMD loads (`vmovdqu` + `vpcmpeqb`), scan a full vector width in parallel, and mask off lanes past the terminating zero *inside registers*. Scanning a 5-byte heap buffer `"root"` can pull 27 bytes of neighboring heap allocations into `%ymm0`.

For forty years, `libc` authors got away with intentional over-reads because classic MMUs enforce read permissions at **4 KiB page granularity**. As long as `strlen` aligns its pointer or checks page offsets so no vector load straddles a 4 KiB boundary into an unmapped page, an x86 or Arm MMU never faults.

That 4 KiB truce breaks on modern memory-safety hardware and sanitizers:

1. **Arm MTE's 16-byte tag granules.** Armv8.5-A's Memory Tagging Extension (`FEAT_MTE`) assigns an independent 4-bit allocation tag to every **16-byte granule** in physical memory.[^7] If a 5-byte string lives near the end of a 16-byte MTE chunk and a synthesized `strlen` issues an unaligned wide load across the 16-byte boundary into an adjacent allocation with a different tag, synchronous MTE raises an immediate Tag Check Fault (`SIGSEGV`). That exact failure forced `glibc` and Arm's Optimized Routines to maintain separate MTE-aware string implementations (`strlen_mte.S`) that align loads to 16-byte boundaries before widening.
2. **CHERI byte-exact capabilities and ASan redzones.** CHERI hardware attaches exact base-and-length bounds to every pointer capability, and AddressSanitizer poisons heap redzones at byte granularity. A synthesized library call that wasn't intercepted or compiled with capability-safe bounds faults on code whose original C loop never stepped a single byte out of bounds.
3. **Discriminated records and architectural register leakage.** When `MergeICmps` turns `x.a == y.a && x.b == y.b ...` into unconditional `movdqu` loads or `memcmp`, fields `b`, `c`, and `d` are loaded into vector registers even when `a` (say, a protocol version or record type) mismatched. If those trailing fields hold uninitialized union storage, MemorySanitizer flags a bug the source short-circuit avoided. And if adjacent heap chunks hold cryptographic keys, `strlen`'s over-read pulls secret bytes directly into architectural SIMD state.

## Breaking constant-time C with zero undefined behavior

At this point, systems engineers usually fall back on one last belief: *"Undefined behavior and `libc` idioms are C footguns, so in cryptographic code we write pure unsigned bitwise arithmetic with zero UB, zero branches, and zero library calls."*

That fails too. And you can watch it fail in nine lines of completely well-defined C on Clang 22.1.4.

Here is a textbook constant-time 2048-bit conditional swap (`cswap`, 32 `uint64_t` limbs), the exact primitive at the heart of RSA, Diffie-Hellman, and elliptic-curve Montgomery ladders:

```c
typedef unsigned long uint64_t;

// 1. All-ones mask (0xFFFFFFFFFFFFFFFF) if swap != 0, else 0x0. Pure unsigned wrap.
// 2. XOR-swap limbs in constant time with zero secret-dependent branches.
void cswap_2048(int swap, uint64_t *restrict a, uint64_t *restrict b) {
    uint64_t mask = -(uint64_t)(swap != 0);
    for (int i = 0; i < 32; i++) {
        uint64_t t = mask & (a[i] ^ b[i]);
        a[i] ^= t;
        b[i] ^= t;
    }
}
```

Every line of `cswap_2048` is strictly conforming ISO C. Negating an unsigned `0` or `1` is defined modulo 2⁶⁴. Every pointer access is in bounds. There are no `if` statements on `swap`, no ternary operators, and no `libc` calls.

Now compile `cswap_2048` with `clang -O2 --target=x86_64-unknown-linux-gnu -S` on Clang 22.1.4 and read the inner loop:

```assembly
.LBB0_1:                                # =>This Inner Loop Header: Depth=1
    movups  (%rsi,%rax,8), %xmm2
    movups  (%rdx,%rax,8), %xmm1
    xorps   %xmm0, %xmm0
    xorps   %xmm3, %xmm3
    testl   %edi, %edi                  # 1. Test secret scalar `swap` (%edi).
    je      .LBB0_3                     # 2. Secret-dependent conditional jump.
# %bb.2:
    movaps  %xmm1, %xmm3
    xorps   %xmm2, %xmm3
.LBB0_3:
    xorps   %xmm3, %xmm2
    movups  %xmm2, (%rsi,%rax,8)
    xorps   %xmm3, %xmm1
    movups  %xmm1, (%rdx,%rax,8)
    movups  16(%rsi,%rax,8), %xmm2
    movups  16(%rdx,%rax,8), %xmm1
    je      .LBB0_5                     # 3. Second secret-dependent jump.
# %bb.4:
    movaps  %xmm1, %xmm0
    xorps   %xmm2, %xmm0
```

Clang emitted **sixteen secret-dependent conditional jumps** (`testl %edi, %edi` followed by `je .LBB0_3` and `je .LBB0_5` across 8 unrolled vector iterations) straight through the middle of a Montgomery ladder. A textbook branch-predictor or instruction-cache timing side channel appeared out of nowhere.

Three passes conspired to create those jumps, and each pass thought it was helping:

1. **`InstCombine` undid the bitmask.** `InstCombine` recognized that `-(uint64_t)(swap != 0)` produces only `0` or `-1`, so `mask & xor_val` is algebraically identical to `swap == 0 ? 0 : xor_val`. It canonicalized the bitwise `and` into `select i1 %cmp, i64 %xor, i64 0`.
2. **`LoopVectorize` widened the `select`.** Vectorizing two `uint64_t` limbs at a time turned the scalar `select` into `select i1 %cmp, <2 x i64> %xor, <2 x i64> zeroinitializer`, a *scalar* boolean selecting between two 128-bit vectors.
3. **`SelectionDAG` lowered `select` on baseline SSE2.** The default `x86-64` target baseline only guarantees SSE2 (`pblendvb` arrived in SSE4.1). Faced with a scalar `i1` choosing between two XMM registers and no vector blend instruction, `X86ISelLowering` expanded the `select` into basic blocks and conditional jumps.

On targets without scalar conditional-move instructions, you don't even need the vectorizer to trigger this. Compile a three-line scalar `(a & mask) | (b & ~mask)` with `clang -O2 --target=riscv64-unknown-linux-gnu` (baseline `rv64gc`, without the `Zicond` extension), and `InstCombine` plus the RISC-V backend turn your bitwise mask directly into `beqz a0, .LBB0_2`.

Laurent Simon, David Chisnall, and Ross Anderson documented this structural conflict between C optimizers and constant-time cryptography in 2018.[^8] Starting in Clang 15, sharper `InstCombine` and `SelectOptimize` heuristics began rewriting branchless masks into jumps inside post-quantum reference implementations like PQClean's Kyber (ML-KEM), a wave of regressions cryptographers nicknamed "Clangover."[^9] Despite years of RFCs proposing a first-class `__builtin_ct_select` intrinsic in LLVM, `__has_builtin(__builtin_ct_select)` in Clang 22.1.4 still evaluates to `0`.

Watch what happens when we insert BoringSSL's one-line inline-assembly value barrier (`__asm__("" : "+r"(mask));`)[^10] right after computing `mask` in `cswap_2048`:

```c
void cswap_2048_fixed(int swap, uint64_t *restrict a, uint64_t *restrict b) {
    uint64_t mask = -(uint64_t)(swap != 0);
    __asm__("" : "+r"(mask));           // 1. Hide 0/-1 provenance from InstCombine.
    for (int i = 0; i < 32; i++) {
        uint64_t t = mask & (a[i] ^ b[i]);
        a[i] ^= t;
        b[i] ^= t;
    }
}
```

Compile with the exact same `clang -O2 --target=x86_64-unknown-linux-gnu -S` command:

```assembly
cswap_2048_fixed:
    xorl    %eax, %eax
    negl    %edi
    sbbq    %rax, %rax                  # 1. Branchless 0 / -1 mask in %rax.
    movq    %rax, %xmm0
    pshufd  $68, %xmm0, %xmm0           # 2. Broadcast 64-bit mask across 128-bit %xmm0.
    movdqu  (%rsi), %xmm1
    movdqu  16(%rsi), %xmm2
    movdqu  (%rdx), %xmm3
    movdqu  16(%rdx), %xmm4
    movdqa  %xmm3, %xmm5
    pxor    %xmm1, %xmm5
    movdqa  %xmm4, %xmm6
    pxor    %xmm2, %xmm6
    pand    %xmm0, %xmm5                # 3. Straight-line SSE2 bitwise AND, fully unrolled.
    pand    %xmm0, %xmm6
    ...
```

Because the empty assembly block takes `mask` as a read-write register operand (`"+r"`), `InstCombine` can no longer prove `mask` is `0` or `-1` and leaves `mask & xor` as an `and i64` instruction. `LoopVectorize` then broadcasts `%rax` into `%xmm0` once (`movq` + `pshufd`), unrolls the entire 2048-bit swap cleanly, and emits branchless `pand` and `pxor` instructions. Blinding `InstCombine` both restored constant-time security *and* generated faster machine code than LLVM's own canonicalization.

## Making the IR carry the threat model

Across all four failure classes, the bug is never a rogue compiler pass. The bug is encoding a **hardware or adversarial invariant** using source constructs whose IR semantics only promise **value equivalence on benign executions**.

The primitives that actually survive `-O2 -flto` in Clang 22 all work for the same structural reason: they force the security requirement into SSA values, side effects, or library constraints that LLVM IR is forbidden to drop.

| Security intent | Fragile C idiom (broken at `-O2 -flto`) | Survivor primitive | Why the IR preserves it |
| --- | --- | --- | --- |
| Signed overflow guard | `(a * b) / b != a` or `a + b < a` | C23 `ckd_mul` / `ckd_add` (`<stdckdint.h>`) | Lowers to `@llvm.smul.with.overflow.i32` (`nocreateundeforpoison`), returning `{i32, i1}` explicitly. |
| Pointer wrap guard | `buf + len < buf` (even with `-fwrapv`) | `len > UINTPTR_MAX - (uintptr_t)buf` (or `-fno-strict-overflow`) | Unsigned integer subtraction in `uintptr_t` never forms an out-of-bounds `getelementptr inbounds`. |
| Secret buffer erasure | `memset` or `noinline` byte-zeroing loop | C23 `memset_explicit`, `explicit_bzero`, or `__asm__ volatile("" : : "r"(buf) : "memory")` | Models `buf` as read by an opaque external observer prior to `@llvm.lifetime.end.p0`, blocking `DeadStoreElimination`. |
| Byte-exact / MTE-safe scan | Hand-written `while (p[i])` or struct `&&` | `-fno-builtin-strlen` / `-fno-builtin-memcmp` or `volatile` | Removes library equivalence from `TargetLibraryInfo`, blocking `LoopIdiomRecognize` and `MergeICmps`. |
| Constant-time selection | `mask = -cond; (a & mask) \| (b & ~mask)` | Register value barrier `__asm__("" : "+r"(mask))` | Hides `{0, -1}` range from `InstCombine`, preventing canonicalization into `select i1` and backend jump expansion. |

Look at that right-hand column, though, and you can see how much of modern systems security still rests on duct tape. Checked arithmetic (`<stdckdint.h>`) and `memset_explicit` finally gave C23 clean vocabulary for two of those rows. The rest still rely on inline-assembly black boxes and `-fno-builtin-*` flags whose entire mechanism is **blinding the compiler** so an optimization pass gives up.

That is the same vocabulary gap I wrote about for heterogeneous memory in [Types Without Places, Places Without Types]({% post_url 2026-11-04-types-without-places %}). C has one kind of integer and one kind of store, so LLVM IR inherited an instruction set that knows every algebraic identity of `i64` and nothing about whether that `i64` holds a public loop counter or an RSA private-key bit. If `secret` were a type qualifier preserved down through LLVM IR, `SelectionDAG`, and register allocation, `InstCombine` could keep folding `select` on public values all day while being statically barred from turning a `secret i64` mask into a branch, a variable-latency divide, or a secret-indexed cache load.

Disabling optimizations (`-O0`) is not a security strategy, and blaming compiler authors for implementing the ISO C abstract machine misses the target. Every pass above did what forty years of SPEC benchmarks paid it to do. Until our languages and IRs represent secret data, physical memory scrubbing, and sub-page spatial bounds as first-class semantics instead of folklore idioms, programmers will keep writing defenses in C, and compilers will keep proving they aren't needed.

---

## References

[^1]: **ISO/IEC 9899:2024 (C23), §5.1.2.4 (*Program execution*), §3.4.3 (*undefined behavior*), §7.20 (*Checked integer arithmetic `<stdckdint.h>`*), and §7.26.6.2 (*The `memset_explicit` function*).** Defines the abstract machine's *as-if* latitude, establishes that undefined behavior places zero requirements on translation or execution, and introduces standard checked-overflow (`ckd_add`, `ckd_sub`, `ckd_mul`) and non-elidable memory scrubbing (`memset_explicit`) primitives. ([WG14 N3220 Working Draft](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3220.pdf))

[^2]: **LLVM Language Reference Manual — *No Signed Wrap (`nsw`), `getelementptr inbounds`, Poison Values, `range` Metadata, and Overflow Intrinsics*.** Documents how `nsw` and `inbounds` produce `poison` on wrap, how return `range(...)` attributes propagate `ConstantRange` facts interprocedurally, and how `@llvm.smul.with.overflow.*` carries `nocreateundeforpoison` while returning `{T, i1}`. ([llvm.org/docs/LangRef.html](https://llvm.org/docs/LangRef.html))

[^3]: **Vijay D'Silva, Mathias Payer, and Dawn Song, *"The Correctness-Security Gap in Compiler Optimization,"* IEEE S&P Workshops (LangSec), 2015; Xi Wang, Haogang Chen, Alvin Cheung, Zhihao Jia, Nickolai Zeldovich, and M. Frans Kaashoek, *"Undefined Behavior: What Happened to My Code?"* APSYS, 2012.** Formalize how standard-compliant passes (`DeadStoreElimination` of `memset`, UB-driven guard deletion of `x + offset < x` and `(x * y) / y != x`, and side-channel introduction) preserve abstract-machine semantics while breaking physical security invariants. ([LangSec PDF](https://nebelwelt.net/publications/files/15LangSec.pdf), [APSYS PDF](https://pdos.csail.mit.edu/~xi/papers/apsys12-ub.pdf))

[^4]: **CVE-2009-1897 (`drivers/net/tun.c` in Linux 2.6.30).** Dereference-before-null-check vulnerability in `tun_chr_poll`, where `struct sock *sk = tun->sk;` prior to `if (!tun) return POLLERR;` allowed GCC to prove `tun != NULL` and delete the guard, enabling local ring-0 privilege escalation via `mmap` of page zero and prompting Linux to adopt `-fno-delete-null-pointer-checks`. ([LWN: *Fun with NULL pointers, part 1*](https://lwn.net/Articles/342330/))

[^5]: **LLVM `LoopIdiomRecognize`, `MergeICmps`, and `DeadStoreElimination` (`llvm/lib/Transforms/Scalar/LoopIdiomRecognize.cpp`, `MergeICmps.cpp`, `DeadStoreElimination.cpp`).** SCEV-driven loop idiom synthesis (`llvm.memset`, `llvm.memcpy`, `strlen`), short-circuit equality chain merging into `memcmp`/`bcmp`, and `MemorySSA`-backed dead-store deletion across `memory(argmem: write)` calls before `llvm.lifetime.end`. ([github.com/llvm/llvm-project](https://github.com/llvm/llvm-project/tree/main/llvm/lib/Transforms/Scalar))

[^6]: **GNU C Library (`glibc`), `sysdeps/x86_64/multiarch/strlen-avx2.S` and `sysdeps/aarch64/multiarch/strlen_asimd.S`.** Vectorized string routines that issue 16- and 32-byte SIMD loads (`vmovdqu` / `vpcmpeqb`), relying on 4 KiB MMU page alignment to mask out bytes past the terminating NUL after loading adjacent heap bytes into architectural vector registers. ([sourceware.org/git/glibc.git](https://sourceware.org/git/?p=glibc.git;a=tree;f=sysdeps/x86_64/multiarch))

[^7]: **Arm Architecture Reference Manual Supplement — *Memory Tagging Extension (`FEAT_MTE`)*, and `glibc` `sysdeps/aarch64/multiarch/strlen_mte.S`.** Specifies 16-byte tag granules (`TAG_GRANULE = 16`), decoupling synchronous hardware memory-tag faults from 4 KiB page boundaries and requiring MTE-safe string routines to align vector loads to 16-byte granules. ([Arm MTE Whitepaper](https://developer.arm.com/documentation/102925/latest/), [glibc `aarch64/multiarch`](https://sourceware.org/git/?p=glibc.git;a=tree;f=sysdeps/aarch64/multiarch))

[^8]: **Laurent Simon, David Chisnall, and Ross Anderson, *"What You Get Is What You C: Controlling Side Effects in Mainstream C Compilers,"* IEEE European Symposium on Security and Privacy (EuroS&P), 2018.** Demonstrates how Clang/LLVM and GCC break constant-time cryptographic C and stack zeroing across optimization levels, and prototypes compiler-enforced constant-time selection intrinsics. ([Paper PDF](https://www.cl.cam.ac.uk/~rja14/Papers/whatyouc.pdf))

[^9]: **PQShield & Cryptographic Community Reports on Clang Constant-Time Regressions ("Clangover") and LLVM Constant-Time Support RFCs (2023–2025).** Documents how Clang 15+ `InstCombine` and backend `select` lowering rewrite bitwise constant-time masks (`-cond & x`) into secret-dependent conditional branches in ML-KEM (Kyber) and elliptic-curve primitives, alongside ongoing LLVM RFCs for `__builtin_ct_select`. ([LLVM Discourse RFC: Constant-Time Coding Support](https://discourse.llvm.org/t/rfc-constant-time-coding-support))

[^10]: **BoringSSL `crypto/internal.h` — `value_barrier_w` / `constant_time_select_w`.** Uses an empty inline-assembly register constraint (`__asm__("" : "+r"(a))`) to hide `{0, -1}` mask provenance from Clang's `InstCombine`, preventing bitwise masks from being canonicalized into `select i1` instructions. ([boringssl.googlesource.com](https://boringssl.googlesource.com/boringssl/+/HEAD/crypto/internal.h))

---

*Disclaimer: Researched and drafted with AI assistance (Gemini 4 Carbon). Direction, technical judgment, and final edits are mine; every claim is traceable to the sources cited above. The C and C++ programs were compiled with Homebrew Clang/LLVM 22.1.4 targeting x86-64 Linux, AArch64, and RISC-V.*
